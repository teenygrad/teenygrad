/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! The MXFP8 expert projection (layers 20 to 23) with output rows as lanes.
//!
//! ```text
//! y[s, n] = sum(k) x[token(s), k] * e4m3(w[expert(s), n, k]) * 2^(scale[n, k / 32] - 127)
//! ```
//!
//! as [`super::expert_gather_mxfp8`] computes it, laid out like
//! [`super::expert_gemv_nvfp4`]: a program computes [`ROWS`] rows of one expert,
//! and the reduction runs down `k` with one activation per step broadcast across
//! the rows, so there is no horizontal reduction and every load is contiguous.
//!
//! - **Weights**, one E4M3 byte each, are interleaved at load time so the [`ROWS`]
//!   rows' bytes at each `k` are adjacent ([`super::expert_gemv_nvfp4::interleave_row_bytes`]).
//!   A byte becomes its f32 exactly by bit construction: a normal value's bits are
//!   `((b & 0x7F) + 960) << 20` (the exponent rebiased from 7 to 127, the mantissa
//!   moved to the top), and a subnormal one, exponent 0, is `m * 2^-9`.
//! - **Scales**, one E8M0 byte per row per 32 elements, are interleaved the same way
//!   and applied once per 32-element block: `2^(s - 127)` is `s << 23` as f32 bits.
//! - **Activations stay f32**: an E4M3 value is not an integer at any useful scale,
//!   and the cost here is the decode, not the multiply.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// Output rows per program: one vector register of bytes, four of f32 sums, at
/// VLEN=256.
pub const ROWS: usize = 32;

/// Elements per E8M0 scale.
pub const SBLOCK: usize = 32;

/// The projection above, over [`ROWS`] rows of one routed expert per program.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn expert_gemv_mxfp8_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<u8>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let slot = T::program_id(Axis::Y);
    let token = slot / TOP_K;
    let which = slot - token * TOP_K;
    let expert = T::load_scalar_f32_as_i32(ids_ptr, token * IDS_STRIDE + IDS_OFFSET + which);

    let lanes = T::arange(0, ROWS);
    let zeros = T::zeros::<D>(&[ROWS]);
    // The subnormal E4M3 step, m * 2^-9, and E8M0's zero, 2^-127, which bit
    // construction cannot produce.
    let sub9 = T::full(&[ROWS], D::from_f64(0.001_953_125));
    let tiny = T::full(&[ROWS], D::from_f64(5.877_471_754_111_438e-39));

    // [expert][row block][k][row] bytes, and [expert][row block][k / 32][row].
    let blocks = K / 32;
    let row_block = expert * (N / ROWS) + rb;
    let wbase = row_block * K * ROWS;
    let sbase = row_block * blocks * ROWS;
    let xbase = token * K;

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let mut bsum = T::zeros::<D>(&[ROWS]);
        for t in 0..32 {
            let k = b * 32 + t;
            let byte = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (wbase + k * ROWS)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                ),
                None,
                false,
            );
            let rest = byte & 0x7F;
            let normal = T::cast::<i32, D>((rest + 960) << 20, None, true);
            let mag = T::where_(
                rest.lt(8),
                T::cast::<i32, D>(rest, None, false) * sub9,
                normal,
            );
            let w = T::where_(byte.gt(127), zeros - mag, mag);
            let xk = T::load(
                x_ptr.add_offsets(T::zeros::<i32>(&[ROWS]) + (xbase + k)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            bsum = bsum + w * xk;
        }
        let s = T::cast::<u8, i32>(
            T::load(
                s_ptr.add_offsets(lanes + (sbase + b * ROWS)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            ),
            None,
            false,
        );
        let scale = T::where_(s.eq(0), tiny, T::cast::<i32, D>(s << 23, None, true));
        acc = acc + bsum * scale;
    }
    T::store(
        y_ptr.add_offsets(lanes + (slot * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// [`expert_gemv_mxfp8_forward`] shaped for a GPU: the same arguments, grid and
/// result, reading `BB` scale blocks of every row per trip.
///
/// The CPU kernel takes one byte column and one scalar activation per step, 2304
/// dependent steps a program: 466 us a projection on an RTX 5070 Ti, a seventh of
/// a decode step for four of the 24 layers. In the `[k][row]` layout `BB` blocks of
/// 32 `k` for all [`ROWS`] rows are one contiguous run, loaded at once, decoded as
/// before, and summed per block with a reshape before the block's scale.
///
/// `K / 32` must be a multiple of `BB`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn expert_gemv_mxfp8_tiled_forward<T: Triton, D: Float, const ROWS: i32, const BB: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<u8>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    lists_ptr: InPtr<T::Pointer<f32>>,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let slot = T::program_id(Axis::Y);
    let token = slot / TOP_K;
    let which = slot - token * TOP_K;
    let expert = T::load_scalar_f32_as_i32(ids_ptr, token * IDS_STRIDE + IDS_OFFSET + which);
    let lanes = T::arange(0, ROWS);
    // A tile: element i is k i / ROWS of the tile, of row i % ROWS.
    let idx = T::arange(0, BB * 32 * ROWS);
    let kt = idx / ROWS;
    let tzeros = T::zeros::<D>(&[BB * 32 * ROWS]);
    let sub9 = T::full(&[BB * 32 * ROWS], D::from_f64(0.001_953_125));
    // A tile's scales: block-major, one per (block, row).
    let sidx = T::arange(0, BB * ROWS);
    let tiny = T::full(&[BB * ROWS], D::from_f64(5.877_471_754_111_438e-39));
    let blocks = K / 32;
    let row_block = expert * (N / ROWS) + rb;
    let wbase = row_block * K * ROWS;
    let sbase = row_block * blocks * ROWS;
    let xbase = token * K;
    let mut acc = T::zeros::<D>(&[ROWS]);
    for bk in 0..(blocks / BB) {
        let k0 = bk * BB * 32;
        let byte = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(idx + (wbase + k0 * ROWS)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            ),
            None,
            false,
        );
        let rest = byte & 0x7F;
        let normal = T::cast::<i32, D>((rest + 960) << 20, None, true);
        let mag = T::where_(rest.lt(8), T::cast::<i32, D>(rest, None, false) * sub9, normal);
        let w = T::where_(byte.gt(127), tzeros - mag, mag);
        let xk = T::load(
            x_ptr.add_offsets(kt + (xbase + k0)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        let bsum = T::sum(T::reshape(w * xk, &[BB, 32, ROWS], false), Some(1), false);
        let s = T::cast::<u8, i32>(
            T::load(
                s_ptr.add_offsets(sidx + (sbase + bk * BB * ROWS)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            ),
            None,
            false,
        );
        let scale = T::where_(s.eq(0), tiny, T::cast::<i32, D>(s << 23, None, true));
        acc = acc + T::sum(bsum * T::reshape(scale, &[BB, ROWS], false), Some(0), false);
    }
    T::store(
        y_ptr.add_offsets(lanes + (slot * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// [`expert_gemv_mxfp8_tiled_forward`] for a chunk of prompt: each expert's slots
/// together, its weights decoded once for all of them, on tensor cores. Grid: `(N /
/// ROWS, experts)`. The same arguments; `lists_ptr` holds each expert's slots
/// ([`super::route_list`]).
///
/// The GEMV decoded an expert's weights again for each of its slots: 10 ms a
/// projection of a 64-token chunk. Here each trip decodes `BB` blocks of 32 for every
/// row once, folds in their E8M0 scales (powers of two, so the weights stay exact in
/// TF32), and takes one dot against the slots' activations, which TF32 rounds to
/// eleven bits; with `TF32` false the dot is IEEE f32.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn expert_gemm_mxfp8_forward<
    T: Triton,
    D: Float,
    const ROWS: i32,
    const MS: i32,
    const LIST: i32,
    const BB: i32,
    const TF32: bool,
>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<u8>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    lists_ptr: InPtr<T::Pointer<f32>>,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let expert = T::program_id(Axis::Y);
    let row = expert * (LIST + 1);
    let c = T::load_scalar_f32_as_i32(lists_ptr, row);
    let lpos = T::arange(0, LIST);
    let list = T::cast::<f32, i32>(
        T::load(
            lists_ptr.add_offsets(lpos + (row + 1)),
            Some(lpos.lt(c)),
            Some(T::zeros::<f32>(&[LIST])),
            &[],
            None,
            None,
            None,
            false,
        ),
        None,
        false,
    );
    // A tile of weights, `[BB * 32, ROWS]` flat ([k][row] in memory); its scales,
    // block-major.
    let idx = T::arange(0, BB * 32 * ROWS);
    let tzeros = T::zeros::<D>(&[BB * 32 * ROWS]);
    let sub9 = T::full(&[BB * 32 * ROWS], D::from_f64(0.001_953_125));
    let sidx = T::arange(0, BB * ROWS);
    let tiny = T::full(&[BB * ROWS], D::from_f64(5.877_471_754_111_438e-39));
    // A tile of activations, `[MS, BB * 32]` flat.
    let e = T::arange(0, MS * BB * 32);
    let si = e / (BB * 32);
    let q = e - si * (BB * 32);
    let xz = T::zeros::<D>(&[MS * BB * 32]);
    let mpos = T::arange(0, MS);
    let o = T::arange(0, MS * ROWS);
    let oi = o / ROWS;

    let blocks = K / 32;
    let row_block = expert * (N / ROWS) + rb;
    let wbase = row_block * K * ROWS;
    let sbase = row_block * blocks * ROWS;
    for g in 0..((c + MS - 1) / MS) {
        let slots = T::gather(list, mpos + g * MS, 0);
        let xrow = T::gather(slots, si, 0) / TOP_K * K;
        let xused = (si + g * MS).lt(c);
        let mut acc = T::zeros::<D>(&[MS, ROWS]);
        for bk in 0..(blocks / BB) {
            let k0 = bk * BB * 32;
            let byte = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(idx + (wbase + k0 * ROWS)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                ),
                None,
                false,
            );
            let rest = byte & 0x7F;
            let normal = T::cast::<i32, D>((rest + 960) << 20, None, true);
            let mag = T::where_(rest.lt(8), T::cast::<i32, D>(rest, None, false) * sub9, normal);
            let w = T::where_(byte.gt(127), tzeros - mag, mag);
            let sc = T::cast::<u8, i32>(
                T::load(
                    s_ptr.add_offsets(sidx + (sbase + bk * BB * ROWS)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                ),
                None,
                false,
            );
            let scale = T::where_(sc.eq(0), tiny, T::cast::<i32, D>(sc << 23, None, true));
            let wt = T::reshape(
                T::reshape(w, &[BB, 32, ROWS], false)
                    * T::broadcast_to(T::expand_dims(T::reshape(scale, &[BB, ROWS], false), 1), &[BB, 32, ROWS]),
                &[BB * 32, ROWS],
                false,
            );
            let xt = T::reshape(
                T::load(x_ptr.add_offsets(xrow + q + k0), Some(xused), Some(xz), &[], None, None, None, false),
                &[MS, BB * 32],
                false,
            );
            if TF32 {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::TF32, None);
            } else {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::IEEE, None);
            }
        }
        let orow = T::gather(slots, oi, 0);
        T::store(
            y_ptr.add_offsets(orow * N + (o - oi * ROWS) + rb * ROWS),
            T::reshape(acc, &[MS * ROWS], false),
            Some((oi + g * MS).lt(c)),
            &[],
            None,
            None,
        );
    }
}

/// The scale blocks [`expert_gemv_mxfp8_tiled_forward`] reads at once for `k`
/// inputs: the largest power of two up to 8 that divides `k / 32`.
pub fn mxfp8_tile_blocks(k: usize) -> usize {
    let blocks = k / SBLOCK;
    [8, 4, 2, 1].into_iter().find(|bb| blocks.is_multiple_of(*bb)).unwrap_or(1)
}

// ---------------------------------------------------------------------------
// Graph-level op
// ---------------------------------------------------------------------------

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;
use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

/// The MXFP8 expert projection. Inputs are `x` of `[T, k]` and the router's packed
/// `[T, >= 2 * top_k]` row; the output is `[T * top_k, n]`, as
/// [`super::expert_gather_mxfp8::ExpertGatherMxfp8Op`]'s is.
pub struct ExpertGemvMxfp8Op<D: FloatBytes + Send + Sync + 'static> {
    /// Experts the parameter holds.
    pub experts: usize,
    /// Outputs per expert row.
    pub n: usize,
    /// Reduction width.
    pub k: usize,
    /// Experts firing per token.
    pub top_k: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> ExpertGemvMxfp8Op<D> {
    /// A projection over `experts` planes of `[n, k]`, with `top_k` slots per token.
    pub fn new(experts: usize, n: usize, k: usize, top_k: usize) -> Self {
        assert!(
            top_k > 0 && top_k <= experts,
            "mxfp8 gemv: top_k out of range"
        );
        assert_eq!(
            n % ROWS,
            0,
            "mxfp8 gemv: {n} rows are not a multiple of {ROWS}"
        );
        assert_eq!(
            k % (4 * SBLOCK),
            0,
            "mxfp8 gemv: {k} is not a multiple of {}",
            4 * SBLOCK
        );
        Self {
            experts,
            n,
            k,
            top_k,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for ExpertGemvMxfp8Op<D> {
    fn name(&self) -> &str {
        "llm.expert_gemv_mxfp8"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0].map(|t| t * self.top_k), Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let (name, source) = if crate::kernels::linear::cuda_tiled_linears() {
            (
                "expert_gemv_mxfp8_tiled_forward",
                ExpertGemvMxfp8TiledForward::<D>::new(ROWS as i32, mxfp8_tile_blocks(self.k) as i32).source,
            )
        } else {
            ("expert_gemv_mxfp8_forward", ExpertGemvMxfp8Forward::<D>::new(ROWS as i32).source)
        };
        Some((
            name.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(ExpertGemvMxfp8RuntimeOp::<D> {
                experts: self.experts,
                n: self.n,
                k: self.k,
                top_k: self.top_k,
                lists: super::expert_gemv_nvfp4::expert_lists(),
                native_gemm: native_gemm(self.n),
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Rows of weights a program of teeny-cuda's prompt kernel (`native/expert_gemm_mxfp8.cu`)
/// takes: four row blocks, so each slot's activations are read once for 128 rows.
pub const NATIVE_GEMM_ROWS: usize = 4 * ROWS;

/// Whether a prompt chunk's projection of `n` rows runs teeny-cuda's kernel: on CUDA,
/// with the batched kernel on, for whole programs of rows, and the kernel built.
/// `INKLING2_CUDA_NATIVE=0` keeps Triton's.
fn native_gemm(n: usize) -> bool {
    if !cfg!(feature = "cuda")
        || !super::expert_gemv_nvfp4::expert_lists()
        || std::env::var("INKLING2_CUDA_GEMM").is_ok_and(|v| v == "0")
        || std::env::var("INKLING2_CUDA_NATIVE").is_ok_and(|v| v == "0")
        || !n.is_multiple_of(NATIVE_GEMM_ROWS)
    {
        return false;
    }
    #[cfg(feature = "cuda")]
    {
        // The kernel reads lists of 128 slots, a chunk of 128 tokens.
        super::expert_gemv_nvfp4::GEMM_LIST == 128 && teeny_cuda::native::kernel("expert_gemm_mxfp8").is_ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Runtime dispatch for [`ExpertGemvMxfp8Op`].
pub struct ExpertGemvMxfp8RuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    experts: usize,
    n: usize,
    k: usize,
    top_k: usize,
    /// Whether the op takes the slot lists and runs [`expert_gemm_mxfp8_forward`] for
    /// prompt chunks (on CUDA).
    lists: bool,
    /// Whether those run teeny-cuda's kernel, [`NATIVE_GEMM_ROWS`] rows a program.
    native_gemm: bool,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for ExpertGemvMxfp8RuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        2 + usize::from(self.lists)
    }

    fn alternate_kernel(&self) -> Option<(String, String)> {
        self.lists.then(|| {
            (
                "expert_gemm_mxfp8_forward".to_string(),
                ExpertGemmMxfp8Forward::<D>::new(
                    ROWS as i32,
                    super::expert_gemv_nvfp4::GEMM_SLOTS as i32,
                    super::route_list::ROUTE_LIST as i32,
                    mxfp8_tile_blocks(self.k) as i32,
                    // IEEE: these activations are f32, not int8, and TF32's rounding
                    // of them cost 1% where large scales made the sums cancel.
                    false,
                )
                .source,
            )
        })
    }

    /// The batched kernel for a chunk of prompt, unless `INKLING2_CUDA_GEMM=0`.
    fn prefer_alternate(&self, output_shape: &[usize]) -> bool {
        // More slots than a speculative step routes: see the NVFP4 projection's.
        self.lists
            && output_shape[0] > super::expert_gemv_nvfp4::GEMV_MAX_SLOTS
            && std::env::var("INKLING2_CUDA_GEMM").map_or(true, |v| v != "0")
    }

    /// One row per (token, slot): `top_k` times the input's rows, which a graph that
    /// leaves the token count unknown cannot say until the rows are known.
    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        vec![input_shapes[0][0] * self.top_k, self.n]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        // Bytes four to a word, as the row-major gather's, interleaved by rows at
        // load time.
        vec![
            vec![self.experts, self.n, self.k / 4],
            vec![self.experts, self.n, self.k / SBLOCK / 4],
        ]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight_rows", "scale_rows"]
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        params: &[RawPtr],
        output: RawPtr,
        _output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        assert_eq!(inputs[0].1[1], self.k, "mxfp8 gemv: input width");
        let ids_stride = inputs[1].1[1];
        assert!(
            ids_stride >= self.top_k,
            "mxfp8 gemv: router row of {ids_stride} cannot hold {} ids",
            self.top_k
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
        visitor.visit_i32(self.top_k as i32);
        visitor.visit_i32(ids_stride as i32);
        // The ids sit after the weights in the router's packed row.
        visitor.visit_i32((ids_stride - self.top_k) as i32);
        if self.lists {
            visitor.visit_ptr(inputs[2].0);
        }
    }

    /// On CUDA, teeny-cuda's `native/expert_gemv_mxfp8.cu` for a decoded token: the
    /// tiled kernel's arguments and grid, a warp reading 256 contiguous bytes a step
    /// where Triton's ran at about 40% of the 5060's bandwidth.
    /// `INKLING2_CUDA_NATIVE=0` keeps Triton's.
    #[cfg(feature = "cuda")]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !self.lists || std::env::var("INKLING2_CUDA_NATIVE").is_ok_and(|v| v == "0") {
            return None;
        }
        teeny_cuda::native::kernel("expert_gemv_mxfp8").ok()
    }

    /// On CUDA, teeny-cuda's `native/expert_gemm_mxfp8.cu` for a prompt chunk: the
    /// batched kernel's arguments on f16 tensor cores, with f32 activations split into
    /// two f16 halves so the sums keep f32 accuracy.
    #[cfg(feature = "cuda")]
    fn alternate_native_library(&self) -> Option<std::path::PathBuf> {
        self.native_gemm.then(|| teeny_cuda::native::kernel("expert_gemm_mxfp8").ok()).flatten()
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        if self.prefer_alternate(output_shape) {
            if self.native_gemm {
                // A block per 16 slots of an expert's list, as many as a list holds.
                let tiles = super::expert_gemv_nvfp4::GEMM_LIST / 16;
                return [(self.n / NATIVE_GEMM_ROWS) as u32, self.experts as u32, tiles as u32];
            }
            return [(self.n / ROWS) as u32, self.experts as u32, 1];
        }
        [(self.n / ROWS) as u32, output_shape[0] as u32, 1]
    }

    /// On an Intel GPU, teeny-xpu's SYCL kernel `expert_gemv_mxfp8`: the same
    /// parameters and grid. `INKLING2_XPU_SYCL=0` keeps Triton's.
    /// The SYCL kernel writes every output element, so the buffer needs no zeroing.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn writes_whole_output(&self) -> bool {
        self.native_library().is_some()
    }

    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !crate::kernels::linear::xpu_sycl_linears() {
            return None;
        }
        match teeny_xpu::native::kernel("expert_gemv_mxfp8") {
            Ok(dir) => Some(dir),
            Err(e) => {
                eprintln!("expert_gemv_mxfp8: SYCL kernel unavailable, using Triton's: {e:#}");
                None
            }
        }
    }
    /// For a prompt chunk, `sycl/expert_gemv_mxfp8_many.cpp`: each weight word decoded
    /// once for every slot routed to the expert, rather than once per slot.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn alternate_native_library(&self) -> Option<std::path::PathBuf> {
        self.native_library()?;
        match teeny_xpu::native::kernel("expert_gemv_mxfp8_many") {
            Ok(dir) => Some(dir),
            Err(e) => {
                eprintln!("expert_gemv_mxfp8: prompt kernel unavailable: {e:#}");
                None
            }
        }
    }

    /// More rows than one token's eight slots: a prompt chunk.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn prefer_alternate(&self, output_shape: &[usize]) -> bool {
        output_shape[0] > 8
    }
}
