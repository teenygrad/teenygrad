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

//! bf16 key and value rows for a long KV cache on backends without
//! [`super::kv_quant`]'s SYCL kernel.
//!
//! A full-attention layer keeps every key of the sequence, 8 KB a token in f32 over
//! Inkling-2-Mini's eight cached executions; at 128K tokens that is 8.6 GB, more than
//! fits beside the weights on two consumer GPUs. bf16 halves it, and unlike int8 needs
//! no per-row scale: the attention kernel widens a value exactly with a shift.
//!
//! **Layout.** A `[KVH * HD]` row of `R` floats becomes `R / 2` words. Word `i` holds
//! element `i` in its high half and element `i + R / 2` in its low half, the same split
//! as `crate::kernels::linear`'s bf16 weights, so both packing and unpacking use only
//! fixed shifts and masks. Rounding is to nearest, ties to even.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// Packs one row per program: `x` `[rows, R]` f32 to `y` `[rows, R / 2]` words.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn kv_pack16_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    R: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let row = T::program_id(Axis::X);
    let half = R / 2;
    let i = T::arange(0, BLOCK);
    let m = i.lt(half);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let hi = T::cast::<D, i32>(
        T::load(
            x_ptr.add_offsets(i + row * R),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        ),
        None,
        true,
    );
    let lo = T::cast::<D, i32>(
        T::load(
            x_ptr.add_offsets(i + (row * R + half)),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        ),
        None,
        true,
    );
    // Round to nearest even on the 16 bits dropped, then keep the top 16.
    let hi_r = hi + 32767 + ((hi >> 16) & 1);
    let lo_r = lo + 32767 + ((lo >> 16) & 1);
    let word = (hi_r & -65536) + ((lo_r >> 16) & 65535);
    T::store(
        y_ptr.add_offsets(i + row * half),
        T::cast::<i32, D>(word, None, true),
        Some(m),
        &[],
        None,
        None,
    );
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

/// Words a packed `[KVH * HD]` row takes.
pub fn kv_pack16_words(kv_heads: usize, head_dim: usize) -> usize {
    kv_heads * head_dim / 2
}

/// Graph-level bf16 packing of key or value rows; see the module docs.
pub struct KvPack16Op<D: FloatBytes + Send + Sync + 'static> {
    row: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> KvPack16Op<D> {
    /// Packs rows of `kv_heads` heads of `head_dim`.
    pub fn new(kv_heads: usize, head_dim: usize) -> Self {
        let row = kv_heads * head_dim;
        assert!(row.is_multiple_of(2), "kv pack16: odd row of {row}");
        Self {
            row,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for KvPack16Op<D> {
    fn name(&self) -> &str {
        "llm.kv_pack16"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.row / 2)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let block = (self.row / 2).next_power_of_two() as i32;
        let kernel = KvPack16Forward::<D>::new(block);
        Some((
            "kv_pack16_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(KvPack16RuntimeOp { row: self.row }),
        ))
    }
}

/// Runtime dispatch for [`KvPack16Op`].
pub struct KvPack16RuntimeOp {
    row: usize,
}

impl RuntimeOp for KvPack16RuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _i: &[&[usize]], _o: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        output: RawPtr,
        _output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.row as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }

    /// On CUDA, teeny-cuda's `native/kv_pack16.cu`: the Triton kernel does not compile
    /// there (see that file).
    #[cfg(feature = "cuda")]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        teeny_cuda::native::kernel("kv_pack16").ok()
    }

    #[cfg(feature = "cuda")]
    fn writes_whole_output(&self) -> bool {
        self.native_library().is_some()
    }

    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        vec![input_shapes[0][0], self.row / 2]
    }
}

/// Rows as [`kv_pack16_forward`] packs them, on the host: for tests and for reading
/// a packed cache back.
pub fn pack16_rows(x: &[f32], row: usize) -> Vec<f32> {
    let half = row / 2;
    let round = |v: f32| {
        let b = v.to_bits();
        b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000
    };
    x.chunks(row)
        .flat_map(|r| {
            (0..half).map(move |i| f32::from_bits(round(r[i]) | (round(r[i + half]) >> 16)))
        })
        .collect()
}
