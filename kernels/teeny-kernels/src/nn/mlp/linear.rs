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

use teeny_core::dtype::{AddOffsets, Comparison, Num, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::{Axis, InPtr, InputPrecision, OutPtr, PaddingOption, Triton};

#[kernel]
pub fn linear_forward<
    T: Triton,
    D: Num,
    const USE_BIAS: bool,
    const BLOCK_M: i32,
    const BLOCK_N: i32,
    const BLOCK_K: i32,
    const GROUP_M: i32,
>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
    stride_xm: i32,
    stride_xk: i32,
    stride_wn: i32,
    stride_wk: i32,
    stride_ym: i32,
    stride_yn: i32,
) where
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let num_pid_m = T::cdiv(M, BLOCK_M);
    let num_pid_n = T::cdiv(N, BLOCK_N);
    let num_pid_in_group = GROUP_M * num_pid_n;
    let group_id = pid / num_pid_in_group;
    let first_pid_m = group_id * GROUP_M;
    let remaining_m = num_pid_m - first_pid_m;
    let group_size_m = if remaining_m < GROUP_M {
        remaining_m
    } else {
        GROUP_M
    };
    let pid_in_group = pid % num_pid_in_group;
    let pid_m = first_pid_m + (pid_in_group % group_size_m);
    let pid_n = pid_in_group / group_size_m;

    let x_desc = T::make_tensor_descriptor(
        x_ptr,
        &[M, K],
        &[stride_xm, stride_xk],
        &[BLOCK_M, BLOCK_K],
        Some(PaddingOption::Zero),
    );
    let w_desc = T::make_tensor_descriptor(
        w_ptr,
        &[N, K],
        &[stride_wn, stride_wk],
        &[BLOCK_N, BLOCK_K],
        Some(PaddingOption::Zero),
    );

    let mut acc = T::zeros::<D>(&[BLOCK_M, BLOCK_N]);
    let k_tiles = T::cdiv(K, BLOCK_K);
    for k in 0..k_tiles {
        let x = T::load_tensor_descriptor(x_desc, &[pid_m * BLOCK_M, k * BLOCK_K]);
        let w = T::load_tensor_descriptor(w_desc, &[pid_n * BLOCK_N, k * BLOCK_K]);
        let w_t = T::trans(w, &[1, 0]);
        acc = T::dot::<D, D>(x, w_t, Some(acc), InputPrecision::TF32, None);
    }

    if USE_BIAS {
        let offs_bn = T::arange(0, BLOCK_N) + pid_n * BLOCK_N;
        let bias_mask = offs_bn.lt(N);
        let bias = T::load(
            b_ptr.add_offsets(offs_bn),
            Some(bias_mask),
            Some(T::zeros::<D>(&[BLOCK_N])),
            &[],
            None,
            None,
            None,
            false,
        );
        let bias = T::expand_dims(bias, 0);
        let bias = T::broadcast_to(bias, &[BLOCK_M, BLOCK_N]);
        acc = acc + bias;
    }

    let y_desc = T::make_tensor_descriptor(
        y_ptr,
        &[M, N],
        &[stride_ym, stride_yn],
        &[BLOCK_M, BLOCK_N],
        Some(PaddingOption::Zero),
    );

    T::store_tensor_descriptor(y_desc, &[pid_m * BLOCK_M, pid_n * BLOCK_N], acc);
}

#[kernel]
pub fn linear_backward<
    T: Triton,
    D: Num,
    const USE_BIAS: bool,
    const BLOCK_M: i32,
    const BLOCK_N: i32,
    const BLOCK_K: i32,
    const GROUP_M: i32,
>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    dy_ptr: InPtr<T::Pointer<D>>,
    dx_ptr: OutPtr<T::Pointer<D>>,
    dw_ptr: OutPtr<T::Pointer<D>>,
    db_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
    stride_xm: i32,
    stride_xk: i32,
    stride_wk: i32,
    stride_wn: i32,
    stride_dym: i32,
    stride_dyn: i32,
    stride_dxm: i32,
    stride_dxk: i32,
    stride_dwk: i32,
    stride_dwn: i32,
    _stride_dbn: i32,
) where
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    // 3D grid: pid encodes (pid_m, pid_n, pid_k) as a flat index.
    // pid_k = pid % num_pid_k
    // pid_n = (pid / num_pid_k) % num_pid_n
    // pid_m = pid / (num_pid_k * num_pid_n)
    //
    // Each CTA computes exactly ONE (BLOCK_M, BLOCK_K) tile of dx and ONE (BLOCK_N, BLOCK_K)
    // tile of dw, using single-level inner loops over N and M respectively.
    // Guards (pid_n == 0 for dx, pid_m == 0 for dw) prevent multiple CTAs writing the same tile.
    let pid = T::program_id(Axis::X);
    let num_pid_k = T::cdiv(K, BLOCK_K);
    let num_pid_n = T::cdiv(N, BLOCK_N);
    let pid_k = pid % num_pid_k;
    let pid_tmp = pid / num_pid_k;
    let pid_n = pid_tmp % num_pid_n;
    let pid_m = pid_tmp / num_pid_n;

    let x_desc = T::make_tensor_descriptor(
        x_ptr,
        &[M, K],
        &[stride_xm, stride_xk],
        &[BLOCK_M, BLOCK_K],
        Some(PaddingOption::Zero),
    );
    let w_desc = T::make_tensor_descriptor(
        w_ptr,
        &[N, K],
        &[stride_wn, stride_wk],
        &[BLOCK_N, BLOCK_K],
        Some(PaddingOption::Zero),
    );
    let dy_desc = T::make_tensor_descriptor(
        dy_ptr,
        &[M, N],
        &[stride_dym, stride_dyn],
        &[BLOCK_M, BLOCK_N],
        Some(PaddingOption::Zero),
    );

    // -----------------
    // Compute dx = dy @ W for tile (pid_m, pid_k).
    // Only CTAs with pid_n == 0 write; others skip to avoid racing writes.
    // -----------------
    let dx_desc = T::make_tensor_descriptor(
        dx_ptr,
        &[M, K],
        &[stride_dxm, stride_dxk],
        &[BLOCK_M, BLOCK_K],
        Some(PaddingOption::Zero),
    );
    if pid_n == 0 {
        let n_tiles = T::cdiv(N, BLOCK_N);
        let mut acc_dx = T::zeros::<D>(&[BLOCK_M, BLOCK_K]);
        for n in 0..n_tiles {
            let dy = T::load_tensor_descriptor(dy_desc, &[pid_m * BLOCK_M, n * BLOCK_N]);
            let w = T::load_tensor_descriptor(w_desc, &[n * BLOCK_N, pid_k * BLOCK_K]);
            acc_dx = T::dot::<D, D>(dy, w, Some(acc_dx), InputPrecision::TF32, None);
        }
        T::store_tensor_descriptor(dx_desc, &[pid_m * BLOCK_M, pid_k * BLOCK_K], acc_dx);
    }

    // -----------------
    // Compute dw = dy.T @ x for tile (pid_n, pid_k).
    // Only CTAs with pid_m == 0 write; others skip to avoid racing writes.
    // -----------------
    let dw_desc = T::make_tensor_descriptor(
        dw_ptr,
        &[N, K],
        &[stride_dwn, stride_dwk],
        &[BLOCK_N, BLOCK_K],
        Some(PaddingOption::Zero),
    );
    if pid_m == 0 {
        let m_tiles = T::cdiv(M, BLOCK_M);
        let mut acc_dw = T::zeros::<D>(&[BLOCK_N, BLOCK_K]);
        for m in 0..m_tiles {
            let dy = T::load_tensor_descriptor(dy_desc, &[m * BLOCK_M, pid_n * BLOCK_N]);
            let x = T::load_tensor_descriptor(x_desc, &[m * BLOCK_M, pid_k * BLOCK_K]);
            let dy_t = T::trans(dy, &[1, 0]);
            acc_dw = T::dot::<D, D>(dy_t, x, Some(acc_dw), InputPrecision::TF32, None);
        }
        T::store_tensor_descriptor(dw_desc, &[pid_n * BLOCK_N, pid_k * BLOCK_K], acc_dw);

        // db = sum(dy, dim=0): computed alongside dw (pid_m == 0), only for pid_k == 0.
        if USE_BIAS && pid_k == 0 {
            let offs_bn = T::arange(0, BLOCK_N) + pid_n * BLOCK_N;
            let bias_mask = offs_bn.lt(N);
            let mut acc_db = T::zeros::<D>(&[BLOCK_N]);
            for m in 0..m_tiles {
                let dy = T::load_tensor_descriptor(dy_desc, &[m * BLOCK_M, pid_n * BLOCK_N]);
                let sum = T::sum::<D>(dy, Some(0), false);
                acc_db = acc_db + sum;
            }
            let db_ptr_tile = db_ptr.add_offsets(offs_bn);
            T::store(db_ptr_tile, acc_db, Some(bias_mask), &[], None, None);
        }
    }
}

impl<D: Num + Send + Sync + 'static> teeny_core::model::RuntimeOp for LinearForward<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, input_shapes: &[&[usize]], output_shape: &[usize]) -> Vec<Vec<usize>> {
        // input_shapes[0] = [M, K], output_shape = [M, N]
        let k = input_shapes[0][1];
        let n = output_shape[1];
        // weight: [N, K]; optional bias: [N]
        if self.use_bias {
            vec![vec![n, k], vec![n]]
        } else {
            vec![vec![n, k]]
        }
    }

    // Descriptor offsets are 64-bit, so only the extents and the grid are limited.
    fn check_shapes(
        &self,
        input_shapes: &[&[usize]],
        _: &[Vec<usize>],
        output_shape: &[usize],
    ) -> Result<(), teeny_core::model::index_range::IndexRangeError> {
        for (value, what) in [
            (output_shape[0] as u128, "linear: M"),
            (
                self.forward_output_row_stride(output_shape) as u128,
                "linear: the output row stride",
            ),
            (input_shapes[0][1] as u128, "linear: K"),
            (
                teeny_core::model::index_range::product(&[
                    output_shape[0].div_ceil(self.block_m as usize),
                    output_shape[1].div_ceil(self.block_n as usize),
                ]),
                "linear: the grid",
            ),
        ] {
            teeny_core::model::index_range::check_value(value, || what.into())?;
        }
        Ok(())
    }

    // TMA requires 16-byte aligned row strides for the Y output descriptor.
    fn forward_output_row_stride(&self, output_shape: &[usize]) -> usize {
        let n = output_shape.last().copied().unwrap_or(1);
        let align = 16 / core::mem::size_of::<D>();
        n.next_multiple_of(align)
    }

    fn pack_args(
        &self,
        inputs: &[(teeny_core::model::RawPtr, &[usize])],
        params: &[teeny_core::model::RawPtr],
        output: teeny_core::model::RawPtr,
        output_shape: &[usize],
        output_row_stride: i32,
        visitor: &mut dyn teeny_core::device::program::ArgVisitor,
    ) {
        // kernel args: x_ptr, w_ptr, b_ptr, y_ptr, M, N, K,
        //              stride_xm, stride_xk, stride_wn, stride_wk, stride_ym, stride_yn
        let m = output_shape[0] as i32;
        let n = output_shape[1] as i32;
        let k = inputs[0].1[1] as i32;
        // Without a bias the kernel never reads `b_ptr`, but the RISC-V backend refuses
        // a pointer that is not into one of its buffers, null included, so the weight
        // stands in for it.
        let b_ptr = if self.use_bias { params[1] } else { params[0] };
        visitor.visit_ptr(inputs[0].0); // x_ptr
        visitor.visit_ptr(params[0]); // w_ptr
        visitor.visit_ptr(b_ptr); // b_ptr
        visitor.visit_ptr(output); // y_ptr
        visitor.visit_i32(m); // M
        visitor.visit_i32(n); // N
        visitor.visit_i32(k); // K
        visitor.visit_i32(k); // stride_xm = K (row-major)
        visitor.visit_i32(1); // stride_xk = 1
        visitor.visit_i32(k); // stride_wn = K (w is [N,K])
        visitor.visit_i32(1); // stride_wk = 1
        visitor.visit_i32(output_row_stride); // stride_ym (may be padded for TMA alignment)
        visitor.visit_i32(1); // stride_yn = 1
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        // pid encodes (pid_m, pid_n) grouped by GROUP_M
        let pm = output_shape[0].div_ceil(self.block_m as usize);
        let pn = output_shape[1].div_ceil(self.block_n as usize);
        [(pm * pn) as u32, 1, 1]
    }

    #[cfg(feature = "training")]
    fn has_backward(&self) -> bool {
        true
    }

    // TMA requires 16-byte aligned row strides. Round N up to the nearest
    // multiple of (16 / sizeof(D)) elements so the dy tensor descriptor is valid.
    #[cfg(feature = "training")]
    fn backward_grad_output_row_stride(&self, output_shape: &[usize]) -> usize {
        let n = output_shape[output_shape.len() - 1];
        let align = 16 / core::mem::size_of::<D>();
        n.next_multiple_of(align)
    }

    // linear_backward(x_ptr, w_ptr, dy_ptr, dx_ptr, dw_ptr, db_ptr,
    //                 M, N, K,
    //                 stride_xm, stride_xk, stride_wk, stride_wn,
    //                 stride_dym, stride_dyn, stride_dxm, stride_dxk,
    //                 stride_dwk, stride_dwn, stride_dbn)
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    fn pack_backward_args(
        &self,
        inputs: &[(teeny_core::model::RawPtr, &[usize])],
        params: &[teeny_core::model::RawPtr],
        _output: teeny_core::model::RawPtr,
        output_shape: &[usize],
        grad_output: teeny_core::model::RawPtr,
        grad_output_row_stride: i32,
        grad_inputs: &[teeny_core::model::RawPtr],
        grad_params: &[teeny_core::model::RawPtr],
        visitor: &mut dyn teeny_core::device::program::ArgVisitor,
    ) {
        let m = output_shape[0] as i32;
        let n = output_shape[1] as i32;
        let k = inputs[0].1[1] as i32;
        // Never written without a bias; see `pack_args` for why it is not null.
        let db_ptr = if self.use_bias {
            grad_params[1]
        } else {
            grad_params[0]
        };

        visitor.visit_ptr(inputs[0].0); // x_ptr
        visitor.visit_ptr(params[0]); // w_ptr
        visitor.visit_ptr(grad_output); // dy_ptr
        visitor.visit_ptr(grad_inputs[0]); // dx_ptr
        visitor.visit_ptr(grad_params[0]); // dw_ptr
        visitor.visit_ptr(db_ptr); // db_ptr (null if no bias)
        visitor.visit_i32(m); // M
        visitor.visit_i32(n); // N
        visitor.visit_i32(k); // K
        visitor.visit_i32(k); // stride_xm = K (x is [M,K] row-major)
        visitor.visit_i32(1); // stride_xk = 1
        visitor.visit_i32(1); // stride_wk = 1
        visitor.visit_i32(k); // stride_wn = K (w is [N,K])
        visitor.visit_i32(grad_output_row_stride); // stride_dym (may be padded for TMA alignment)
        visitor.visit_i32(1); // stride_dyn = 1
        visitor.visit_i32(k); // stride_dxm = K
        visitor.visit_i32(1); // stride_dxk = 1
        visitor.visit_i32(1); // stride_dwk = 1
        visitor.visit_i32(k); // stride_dwn = K
        visitor.visit_i32(1); // stride_dbn = 1
    }

    #[cfg(feature = "training")]
    fn check_backward_shapes(
        &self,
        input_shapes: &[&[usize]],
        output_shape: &[usize],
    ) -> Result<(), teeny_core::model::index_range::IndexRangeError> {
        let grid = [
            output_shape[0].div_ceil(self.block_m as usize),
            output_shape[1].div_ceil(self.block_n as usize),
            input_shapes[0][1].div_ceil(self.block_k as usize),
        ];
        teeny_core::model::index_range::check_value(
            teeny_core::model::index_range::product(&grid),
            || "linear: the backward grid".into(),
        )
    }

    // Grid: ceil(M/BM) * ceil(N/BN) * ceil(K/BK) CTAs
    #[cfg(feature = "training")]
    fn backward_grid(&self, input_shapes: &[&[usize]], output_shape: &[usize]) -> [u32; 3] {
        let m = output_shape[0].div_ceil(self.block_m as usize);
        let n = output_shape[1].div_ceil(self.block_n as usize);
        let k = input_shapes[0][1].div_ceil(self.block_k as usize);
        [(m * n * k) as u32, 1, 1]
    }
}

pub struct LinearOp<'a, T: Num> {
    pub forward: LinearForward<T>,
    pub backward: LinearBackward<T>,
    _marker: core::marker::PhantomData<&'a ()>,
}

// ---------------------------------------------------------------------------
// Row kernels: any K
// ---------------------------------------------------------------------------

/// Whether [`linear_forward`]'s and [`linear_backward`]'s tensor descriptors can describe
/// a layer with `in_features` inputs of `elem_bytes` bytes each.
///
/// X, W, dX and dW all have a row stride of `in_features` elements, and a descriptor's
/// row stride has to be a multiple of 16 bytes: Triton requires it of
/// `make_tensor_descriptor`, and on CUDA the descriptor becomes a TMA descriptor, which
/// requires it in hardware. Nothing checks a descriptor built inside a kernel, so on CUDA
/// a ragged `in_features` gives wrong answers rather than an error (teenygrad#264). The
/// output's stride is not a concern: the runtime pads it, see
/// [`RuntimeOp::forward_output_row_stride`](teeny_core::model::RuntimeOp::forward_output_row_stride).
/// The lowering sends a layer that fails this to [`linear_rows_forward`].
pub fn descriptor_strides_fit(in_features: usize, elem_bytes: usize) -> bool {
    (in_features * elem_bytes).is_multiple_of(16)
}

#[cfg(test)]
mod descriptor_stride_tests {
    use super::descriptor_strides_fit;

    #[test]
    fn test_the_row_stride_must_be_a_multiple_of_16_bytes() {
        for k in [4, 8, 12, 64, 1024] {
            assert!(descriptor_strides_fit(k, 4), "f32, in_features {k}");
        }
        for k in [1, 2, 3, 5, 6, 7, 9, 129] {
            assert!(!descriptor_strides_fit(k, 4), "f32, in_features {k}");
        }
        // Wider elements need fewer of them, narrower ones more.
        assert!(descriptor_strides_fit(6, 8));
        assert!(!descriptor_strides_fit(5, 8));
        assert!(descriptor_strides_fit(16, 1));
        assert!(!descriptor_strides_fit(8, 1));
        assert!(!descriptor_strides_fit(4, 2));
    }
}

/// `y = x @ w^T (+ b)` without tensor descriptors, for any `K`.
///
/// Each program computes `BLOCK_N` outputs of one row, lanes along `N`, with a scalar
/// loop over `K` that broadcasts `x[m, k]` against column `k` of `W`. It reads through
/// plain masked pointers, so no row stride has to be aligned; see
/// [`descriptor_strides_fit`].
///
/// Grid: `M * cdiv(N, BLOCK_N)`.
#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn linear_rows_forward<T, D: Num, const USE_BIAS: bool, const BLOCK_N: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    stride_ym: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let tiles = (N + BLOCK_N - 1) / BLOCK_N;
    let m = pid / tiles;
    let tile = pid % tiles;
    let n = T::arange(0, BLOCK_N) + tile * BLOCK_N;
    let nm = n.lt(N);
    let izero = T::zeros::<i32>(&[BLOCK_N]);
    let zeros = T::zeros::<D>(&[BLOCK_N]);
    let w_rows = n * K;
    let mut acc = T::zeros::<D>(&[BLOCK_N]);
    for k in 0..K {
        let x = T::load(
            x_ptr.add_offsets(izero + (m * K + k)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        let w = T::load(
            w_ptr.add_offsets(w_rows + k),
            Some(nm),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + x * w;
    }
    if USE_BIAS {
        let b = T::load(
            b_ptr.add_offsets(n),
            Some(nm),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + b;
    }
    T::store(
        y_ptr.add_offsets(n + m * stride_ym),
        acc,
        Some(nm),
        &[],
        None,
        None,
    );
}

/// The gradients of [`linear_rows_forward`], without tensor descriptors, for any `K`.
///
/// The first `M * cdiv(K, BLOCK_K)` programs each compute `BLOCK_K` lanes of one row of
/// `dx = dy @ W`, looping over `N`; the next `N * cdiv(K, BLOCK_K)` each compute
/// `BLOCK_K` lanes of one row of `dw = dy^T @ x`, looping over `M`. Every lane is
/// written by exactly one program, so nothing races. With a bias, `db[n]`, the sum of
/// column `n` of `dy`, comes out of the same loop over `M` and is stored by the program
/// whose lanes start at `k = 0`.
///
/// Grid: `(M + N) * cdiv(K, BLOCK_K)`.
#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn linear_rows_backward<T, D: Num, const USE_BIAS: bool, const BLOCK_K: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    dy_ptr: InPtr<T::Pointer<D>>,
    dx_ptr: OutPtr<T::Pointer<D>>,
    dw_ptr: OutPtr<T::Pointer<D>>,
    db_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
    stride_dym: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let tiles = (K + BLOCK_K - 1) / BLOCK_K;
    let dx_programs = M * tiles;
    let izero = T::zeros::<i32>(&[BLOCK_K]);
    let zeros = T::zeros::<D>(&[BLOCK_K]);

    // dx[m, k] = sum_n dy[m, n] * w[n, k]
    if pid < dx_programs {
        let m = pid / tiles;
        let k = T::arange(0, BLOCK_K) + (pid % tiles) * BLOCK_K;
        let km = k.lt(K);
        let mut acc = T::zeros::<D>(&[BLOCK_K]);
        for n in 0..N {
            let dy = T::load(
                dy_ptr.add_offsets(izero + (m * stride_dym + n)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            let w = T::load(
                w_ptr.add_offsets(k + n * K),
                Some(km),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            acc = acc + dy * w;
        }
        T::store(
            dx_ptr.add_offsets(k + m * K),
            acc,
            Some(km),
            &[],
            None,
            None,
        );
    }

    // dw[n, k] = sum_m dy[m, n] * x[m, k], and db[n] = sum_m dy[m, n]
    if pid >= dx_programs {
        let rest = pid - dx_programs;
        let n = rest / tiles;
        let tile = rest % tiles;
        let k = T::arange(0, BLOCK_K) + tile * BLOCK_K;
        let km = k.lt(K);
        let mut acc = T::zeros::<D>(&[BLOCK_K]);
        let mut acc_db = T::zeros::<D>(&[BLOCK_K]);
        for m in 0..M {
            let dy = T::load(
                dy_ptr.add_offsets(izero + (m * stride_dym + n)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            let x = T::load(
                x_ptr.add_offsets(k + m * K),
                Some(km),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            acc = acc + dy * x;
            acc_db = acc_db + dy;
        }
        T::store(
            dw_ptr.add_offsets(k + n * K),
            acc,
            Some(km),
            &[],
            None,
            None,
        );
        if USE_BIAS {
            // Every lane holds the same sum; the one at k = 0 stores it.
            T::store(
                db_ptr.add_offsets(izero + n),
                acc_db,
                Some(k.lt(1)),
                &[],
                None,
                None,
            );
        }
    }
}

/// Lanes per program for [`linear_rows_forward`] and [`linear_rows_backward`].
pub const LINEAR_ROWS_BLOCK: i32 = 64;

impl<D: Num + Send + Sync + 'static> LinearRowsForward<D> {
    /// The rows of `x` and the output: every axis but the last.
    fn rows(output_shape: &[usize]) -> usize {
        output_shape[..output_shape.len().saturating_sub(1)]
            .iter()
            .product()
    }
}

impl<D: Num + Send + Sync + 'static> teeny_core::model::RuntimeOp for LinearRowsForward<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, input_shapes: &[&[usize]], output_shape: &[usize]) -> Vec<Vec<usize>> {
        let k = input_shapes[0].last().copied().unwrap_or(1);
        let n = output_shape.last().copied().unwrap_or(1);
        if self.use_bias {
            vec![vec![n, k], vec![n]]
        } else {
            vec![vec![n, k]]
        }
    }

    fn check_shapes(
        &self,
        input_shapes: &[&[usize]],
        _: &[Vec<usize>],
        output_shape: &[usize],
    ) -> Result<(), teeny_core::model::index_range::IndexRangeError> {
        let m = Self::rows(output_shape);
        let n = output_shape.last().copied().unwrap_or(1);
        let k = input_shapes[0].last().copied().unwrap_or(1);
        for (value, what) in [
            (
                teeny_core::model::index_range::product(&[m, k]),
                "linear: the input's elements",
            ),
            (
                teeny_core::model::index_range::product(&[n, k]),
                "linear: the weight's elements",
            ),
            (
                teeny_core::model::index_range::product(&[m, n]),
                "linear: the output's elements",
            ),
            (
                teeny_core::model::index_range::product(&[m, n.div_ceil(self.block_n as usize)]),
                "linear: the grid",
            ),
        ] {
            teeny_core::model::index_range::check_value(value, || what.into())?;
        }
        Ok(())
    }

    fn pack_args(
        &self,
        inputs: &[(teeny_core::model::RawPtr, &[usize])],
        params: &[teeny_core::model::RawPtr],
        output: teeny_core::model::RawPtr,
        output_shape: &[usize],
        output_row_stride: i32,
        visitor: &mut dyn teeny_core::device::program::ArgVisitor,
    ) {
        let n = output_shape.last().copied().unwrap_or(1) as i32;
        let k = inputs[0].1.last().copied().unwrap_or(1) as i32;
        // Without a bias the kernel never reads `b_ptr`, but the RISC-V backend refuses
        // a pointer that is not into one of its buffers, null included, so the weight
        // stands in for it.
        let b_ptr = if self.use_bias { params[1] } else { params[0] };
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(b_ptr);
        visitor.visit_ptr(output);
        visitor.visit_i32(n);
        visitor.visit_i32(k);
        visitor.visit_i32(output_row_stride);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        let n = output_shape.last().copied().unwrap_or(1);
        let tiles = n.div_ceil(self.block_n as usize);
        [(Self::rows(output_shape) * tiles) as u32, 1, 1]
    }

    #[cfg(feature = "training")]
    fn has_backward(&self) -> bool {
        true
    }

    // linear_rows_backward(x, w, dy, dx, dw, db, M, N, K, stride_dym)
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    fn pack_backward_args(
        &self,
        inputs: &[(teeny_core::model::RawPtr, &[usize])],
        params: &[teeny_core::model::RawPtr],
        _output: teeny_core::model::RawPtr,
        output_shape: &[usize],
        grad_output: teeny_core::model::RawPtr,
        grad_output_row_stride: i32,
        grad_inputs: &[teeny_core::model::RawPtr],
        grad_params: &[teeny_core::model::RawPtr],
        visitor: &mut dyn teeny_core::device::program::ArgVisitor,
    ) {
        // Never written without a bias; see `pack_args` for why it is not null.
        let db_ptr = if self.use_bias {
            grad_params[1]
        } else {
            grad_params[0]
        };
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(grad_output);
        visitor.visit_ptr(grad_inputs[0]);
        visitor.visit_ptr(grad_params[0]);
        visitor.visit_ptr(db_ptr);
        visitor.visit_i32(Self::rows(output_shape) as i32);
        visitor.visit_i32(output_shape.last().copied().unwrap_or(1) as i32);
        visitor.visit_i32(inputs[0].1.last().copied().unwrap_or(1) as i32);
        visitor.visit_i32(grad_output_row_stride);
    }

    #[cfg(feature = "training")]
    fn check_backward_shapes(
        &self,
        input_shapes: &[&[usize]],
        output_shape: &[usize],
    ) -> Result<(), teeny_core::model::index_range::IndexRangeError> {
        let [grid, _, _] = self.backward_grid_for(input_shapes, output_shape);
        teeny_core::model::index_range::check_value(grid, || "linear: the backward grid".into())
    }

    #[cfg(feature = "training")]
    fn backward_grid(&self, input_shapes: &[&[usize]], output_shape: &[usize]) -> [u32; 3] {
        let [grid, _, _] = self.backward_grid_for(input_shapes, output_shape);
        [grid as u32, 1, 1]
    }
}

impl<D: Num + Send + Sync + 'static> LinearRowsForward<D> {
    /// [`linear_rows_backward`]'s grid, `(M + N) * cdiv(K, LINEAR_ROWS_BLOCK)`, unchecked.
    #[cfg(feature = "training")]
    fn backward_grid_for(&self, input_shapes: &[&[usize]], output_shape: &[usize]) -> [u128; 3] {
        let m = Self::rows(output_shape) as u128;
        let n = output_shape.last().copied().unwrap_or(1) as u128;
        let k = input_shapes[0].last().copied().unwrap_or(1);
        let tiles = k.div_ceil(LINEAR_ROWS_BLOCK as usize) as u128;
        [(m + n) * tiles, 1, 1]
    }
}
