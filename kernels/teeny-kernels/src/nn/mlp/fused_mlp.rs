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

//! A whole small MLP in one kernel: 4 dense layers with tanh between them, each program running
//! `BLOCK_M` rows through every layer with the activations kept in registers. Sized for neural
//! signed-distance fields (3 -> 48 -> 48 -> 48 -> 1); weights are passed zero-padded to
//! power-of-two tiles (`D_IN` x `D_HID`, `D_HID` x `D_HID`, `D_HID` x `D_OUT`) so `tt.dot` gets whole blocks
//! and padded lanes stay exactly zero through tanh.

#![allow(non_snake_case)]

use teeny_core::dtype::{AddOffsets, Comparison, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::{Axis, InPtr, InputPrecision, OutPtr, PaddingOption, Triton};

#[kernel]
pub fn fused_mlp4_tanh_forward<
    T: Triton,
    const BLOCK_M: i32,
    const D_IN: i32,
    const D_HID: i32,
    const D_OUT: i32,
>(
    x_ptr: InPtr<T::Pointer<f32>>,
    w0_ptr: InPtr<T::Pointer<f32>>,
    b0_ptr: InPtr<T::Pointer<f32>>,
    w1_ptr: InPtr<T::Pointer<f32>>,
    b1_ptr: InPtr<T::Pointer<f32>>,
    w2_ptr: InPtr<T::Pointer<f32>>,
    b2_ptr: InPtr<T::Pointer<f32>>,
    w3_ptr: InPtr<T::Pointer<f32>>,
    b3_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    M: i32,
) where
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let row = pid * BLOCK_M;

    // x: [M, D_IN] (row-major, already padded to D_IN columns).
    let x_desc = T::make_tensor_descriptor(
        x_ptr,
        &[M, D_IN],
        &[D_IN, 1],
        &[BLOCK_M, D_IN],
        Some(PaddingOption::Zero),
    );
    // Weights are stored [K, N] (input-major), so each layer is h @ W with no transpose.
    let w0_desc =
        T::make_tensor_descriptor(w0_ptr, &[D_IN, D_HID], &[D_HID, 1], &[D_IN, D_HID], None);
    let w1_desc =
        T::make_tensor_descriptor(w1_ptr, &[D_HID, D_HID], &[D_HID, 1], &[D_HID, D_HID], None);
    let w2_desc =
        T::make_tensor_descriptor(w2_ptr, &[D_HID, D_HID], &[D_HID, 1], &[D_HID, D_HID], None);
    let w3_desc =
        T::make_tensor_descriptor(w3_ptr, &[D_HID, D_OUT], &[D_OUT, 1], &[D_HID, D_OUT], None);

    let x = T::load_tensor_descriptor(x_desc, &[row, 0]);
    let w0 = T::load_tensor_descriptor(w0_desc, &[0, 0]);
    let w1 = T::load_tensor_descriptor(w1_desc, &[0, 0]);
    let w2 = T::load_tensor_descriptor(w2_desc, &[0, 0]);
    let w3 = T::load_tensor_descriptor(w3_desc, &[0, 0]);

    let hid = T::arange(0, D_HID);
    let outs = T::arange(0, D_OUT);
    let b0 = T::load(
        b0_ptr.add_offsets(hid),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let b1 = T::load(
        b1_ptr.add_offsets(hid),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let b2 = T::load(
        b2_ptr.add_offsets(hid),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let b3 = T::load(
        b3_ptr.add_offsets(outs),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    let one = T::full(&[BLOCK_M, D_HID], 1.0f32);
    let two = T::full(&[BLOCK_M, D_HID], 2.0f32);

    // tanh(z) = 1 - 2 / (exp(2z) + 1): saturates cleanly to +-1 and keeps tanh(0) = 0 exactly.
    let z = T::dot::<f32, f32>(x, w0, None, InputPrecision::IEEE, None)
        + T::broadcast_to(T::expand_dims(b0, 0), &[BLOCK_M, D_HID]);
    let h = one - two / (T::exp(two * z) + one);
    let z = T::dot::<f32, f32>(h, w1, None, InputPrecision::IEEE, None)
        + T::broadcast_to(T::expand_dims(b1, 0), &[BLOCK_M, D_HID]);
    let h = one - two / (T::exp(two * z) + one);
    let z = T::dot::<f32, f32>(h, w2, None, InputPrecision::IEEE, None)
        + T::broadcast_to(T::expand_dims(b2, 0), &[BLOCK_M, D_HID]);
    let h = one - two / (T::exp(two * z) + one);
    let y = T::dot::<f32, f32>(h, w3, None, InputPrecision::IEEE, None)
        + T::broadcast_to(T::expand_dims(b3, 0), &[BLOCK_M, D_OUT]);

    let y_desc = T::make_tensor_descriptor(
        y_ptr,
        &[M, D_OUT],
        &[D_OUT, 1],
        &[BLOCK_M, D_OUT],
        Some(PaddingOption::Zero),
    );
    T::store_tensor_descriptor(y_desc, &[row, 0], y);
}
