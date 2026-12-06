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

#![allow(non_snake_case)]

use teeny_macros::kernel;
use teeny_triton::triton::{
    types::{AddOffsets, Comparison},
    *,
};

/// Adam step.
///
/// ```text
/// exp_avg    = beta1 * exp_avg    + (1 - beta1) * g
/// exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * g²
/// denom      = sqrt(exp_avg_sq) / bias_corr2_sqrt + eps
/// p          = p - step_size * exp_avg / denom
/// ```
///
/// Scalars precomputed on host:
/// - `step_size = lr / bias_correction1`   where `bias_correction1 = 1 - beta1^t`
/// - `bias_corr2_sqrt = sqrt(1 - beta2^t)`
///
/// Grid: `[ceil(n_elements / BLOCK_SIZE), 1, 1]`.
#[kernel]
pub fn adam_step<T: Triton, const BLOCK_SIZE: i32>(
    params_ptr: InOutPtr<T::Pointer<f32>>,
    grad_ptr: InPtr<T::Pointer<f32>>,
    exp_avg_ptr: InOutPtr<T::Pointer<f32>>,
    exp_avg_sq_ptr: InOutPtr<T::Pointer<f32>>,
    n_elements: i32,
    step_size: f32,
    bias_corr2_sqrt: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) where
    T::I32Tensor: types::Tensor<i32, 1>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let block_start = pid * BLOCK_SIZE;
    let offsets = T::arange(0, BLOCK_SIZE) + block_start;
    let mask = offsets.lt(n_elements);

    let p = T::load(
        params_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let g = T::load(
        grad_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let exp_avg = T::load(
        exp_avg_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let exp_avg_sq = T::load(
        exp_avg_sq_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    let beta1_t = T::full(&[BLOCK_SIZE], beta1);
    let beta2_t = T::full(&[BLOCK_SIZE], beta2);
    let one_m_beta1 = T::full(&[BLOCK_SIZE], 1.0_f32 - beta1);
    let one_m_beta2 = T::full(&[BLOCK_SIZE], 1.0_f32 - beta2);
    let eps_t = T::full(&[BLOCK_SIZE], eps);
    let step_size_t = T::full(&[BLOCK_SIZE], step_size);
    let bc2sqrt_t = T::full(&[BLOCK_SIZE], bias_corr2_sqrt);
    let wd_t = T::full(&[BLOCK_SIZE], weight_decay);

    let g_eff = g + wd_t * p;

    let exp_avg_new = beta1_t * exp_avg + one_m_beta1 * g_eff;
    let exp_avg_sq_new = beta2_t * exp_avg_sq + one_m_beta2 * g_eff * g_eff;

    let denom = T::sqrt_rn(exp_avg_sq_new) / bc2sqrt_t + eps_t;
    let p_new = p - step_size_t * exp_avg_new / denom;

    T::store(
        params_ptr.add_offsets(offsets),
        p_new,
        Some(mask),
        &[],
        None,
        None,
    );
    T::store(
        exp_avg_ptr.add_offsets(offsets),
        exp_avg_new,
        Some(mask),
        &[],
        None,
        None,
    );
    T::store(
        exp_avg_sq_ptr.add_offsets(offsets),
        exp_avg_sq_new,
        Some(mask),
        &[],
        None,
        None,
    );
}

/// AdamW step (decoupled weight decay).
///
/// ```text
/// p          = p * (1 - lr * weight_decay)
/// exp_avg    = beta1 * exp_avg    + (1 - beta1) * g
/// exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * g²
/// denom      = sqrt(exp_avg_sq) / bias_corr2_sqrt + eps
/// p          = p - step_size * exp_avg / denom
/// ```
///
/// Grid: `[ceil(n_elements / BLOCK_SIZE), 1, 1]`.
#[kernel]
pub fn adamw_step<T: Triton, const BLOCK_SIZE: i32>(
    params_ptr: InOutPtr<T::Pointer<f32>>,
    grad_ptr: InPtr<T::Pointer<f32>>,
    exp_avg_ptr: InOutPtr<T::Pointer<f32>>,
    exp_avg_sq_ptr: InOutPtr<T::Pointer<f32>>,
    n_elements: i32,
    step_size: f32,
    bias_corr2_sqrt: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    lr: f32,
) where
    T::I32Tensor: types::Tensor<i32, 1>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let block_start = pid * BLOCK_SIZE;
    let offsets = T::arange(0, BLOCK_SIZE) + block_start;
    let mask = offsets.lt(n_elements);

    let p = T::load(
        params_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let g = T::load(
        grad_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let exp_avg = T::load(
        exp_avg_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let exp_avg_sq = T::load(
        exp_avg_sq_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    let beta1_t = T::full(&[BLOCK_SIZE], beta1);
    let beta2_t = T::full(&[BLOCK_SIZE], beta2);
    let one_m_beta1 = T::full(&[BLOCK_SIZE], 1.0_f32 - beta1);
    let one_m_beta2 = T::full(&[BLOCK_SIZE], 1.0_f32 - beta2);
    let eps_t = T::full(&[BLOCK_SIZE], eps);
    let step_size_t = T::full(&[BLOCK_SIZE], step_size);
    let bc2sqrt_t = T::full(&[BLOCK_SIZE], bias_corr2_sqrt);
    let wd_decay = T::full(&[BLOCK_SIZE], 1.0_f32 - lr * weight_decay);

    // Decoupled weight decay applied directly to params
    let p_decayed = p * wd_decay;

    let exp_avg_new = beta1_t * exp_avg + one_m_beta1 * g;
    let exp_avg_sq_new = beta2_t * exp_avg_sq + one_m_beta2 * g * g;

    let denom = T::sqrt_rn(exp_avg_sq_new) / bc2sqrt_t + eps_t;
    let p_new = p_decayed - step_size_t * exp_avg_new / denom;

    T::store(
        params_ptr.add_offsets(offsets),
        p_new,
        Some(mask),
        &[],
        None,
        None,
    );
    T::store(
        exp_avg_ptr.add_offsets(offsets),
        exp_avg_new,
        Some(mask),
        &[],
        None,
        None,
    );
    T::store(
        exp_avg_sq_ptr.add_offsets(offsets),
        exp_avg_sq_new,
        Some(mask),
        &[],
        None,
        None,
    );
}

/// Where [`adamw_step_from_device`] finds each hyperparameter in its `hyper_ptr` buffer.
pub mod adamw_hyper {
    /// `lr / (1 - beta1^t)`.
    pub const STEP_SIZE: usize = 0;
    /// `sqrt(1 - beta2^t)`.
    pub const BIAS_CORR2_SQRT: usize = 1;
    /// Decay rate of the first moment.
    pub const BETA1: usize = 2;
    /// Decay rate of the second moment.
    pub const BETA2: usize = 3;
    /// Added to the denominator, for stability.
    pub const EPS: usize = 4;
    /// Decoupled weight decay.
    pub const WEIGHT_DECAY: usize = 5;
    /// Learning rate.
    pub const LR: usize = 6;
    /// How many `f32`s the buffer holds.
    pub const LEN: usize = 7;
}

/// [`adamw_step`], reading its hyperparameters from a device buffer instead of from
/// its arguments.
///
/// `hyper_ptr` holds `adamw_hyper::LEN` `f32`s, laid out as [`adamw_hyper`] says. A
/// launch recorded into a CUDA graph keeps the arguments it was recorded with, so the
/// step-dependent values (the bias corrections, and a scheduled learning rate) can't be
/// arguments there: every replay would repeat the first step. Read from a buffer, they
/// change with whatever the host writes before each replay.
///
/// Grid: `[ceil(n_elements / BLOCK_SIZE), 1, 1]`.
#[kernel]
pub fn adamw_step_from_device<T: Triton, const BLOCK_SIZE: i32>(
    params_ptr: InOutPtr<T::Pointer<f32>>,
    grad_ptr: InPtr<T::Pointer<f32>>,
    exp_avg_ptr: InOutPtr<T::Pointer<f32>>,
    exp_avg_sq_ptr: InOutPtr<T::Pointer<f32>>,
    hyper_ptr: InPtr<T::Pointer<f32>>,
    n_elements: i32,
) where
    T::I32Tensor: types::Tensor<i32, 1>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let block_start = pid * BLOCK_SIZE;
    let offsets = T::arange(0, BLOCK_SIZE) + block_start;
    let mask = offsets.lt(n_elements);

    let p = T::load(
        params_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let g = T::load(
        grad_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let exp_avg = T::load(
        exp_avg_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let exp_avg_sq = T::load(
        exp_avg_sq_ptr.add_offsets(offsets),
        Some(mask),
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    // Each hyperparameter, loaded into every lane from its one slot: every lane's
    // offset is the slot's index. Multiplying by zero is how the DSL makes a block of
    // zero offsets, so clippy's erasing_op is allowed.
    #[allow(clippy::erasing_op)]
    let lanes = T::arange(0, BLOCK_SIZE) * 0;
    let step_size_t = T::load(
        hyper_ptr.add_offsets(lanes + 0),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let bc2sqrt_t = T::load(
        hyper_ptr.add_offsets(lanes + 1),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let beta1_t = T::load(
        hyper_ptr.add_offsets(lanes + 2),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let beta2_t = T::load(
        hyper_ptr.add_offsets(lanes + 3),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let eps_t = T::load(
        hyper_ptr.add_offsets(lanes + 4),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let weight_decay_t = T::load(
        hyper_ptr.add_offsets(lanes + 5),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let lr_t = T::load(
        hyper_ptr.add_offsets(lanes + 6),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    let one = T::full(&[BLOCK_SIZE], 1.0_f32);
    let one_m_beta1 = one - beta1_t;
    let one_m_beta2 = one - beta2_t;
    let wd_decay = one - lr_t * weight_decay_t;

    // Decoupled weight decay applied directly to params
    let p_decayed = p * wd_decay;

    let exp_avg_new = beta1_t * exp_avg + one_m_beta1 * g;
    let exp_avg_sq_new = beta2_t * exp_avg_sq + one_m_beta2 * g * g;

    let denom = T::sqrt_rn(exp_avg_sq_new) / bc2sqrt_t + eps_t;
    let p_new = p_decayed - step_size_t * exp_avg_new / denom;

    T::store(
        params_ptr.add_offsets(offsets),
        p_new,
        Some(mask),
        &[],
        None,
        None,
    );
    T::store(
        exp_avg_ptr.add_offsets(offsets),
        exp_avg_new,
        Some(mask),
        &[],
        None,
        None,
    );
    T::store(
        exp_avg_sq_ptr.add_offsets(offsets),
        exp_avg_sq_new,
        Some(mask),
        &[],
        None,
        None,
    );
}
