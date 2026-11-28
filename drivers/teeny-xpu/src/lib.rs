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

//! The Intel GPU backend for [teenygrad](https://teenygrad.org), through Level Zero.
//!
//! Kernels take teenygrad's usual path through `teenyc` as far as Triton IR (TTIR), the
//! same TTIR the x86 backend lowers to CPU code. Intel's Triton backend
//! (`intel-xpu-backend-for-triton`) compiles that TTIR to SPIR-V for the GPU, and this crate
//! loads it as a Level Zero module and launches it.
//!
//! Memory is Level Zero *shared* memory: on an integrated GPU the CPU and GPU share RAM, so
//! weights are written once and read in place by both, and a buffer is host memory too.
//!
//! Environment:
//! - `TEENY_XPU_TRITON`: the Python interpreter with Intel's Triton installed (default
//!   `~/xpu/.venv/bin/python`: `pytorch-triton-xpu` from PyTorch's XPU index, plus
//!   `intel-sycl-rt`, with `libze_loader.so` linked into the venv's `lib`), and
//!   `TEENY_XPU_COMPILE`: the TTIR-to-SPIR-V script it runs (default `tools/ttir_compile.py`).
//! - The process should run with `ZE_ENABLE_ALT_DRIVERS=libze_intel_gpu.so.1`: Level Zero
//!   then loads only the GPU driver. [`device::context::Xpu::try_new`] sets it when unset.

#![warn(missing_docs)]

/// Compiling kernels: teenyc to TTIR, Intel's Triton to SPIR-V.
pub mod compiler;
/// `teeny_core::device` implementations over Level Zero.
pub mod device;
/// Hand-written SYCL kernels for the hot ops.
pub mod native;
mod ze;

/// Waits for every queued GPU launch to finish, before the host touches a buffer's memory
/// directly (a buffer's own `to_device` and `to_host` already do).
/// Queues a copy of `words` f32s from `src` to `dst` (GPU memory, not overlapping),
/// in order with the launches.
pub fn copy_words(dst: *mut f32, src: *const f32, words: usize) -> anyhow::Result<()> {
    ze::Gpu::get()?.copy(dst.cast(), src.cast(), words * 4)
}

pub fn sync() -> anyhow::Result<()> {
    ze::Gpu::get()?.sync()
}
