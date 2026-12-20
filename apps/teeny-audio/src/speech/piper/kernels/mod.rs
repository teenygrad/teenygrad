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

//! Piper's kernels, time-major (`[T, C]`), and the graph ops that launch them.

// Triton kernels take each tensor and stride as its own argument, as in teeny-kernels.
#![allow(clippy::too_many_arguments)]
// Kernel bodies spell 1/sqrt(2) out: teenyc's no_core build cannot resolve
// `core::f64::consts`, so clippy's suggestion to use it breaks the kernels.
#![allow(clippy::approx_constant)]

pub mod conv;
pub mod ops;
pub mod sdp;
pub mod sdp_ops;
pub mod vits;
pub mod vits_ops;

pub use ops::{Conv1d, Conv1dOp, ConvTranspose1d, ConvTranspose1dOp, Mean3Op, Pre, Residual};
pub use sdp_ops::{DwConvOp, NormGeluOp, SplineOp};
pub use vits_ops::{AffineOp, EmbedOp, GateOp, RelAttentionOp, RopeOp, RowNormOp, SpectrumOp};
