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

use teeny_core::graph::{CustomData, SymTensor};

use super::Norm;
use crate::kernels::norm::{RmsNormOp, RmsScale};
use crate::models::naming::RecordNamed as _;

/// RMSNorm, with its `weight` scaled as the model stores it.
pub struct RmsNorm {
    /// `RmsScale::OnePlusWeight` for Gemma, `RmsScale::Weight` for most models.
    pub scale: RmsScale,
}

impl Norm for RmsNorm {
    fn build(&self, x: &SymTensor, row: usize) -> SymTensor {
        x.record_named(
            CustomData::new(RmsNormOp::<f32>::new(row, self.scale)),
            &[],
            None,
        )
    }
}
