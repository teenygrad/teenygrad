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

use super::Embedding;
use crate::kernels::embed::{EmbedOp, EmbedWeights};
use crate::models::naming::RecordNamed as _;

/// A lookup in an f32 table, optionally scaled.
pub struct TokenEmbedding {
    /// Vocabulary size.
    pub vocab: usize,
    /// Model width.
    pub hidden: usize,
    /// What each row is multiplied by: `sqrt(hidden)` for Gemma, `None` for most models.
    pub scale: Option<f32>,
}

impl Embedding for TokenEmbedding {
    fn build(&self, ids: &SymTensor) -> SymTensor {
        let op = EmbedOp::<f32>::new(self.vocab, self.hidden, EmbedWeights::F32);
        let op = match self.scale {
            Some(scale) => op.scaled(scale),
            None => op,
        };
        ids.record_named(CustomData::new(op), &[], None)
    }
}
