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

//! Attention over the KV cache.

use teeny_core::graph::SymTensor;

use crate::models::decoder::LayerInputs;

mod gqa_attention;
#[cfg(feature = "qwen4")]
mod sparse_attention;

pub use gqa_attention::GqaAttention;
#[cfg(feature = "qwen4")]
pub use sparse_attention::{
    Indexer, SparseAttention, SparseAttentionCaches, SparseAttentionKinds, SparseAttentionOut,
};

/// A layer's attention block: its output, and the step's keys and values for the cache.
pub struct AttentionOut {
    /// `[T, hidden]`.
    pub out: SymTensor,
    /// The step's keys, `[T, kv_row]`, as the cache stores them.
    pub k: SymTensor,
    /// The step's values, `[T, kv_row]`.
    pub v: SymTensor,
}

/// A layer's attention over its KV cache.
pub trait Attention: Send + Sync {
    /// The width of one cached row of keys (and of values): `kv_heads * head_dim`.
    fn kv_row(&self) -> usize;

    /// Records the block on `h`, the normed `[T, hidden]` input.
    fn build(&self, h: &SymTensor, at: &LayerInputs<'_>) -> AttentionOut;
}
