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

//! The blocks a [`super::DecoderSpec`] is built from. Each kind of block is a module
//! holding its trait, with a file per implementation. The implementations here are the
//! standard ones, what Gemma 3, Llama, Qwen3 and Mistral are built from, each with the
//! options they differ in. A variant no model has yet is a new file in its kind's module,
//! implementing that kind's trait.

pub mod attention;
pub mod embedding;
pub mod mlp;
pub mod norm;
pub mod positions;
#[cfg(feature = "qwen4")]
pub mod recurrent;
#[cfg(feature = "qwen4")]
pub mod residual;

pub use attention::{Attention, AttentionOut, GqaAttention};
#[cfg(feature = "qwen4")]
pub use attention::{
    Indexer, SparseAttention, SparseAttentionCaches, SparseAttentionKinds, SparseAttentionOut,
};
pub use embedding::{Embedding, TokenEmbedding};
pub use mlp::{GatedMlp, Mlp};
#[cfg(feature = "qwen4")]
pub use mlp::{MoeKinds, MoeMlp};
pub use norm::{Norm, RmsNorm};
pub use positions::{Positions, Rope};
#[cfg(feature = "qwen4")]
pub use recurrent::{GatedDeltaNet, GdnKinds, GdnOut};
#[cfg(feature = "qwen4")]
pub use residual::{HcMix, HyperConnections, PleHash, PleInjection, PleKinds, PleOut, PleTable};
