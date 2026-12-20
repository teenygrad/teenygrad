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

//! Qwen4's full-attention layer (SPEC.md 4.2 and 4.3), over
//! [`crate::kernels::sparse_attention`]'s kernels:
//!
//! ```text
//! qg = q_proj(h)                           per head [q | gate]
//! q  = rope(rmsnorm(q, q_norm));  k = rope(rmsnorm(k_proj(h), k_norm));  v = v_proj(h)
//! sel = top blocks of the indexer's scores, and the tail       (layers with an indexer)
//! o  = softmax(q k^T * scale) v over sel (or every earlier key), times sigmoid(gate)
//! y  = o_proj(o)
//! ```
//!
//! Parameters, by scope: `{q,k,v,o}_proj.weight`, `q_norm.weight`, `k_norm.weight`
//! and, with an indexer, `indexer.{q,k}_proj.weight`, `indexer.q_norm.weight` and
//! `indexer.k_norm.weight`. The `inv_freq` parameters fill themselves.
//!
//! The caller keeps three caches: the keys ([`SparseAttentionOut::k`], normed and
//! rotated) and values, as any attention's, and with an indexer its raw keys
//! ([`SparseAttentionOut::index_k`]).

use teeny_core::graph::{CustomData, SymTensor};
use teeny_kvcache::PastLen;

use crate::gguf::quants::Kind;
use crate::kernels::ggml::project;
use crate::kernels::sparse_attention::{
    HeadNormRopeOp, IndexPoolOp, IndexScoreOp, IndexSelectOp, PartialRope, SparseAttentionOp,
    SparseAttentionSpec,
};
use crate::models::naming::{RecordNamed as _, within};

/// The storage of a [`SparseAttention`]'s projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseAttentionKinds {
    /// `q_proj` (`attn_q`, per head `[q | gate]`).
    pub q: Kind,
    /// `k_proj` and `v_proj`.
    pub kv: Kind,
    /// `o_proj` (`attn_output`).
    pub o: Kind,
    /// The indexer's projections.
    pub indexer: Kind,
}

/// A layer's indexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Indexer {
    /// Heads, `attention.indexer.head_count`.
    pub heads: usize,
    /// Their width, `attention.indexer.key_length`.
    pub idx_dim: usize,
    /// Tokens a block, the layer's `attention.compress_ratios`.
    pub kpool: usize,
    /// Blocks a query keeps, `attention.indexer.top_k / kpool`.
    pub top_blocks: usize,
}

/// The caches a step reads, `[S, ..]` with rows `0 .. P` valid.
pub struct SparseAttentionCaches<'a> {
    /// Keys, `[S, kv_heads * head_dim]`.
    pub k: &'a SymTensor,
    /// Values.
    pub v: &'a SymTensor,
    /// Raw indexer keys, `[S, idx_dim]`, on a layer with an indexer.
    pub index: Option<&'a SymTensor>,
}

/// A layer's outputs.
pub struct SparseAttentionOut {
    /// `[T, hidden]`.
    pub out: SymTensor,
    /// The step's keys for the cache, `[T, kv_heads * head_dim]`.
    pub k: SymTensor,
    /// The step's values.
    pub v: SymTensor,
    /// The step's raw indexer keys, `[T, idx_dim]`, on a layer with an indexer.
    pub index_k: Option<SymTensor>,
}

/// The layer.
pub struct SparseAttention {
    /// Model width.
    pub hidden: usize,
    /// Heads, their width and the logits' scale.
    pub spec: SparseAttentionSpec,
    /// The rotation, shared by the attention and the indexer.
    pub rope: PartialRope,
    /// The norms' epsilon.
    pub eps: f32,
    /// The indexer, or `None` for dense attention.
    pub indexer: Option<Indexer>,
    /// The projections' storage.
    pub kinds: SparseAttentionKinds,
    /// Tokens before the step's first.
    pub past: PastLen,
}

impl SparseAttention {
    fn norm_rope(
        &self,
        x: &SymTensor,
        heads: usize,
        head_dim: usize,
        head_stride: usize,
    ) -> SymTensor {
        x.record_named(
            CustomData::new(HeadNormRopeOp {
                heads,
                head_dim,
                head_stride,
                rope: self.rope,
                eps: self.eps,
                past: self.past.clone(),
            }),
            &[],
            None,
        )
    }

    /// Records the layer on `h` (`[T, hidden]`).
    ///
    /// # Panics
    /// If the layer has an indexer and `caches` no raw indexer keys.
    pub fn build(&self, h: &SymTensor, caches: &SparseAttentionCaches<'_>) -> SparseAttentionOut {
        let s = self.spec;
        let (hidden, hd) = (self.hidden, s.head_dim);
        let kv_row = s.kv_heads * hd;
        let qg = within("q_proj", || {
            project(h, self.kinds.q, 2 * s.heads * hd, hidden)
        });
        let q = within("q_norm", || self.norm_rope(&qg, s.heads, hd, 2 * hd));
        let k_raw = within("k_proj", || project(h, self.kinds.kv, kv_row, hidden));
        let k = within("k_norm", || self.norm_rope(&k_raw, s.kv_heads, hd, hd));
        let v = within("v_proj", || project(h, self.kinds.kv, kv_row, hidden));

        let selection = self.indexer.map(|ix| {
            let cache = caches
                .index
                .expect("sparse attention: a layer with an indexer needs its raw-key cache");
            within("indexer", || {
                let (kind, id) = (self.kinds.indexer, ix.idx_dim);
                let iq = within("q_proj", || project(h, kind, ix.heads * id, hidden));
                let iq = within("q_norm", || self.norm_rope(&iq, ix.heads, id, id));
                let ik = within("k_proj", || project(h, kind, id, hidden));
                let pooled = within("k_norm", || {
                    ik.record_named(
                        CustomData::new(IndexPoolOp {
                            idx_dim: id,
                            kpool: ix.kpool,
                            rope: self.rope,
                            eps: self.eps,
                            past: self.past.clone(),
                        }),
                        &[cache],
                        None,
                    )
                });
                let scores = within("score", || {
                    iq.record_named(
                        CustomData::new(IndexScoreOp {
                            heads: ix.heads,
                            idx_dim: id,
                            kpool: ix.kpool,
                            past: self.past.clone(),
                        }),
                        &[&pooled],
                        None,
                    )
                });
                let sel = within("select", || {
                    scores.record_named(
                        CustomData::new(IndexSelectOp {
                            top_blocks: ix.top_blocks,
                            kpool: ix.kpool,
                            past: self.past.clone(),
                        }),
                        &[],
                        None,
                    )
                });
                (sel, ik)
            })
        });

        let o = within("attn", || {
            let mut inputs = vec![&qg, &k, &v, caches.k, caches.v];
            if let Some((sel, _)) = &selection {
                inputs.push(sel);
            }
            q.record_named(
                CustomData::new(SparseAttentionOp {
                    spec: s,
                    kpool: self.indexer.map(|ix| ix.kpool),
                    past: self.past.clone(),
                }),
                &inputs,
                None,
            )
        });
        let out = within("o_proj", || project(&o, self.kinds.o, hidden, s.heads * hd));
        SparseAttentionOut {
            out,
            k,
            v,
            index_k: selection.map(|(_, ik)| ik),
        }
    }
}
