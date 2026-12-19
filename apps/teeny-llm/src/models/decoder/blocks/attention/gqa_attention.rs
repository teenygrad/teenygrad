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

use super::{Attention, AttentionOut};
use crate::kernels::attention::{AttentionSpec, GqaAttentionOp};
use crate::models::decoder::{LayerInputs, Norm};
use crate::models::graph::linear;
use crate::models::naming::{RecordNamed as _, within};

/// Grouped-query attention over the KV cache, with bias-free projections.
pub struct GqaAttention {
    /// Model width.
    pub hidden: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads (`heads` a multiple of it).
    pub kv_heads: usize,
    /// Lanes per head.
    pub head_dim: usize,
    /// A per-head norm on the queries and keys (`q_norm`, `k_norm`), as Gemma 3 and
    /// Qwen3 have.
    pub qk_norm: Option<Box<dyn Norm>>,
    /// Per layer, its sliding window, or `None` for full attention.
    pub windows: Vec<Option<usize>>,
    /// The logit scale: `head_dim ** -0.5` for most models, `query_pre_attn_scalar **
    /// -0.5` for Gemma.
    pub scale: f32,
}

impl Attention for GqaAttention {
    fn kv_row(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn build(&self, h: &SymTensor, at: &LayerInputs<'_>) -> AttentionOut {
        let (hid, hd) = (self.hidden, self.head_dim);
        let (nh, nkv) = (self.heads, self.kv_heads);
        let q = within("q_proj", || linear::<f32>(h, hid, nh * hd));
        let k = within("k_proj", || linear::<f32>(h, hid, nkv * hd));
        let v = within("v_proj", || linear::<f32>(h, hid, nkv * hd));
        let (q, k) = match &self.qk_norm {
            Some(norm) => (
                within("q_norm", || norm.build(&q, hd)),
                within("k_norm", || norm.build(&k, hd)),
            ),
            None => (q, k),
        };
        let q = within("q_rope", || at.encode(&q, nh));
        let k = within("k_rope", || at.encode(&k, nkv));
        let spec = AttentionSpec {
            heads: nh,
            kv_heads: nkv,
            head_dim: hd,
            window: self.windows[at.layer],
            scale: self.scale,
        };
        let o = within("attention", || {
            q.record_named(
                CustomData::new(GqaAttentionOp::<f32>::new(spec, at.past.clone())),
                &[&k, &v, at.k_cache, at.v_cache],
                None,
            )
        });
        AttentionOut {
            out: within("o_proj", || linear::<f32>(&o, nh * hd, hid)),
            k,
            v,
        }
    }
}
