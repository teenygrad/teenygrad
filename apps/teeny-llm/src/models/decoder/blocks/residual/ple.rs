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

//! Qwen4's per-layer n-gram embedding (SPEC.md 2.2 and 2.3): a hash of each token and
//! the `N - 1` before it picks rows of a large table, and one layer gates their
//! concatenation into every stream of the residual and mixes it in with a dilated
//! causal convolution.
//!
//! The table (`per_layer_token_embd`) stays in host memory, so the hash and the gather
//! run on the host ([`PleHash`], [`PleTable`]) and the graph takes the gathered rows as
//! an input; [`PleInjection`] records the rest:
//!
//! ```text
//! key   = gnorm(key_proj(emb), norm_key);   value = value_proj(emb)
//! query = gnorm(R, norm_query)
//! gated[s] = value * sigmoid(sign(g) sqrt(max(|g|, 1e-6))),  g = key[s] . query[s] / sqrt(E)
//! xn    = gnorm(gated, norm_conv)
//! R    += gated + silu(conv(xn))     depthwise, causal, dilation N, over xn's history
//! ```
//!
//! Parameters, by scope: `key_proj.weight` (`[HC * E, E]`), `value_proj.weight`
//! (`[E, E]`), `norm_key.weight`, `norm_query.weight`, `norm_conv.weight`
//! (`[HC * E]` each) and `conv.weight` (`[HC * E, Kp]`).

use teeny_core::graph::{CustomData, SymTensor};

use crate::gguf::quants::{Kind, decode};
use crate::kernels::gated_delta::GdnConvOp;
use crate::kernels::ggml::project;
use crate::kernels::hyper::{GroupNormOp, PleGateOp, Streams};
use crate::models::graph::add;
use crate::models::naming::{RecordNamed as _, within};

/// The n-gram hash (SPEC.md 2.2): the table rows of a token, from it and the tokens
/// before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHash {
    /// `ple.ngram_size`, `N`: n-grams of 2 ..= N tokens.
    pub ngram: usize,
    /// `ple.heads_per_ngram`, `G`.
    pub heads_per_ngram: usize,
    /// `ple.layer_multipliers`, at least `N`.
    pub multipliers: Vec<u64>,
    /// `ple.head_offsets`, one a head.
    pub offsets: Vec<u64>,
    /// `ple.head_vocab_sizes`, one a head.
    pub vocab_sizes: Vec<u64>,
    /// `ple.eos_token_id`.
    pub eos: u32,
}

impl PleHash {
    /// Heads, `(N - 1) * G`.
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// The table rows of `token`, after `before` (the sequence's earlier tokens, oldest
    /// first). An EOS in the window, or the sequence's start, replaces itself and every
    /// older token with EOS; the token's own EOS does not.
    ///
    /// # Panics
    /// If the hash has fewer multipliers than `N`, or fewer offsets or vocabulary sizes
    /// than heads.
    pub fn rows(&self, before: &[u32], token: u32) -> Vec<usize> {
        let n = self.ngram;
        assert!(
            self.multipliers.len() >= n
                && self.offsets.len() >= self.heads()
                && self.vocab_sizes.len() >= self.heads(),
            "PLE hash: {} multipliers, {} offsets and {} vocabulary sizes for {n}-grams of {} heads",
            self.multipliers.len(),
            self.offsets.len(),
            self.vocab_sizes.len(),
            self.heads()
        );
        let mut ctx = vec![self.eos; n];
        ctx[0] = token;
        let mut cut = false;
        for (back, slot) in ctx.iter_mut().enumerate().skip(1) {
            let t = before.len().checked_sub(back).map(|i| before[i]);
            cut |= t.is_none_or(|t| t == self.eos);
            if !cut {
                *slot = t.unwrap_or(self.eos);
            }
        }
        let g = self.heads_per_ngram;
        let mut rows = Vec::with_capacity(self.heads());
        for len in 2..=n {
            let mixed = (0..len).fold(0u64, |acc, j| {
                acc ^ u64::from(ctx[j]).wrapping_mul(self.multipliers[j])
            });
            for k in 0..g {
                let h = (len - 2) * g + k;
                rows.push((mixed % self.vocab_sizes[h] + self.offsets[h]) as usize);
            }
        }
        rows
    }
}

/// The n-gram table in host memory: `per_layer_token_embd.weight`, rows of
/// `head_dim` stored as `kind`, and its optional `scale`.
pub struct PleTable<'a> {
    /// How the rows are stored.
    pub kind: Kind,
    /// The rows' bytes.
    pub raw: &'a [u8],
    /// A row's width, `embedding_length_per_layer_input`.
    pub head_dim: usize,
    /// `per_layer_token_embd.scale`, if the file has one.
    pub scale: Option<f32>,
}

impl PleTable<'_> {
    /// The concatenation of `rows`, decoded and scaled: one token's `emb`.
    ///
    /// # Errors
    /// If a row is past the table's end.
    pub fn embed(&self, rows: &[usize]) -> anyhow::Result<Vec<f32>> {
        let (elems, bytes) = self.kind.block();
        anyhow::ensure!(
            self.head_dim.is_multiple_of(elems),
            "PLE table: rows of {} do not fill {:?} blocks of {elems}",
            self.head_dim,
            self.kind
        );
        let row = self.head_dim / elems * bytes;
        let mut out = Vec::with_capacity(rows.len() * self.head_dim);
        for &r in rows {
            let at = r * row;
            anyhow::ensure!(
                at + row <= self.raw.len(),
                "PLE table: row {r} is past the end of a table of {} rows",
                self.raw.len() / row
            );
            decode(self.kind, &self.raw[at..at + row], &mut out);
        }
        if let Some(s) = self.scale {
            out.iter_mut().for_each(|v| *v *= s);
        }
        Ok(out)
    }
}

/// The storage of a [`PleInjection`]'s projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleKinds {
    /// `key_proj` (`ple_key`).
    pub key: Kind,
    /// `value_proj` (`ple_value`).
    pub value: Kind,
}

/// The layer's outputs.
pub struct PleOut {
    /// The residual with the embedding added, `[T, HC * E]`.
    pub r: SymTensor,
    /// The convolution's input, whose last `(Kp - 1) * N` rows are the next step's
    /// history ([`crate::kernels::gated_delta::last_rows`]).
    pub xn: SymTensor,
}

/// The injection.
pub struct PleInjection {
    /// The residual's shape.
    pub streams: Streams,
    /// `ple.ngram_size`, the convolution's dilation.
    pub ngram: usize,
    /// `ple.conv_kernel`, `Kp`.
    pub conv_width: usize,
    /// The norms' epsilon.
    pub eps: f32,
    /// The projections' storage.
    pub kinds: PleKinds,
}

impl PleInjection {
    fn group_norm(&self, x: &SymTensor) -> SymTensor {
        x.record_named(
            CustomData::new(GroupNormOp {
                streams: self.streams,
                eps: self.eps,
            }),
            &[],
            None,
        )
    }

    /// Records the injection into `r` (`[T, HC * E]`) of `emb` (`[T, E]`, the gathered
    /// rows), resuming the convolution from `hist` (`[(Kp - 1) * N, HC * E]`).
    pub fn build(&self, r: &SymTensor, emb: &SymTensor, hist: &SymTensor) -> PleOut {
        let st = self.streams;
        let (e, hcd) = (st.width, st.dim());
        let key = within("key_proj", || project(emb, self.kinds.key, hcd, e));
        let key = within("norm_key", || self.group_norm(&key));
        let value = within("value_proj", || project(emb, self.kinds.value, e, e));
        let query = within("norm_query", || self.group_norm(r));
        let gated = within("gate", || {
            key.record_named(
                CustomData::new(PleGateOp { streams: st }),
                &[&query, &value],
                None,
            )
        });
        let xn = within("norm_conv", || self.group_norm(&gated));
        let conv = within("conv", || {
            xn.record_named(
                CustomData::new(GdnConvOp {
                    channels: hcd,
                    width: self.conv_width,
                    dilation: self.ngram,
                }),
                &[hist],
                None,
            )
        });
        let r = add(&add(r, &gated), &conv);
        PleOut { r, xn }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash() -> PleHash {
        PleHash {
            ngram: 3,
            heads_per_ngram: 2,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 10, 20, 30],
            vocab_sizes: vec![10, 10, 10, 10],
            eos: 1,
        }
    }

    /// The rows by the spec's formula for a window `ctx` (newest first).
    fn rows_of(ctx: [u64; 3]) -> Vec<usize> {
        let h = hash();
        let mut rows = Vec::new();
        for len in 2..=3 {
            let mixed = (0..len).fold(0u64, |a, j| a ^ ctx[j].wrapping_mul(h.multipliers[j]));
            for g in 0..2 {
                let k = (len - 2) * 2 + g;
                rows.push((mixed % h.vocab_sizes[k] + h.offsets[k]) as usize);
            }
        }
        rows
    }

    #[test]
    fn test_ple_rows_hash_the_token_and_the_ones_before_it() {
        assert_eq!(hash().rows(&[9, 4], 6), rows_of([6, 4, 9]));
    }

    #[test]
    fn test_ple_rows_fill_a_sequence_s_start_with_eos() {
        assert_eq!(hash().rows(&[], 6), rows_of([6, 1, 1]));
        assert_eq!(hash().rows(&[4], 6), rows_of([6, 4, 1]));
    }

    #[test]
    fn test_ple_rows_cut_the_window_at_an_eos_but_keep_the_token_s_own() {
        // The EOS one back replaces itself and the older 9.
        assert_eq!(hash().rows(&[9, 1], 6), rows_of([6, 1, 1]));
        assert_eq!(hash().rows(&[9, 4], 1), rows_of([1, 4, 9]));
    }

    #[test]
    fn test_ple_rows_wrap_their_products() {
        let h = PleHash {
            multipliers: vec![u64::MAX, u64::MAX - 1, 3],
            ..hash()
        };
        let mixed = 6u64.wrapping_mul(u64::MAX) ^ 4u64.wrapping_mul(u64::MAX - 1);
        assert_eq!(h.rows(&[4], 6)[0], (mixed % 10) as usize);
    }

    #[test]
    fn test_ple_table_decodes_and_scales_its_rows() {
        let raw: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let table = PleTable {
            kind: Kind::F32,
            raw: &raw,
            head_dim: 2,
            scale: Some(0.5),
        };
        assert_eq!(
            table.embed(&[2, 0]).expect("rows in range"),
            [2.5, 3.0, 0.5, 1.0]
        );
        assert!(table.embed(&[3]).is_err());
    }
}
