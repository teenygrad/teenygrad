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

//! VITS's text encoder (`enc_p`): phoneme ids `[T, 1]` to hidden states `[T, 192]` and the
//! prior's statistics `[T, 384]` (mean, then log std).
//!
//! ```text
//! x = emb(ids) * sqrt(192)
//! for i in 0..6:
//!     x = norm_1(x + conv_o(rel_attention(conv_q, conv_k, conv_v of x)))   2 heads, window 4
//!     x = norm_2(x + conv_2(relu(conv_1(x))))                            192 -> 768 -> 192, width 3
//! stats = proj(x)                                                        192 -> 384
//! ```
//!
//! `conv_q`, `conv_k` and `conv_v` run as one 192 -> 576 projection; each residual add runs
//! inside the convolution before it, so a layer is 6 launches.

use anyhow::{Result, ensure};
use teeny_core::graph::{CustomData, SymTensor};

use super::kernels::{Conv1d, Conv1dOp, EmbedOp, Pre, RelAttentionOp, RowNormOp};
use super::weights::{Layout, Prepared, Voice, pack_conv};

/// LayerNorm's epsilon in VITS's `commons.LayerNorm`.
const EPS: f32 = 1e-5;

/// The encoder's shape, read from a voice's weights.
#[derive(Clone, Debug)]
pub struct EncoderConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub filter: usize,
    pub ffn_width: usize,
    pub layers: usize,
    pub heads: usize,
    pub window: usize,
}

impl EncoderConfig {
    pub fn from_voice(voice: &Voice) -> Result<Self> {
        let emb = voice.shape("enc_p.emb.weight")?;
        let rel = voice.shape("enc_p.encoder.attn_layers.0.emb_rel_k")?; // [1, 2W + 1, d]
        let ffn = voice.shape("enc_p.encoder.ffn_layers.0.conv_1.weight")?; // [filter, hidden, K]
        let mut layers = 0;
        while voice.has(&format!("enc_p.encoder.attn_layers.{layers}.conv_q.weight")) {
            layers += 1;
        }
        ensure!(
            layers > 0 && rel[0] == 1,
            "voice {}: unexpected encoder",
            voice.name
        );
        Ok(Self {
            vocab: emb[0],
            hidden: emb[1],
            filter: ffn[0],
            ffn_width: ffn[2],
            layers,
            heads: emb[1] / rel[2],
            window: (rel[1] - 1) / 2,
        })
    }
}

/// The encoder's outputs.
pub struct EncoderNodes {
    /// `[T, hidden]`, the encoder's hidden states (what VITS calls `x`).
    pub x: SymTensor,
    /// `[T, 2 * hidden]`: `m_p` in the first half of each row, `logs_p` in the second.
    pub stats: SymTensor,
}

fn record(x: &SymTensor, op: CustomData, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(op, others, None).named(name.to_string())
}

fn conv(x: &SymTensor, c: Conv1d, others: &[&SymTensor], name: &str) -> SymTensor {
    record(x, CustomData::new(Conv1dOp::<f32>::new(c)), others, name)
}

/// Records the encoder on phoneme ids (`[T, 1]`, as floats), with the weights it fused.
pub fn build_encoder(
    cfg: &EncoderConfig,
    voice: &Voice,
    ids: &SymTensor,
) -> Result<(EncoderNodes, Prepared)> {
    let h = cfg.hidden;
    let mut prepared = Prepared::new();
    let mut x = record(
        ids,
        CustomData::new(EmbedOp::<f32>::new(cfg.vocab, h, (h as f32).sqrt())),
        &[],
        "enc_p.emb",
    );
    for i in 0..cfg.layers {
        let a = format!("enc_p.encoder.attn_layers.{i}");
        // q, k and v as one projection: output channels [q | k | v].
        let mut ws = Vec::new();
        let mut bias = Vec::new();
        for part in ["conv_q", "conv_k", "conv_v"] {
            ws.push(voice.conv_raw(&format!("{a}.{part}.weight"))?.0);
            bias.extend(voice.tensor(&format!("{a}.{part}.bias"), Layout::AsIs)?);
        }
        prepared.insert(
            format!("{a}.qkv.weight"),
            pack_conv(1, h, 3 * h, |_, ci, co| ws[co / h][(co % h) * h + ci]),
        );
        prepared.insert(format!("{a}.qkv.bias"), bias);
        let qkv = conv(&x, Conv1d::new(h, 3 * h, 1, 1), &[], &format!("{a}.qkv"));
        let att = record(
            &qkv,
            CustomData::new(RelAttentionOp::<f32>::new(
                cfg.heads,
                h / cfg.heads,
                cfg.window,
            )),
            &[],
            &a,
        );
        let y = conv(
            &att,
            Conv1d::new(h, h, 1, 1).add(),
            &[&x],
            &format!("{a}.conv_o"),
        );
        x = record(
            &y,
            CustomData::new(RowNormOp::<f32>::new(h, EPS)),
            &[],
            &format!("enc_p.encoder.norm_layers_1.{i}"),
        );
        let f = format!("enc_p.encoder.ffn_layers.{i}");
        let mid = conv(
            &x,
            Conv1d::new(h, cfg.filter, cfg.ffn_width, 1),
            &[],
            &format!("{f}.conv_1"),
        );
        let y = conv(
            &mid,
            Conv1d::new(cfg.filter, h, cfg.ffn_width, 1)
                .pre(Pre::LeakyRelu(0.0))
                .add(),
            &[&x],
            &format!("{f}.conv_2"),
        );
        x = record(
            &y,
            CustomData::new(RowNormOp::<f32>::new(h, EPS)),
            &[],
            &format!("enc_p.encoder.norm_layers_2.{i}"),
        );
    }
    let stats = conv(&x, Conv1d::new(h, 2 * h, 1, 1), &[], "enc_p.proj");
    Ok((EncoderNodes { x, stats }, prepared))
}
