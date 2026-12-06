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

//! A plain f32 CPU forward pass of Qwen4, one token at a time, straight from the GGUF.
//!
//! It pins down the architecture before the GPU kernels: each step follows llama.cpp's
//! `src/models/qwen4exp.cpp` as written up in SPEC.md (cited as "spec N"), with weights
//! decoded on the fly. Slow (about a second per token) and all in host memory.
//!
//! Not covered: the MTP block, and the indexer's sparse block selection. The indexer
//! keeps the top `idx_top_k` tokens' worth of blocks plus the current block's tail
//! (spec 4.3), which is every earlier token until a sequence passes `idx_top_k`
//! tokens, so up to that length dense causal attention is exact.

use rayon::prelude::*;

use super::config::Config;
use crate::models::gigachat4::gguf::Gguf;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// RMS norm of each `dim`-wide row of `x`, times `w` (one row's width, or all of `x`).
fn rms_norm(x: &mut [f32], dim: usize, w: &[f32], eps: f32) {
    for (r, row) in x.chunks_exact_mut(dim).enumerate() {
        let scale = 1.0 / (dot(row, row) / dim as f32 + eps).sqrt();
        let w = if w.len() == dim {
            w
        } else {
            &w[r * dim..(r + 1) * dim]
        };
        for (v, w) in row.iter_mut().zip(w) {
            *v *= scale * w;
        }
    }
}

/// `x / sqrt(sum(x^2) + eps)` per `dim`-wide row (ggml's l2_norm).
fn l2_norm(x: &mut [f32], dim: usize, eps: f32) {
    for row in x.chunks_exact_mut(dim) {
        let scale = 1.0 / (dot(row, row) + eps).sqrt();
        row.iter_mut().for_each(|v| *v *= scale);
    }
}

/// One layer's carried state.
enum LayerState {
    Recurrent {
        /// The last `conv_kernel - 1` inputs of the convolution, oldest first.
        conv: Vec<Vec<f32>>,
        /// Per value head, `S[i][j]` with `i` over the key dims and `j` over the value dims.
        state: Vec<Vec<f32>>,
    },
    /// Per token, K then V (`kv_heads * head_dim` each).
    Attention {
        keys: Vec<Vec<f32>>,
        values: Vec<Vec<f32>>,
    },
}

pub struct Reference<'g> {
    g: &'g Gguf,
    pub cfg: Config,
    layers: Vec<LayerState>,
    /// The n-gram layer's convolution input history, oldest first.
    ple_hist: Vec<Vec<f32>>,
    tokens: Vec<u32>,
}

impl<'g> Reference<'g> {
    pub fn new(g: &'g Gguf) -> anyhow::Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let mut me = Self {
            g,
            cfg,
            layers: Vec::new(),
            ple_hist: Vec::new(),
            tokens: Vec::new(),
        };
        me.reset();
        Ok(me)
    }

    pub fn reset(&mut self) {
        let c = &self.cfg;
        self.layers = (0..c.layers)
            .map(|l| {
                if c.is_recurrent(l) {
                    LayerState::Recurrent {
                        conv: vec![vec![0.0; c.conv_dim()]; c.conv_kernel - 1],
                        state: vec![vec![0.0; c.ssm_state * c.ssm_state]; c.ssm_v_heads],
                    }
                } else {
                    LayerState::Attention {
                        keys: Vec::new(),
                        values: Vec::new(),
                    }
                }
            })
            .collect();
        self.ple_hist = vec![vec![0.0; c.hc_dim()]; (c.ple_conv - 1) * c.ple_ngram];
        self.tokens.clear();
    }

    fn vec(&self, name: &str) -> anyhow::Result<Vec<f32>> {
        self.g.f32(name)
    }

    /// The weight's rows `[first, first + count)` times `x` (one row's width).
    fn matvec_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
        x: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        let inner = self.g.info(name)?.row();
        anyhow::ensure!(
            x.len() == inner,
            "{name}: input of {} for rows of {inner}",
            x.len()
        );
        const CHUNK: usize = 64;
        let mut out = vec![0.0f32; count];
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .try_for_each(|(ci, out)| -> anyhow::Result<()> {
                let mut w = Vec::with_capacity(out.len() * inner);
                self.g.rows(name, first + ci * CHUNK, out.len(), &mut w)?;
                for (o, wr) in out.iter_mut().zip(w.chunks_exact(inner)) {
                    *o = dot(wr, x);
                }
                Ok(())
            })?;
        Ok(out)
    }

    fn matvec(&self, name: &str, x: &[f32]) -> anyhow::Result<Vec<f32>> {
        let info = self.g.info(name)?;
        self.matvec_rows(name, 0, info.elements() / info.row(), x)
    }

    /// RMS norm of each stream of `x` (`hc` rows of `embd`), times that stream's gamma.
    fn group_norm(&self, x: &[f32], name: &str) -> anyhow::Result<Vec<f32>> {
        let mut y = x.to_vec();
        rms_norm(&mut y, self.cfg.embd, &self.vec(name)?, self.cfg.eps);
        Ok(y)
    }

    /// The hyper-connection mix (spec 3): one `embd`-wide input for the block, and the
    /// stream weights its output goes back in with (none for the output head).
    fn hc_mix(
        &self,
        r: &[f32],
        norm: &str,
        down: &str,
        up: &str,
        inject: bool,
    ) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.cfg;
        let hc = c.hc as f32;
        let xn = self.group_norm(r, norm)?;
        let both = self.matvec(down, &xn)?;
        let lo: Vec<f32> = both[..c.hc_rank].iter().map(|v| silu(v / hc)).collect();
        let inj: Vec<f32> = if inject {
            both[c.hc_rank..c.hc_rank + c.hc]
                .iter()
                .map(|v| v / hc)
                .collect()
        } else {
            Vec::new()
        };
        let gate = self.matvec(up, &lo)?;
        let mut h = vec![0.0f32; c.embd];
        for s in 0..c.hc {
            for e in 0..c.embd {
                let i = s * c.embd + e;
                h[e] += xn[i] * sigmoid(gate[i]) / hc;
            }
        }
        Ok((h, inj))
    }

    /// Adds a block's output back to each stream, weighted by `2 sigmoid(inj)`.
    fn hc_combine(&self, r: &mut [f32], y: &[f32], inj: &[f32]) {
        for (stream, w) in r.chunks_exact_mut(self.cfg.embd).zip(inj) {
            let w = 2.0 * sigmoid(*w);
            stream.iter_mut().zip(y).for_each(|(r, y)| *r += w * y);
        }
    }

    /// The n-gram table rows of the newest token (spec 2.2).
    fn ple_rows(&self) -> Vec<usize> {
        let c = &self.cfg;
        let n = self.tokens.len();
        let mut ctx = vec![c.ple_eos; c.ple_ngram];
        ctx[0] = self.tokens[n - 1];
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
            let t = n.checked_sub(s + 1).map(|i| self.tokens[i]);
            cut |= t.is_none_or(|t| t == c.ple_eos);
            if !cut {
                *slot = t.unwrap_or(c.ple_eos);
            }
        }
        let mut rows = Vec::with_capacity(c.ple_heads());
        for len in 2..=c.ple_ngram {
            let mixed = (0..len).fold(0u64, |acc, j| {
                acc ^ u64::from(ctx[j]).wrapping_mul(c.ple_mult[j])
            });
            for g in 0..c.ple_heads_per_ngram {
                let h = (len - 2) * c.ple_heads_per_ngram + g;
                rows.push((mixed % c.ple_vocab[h] + c.ple_offsets[h]) as usize);
            }
        }
        rows
    }

    /// Adds the n-gram embedding to the residual (spec 2.3).
    fn ple(&mut self, l: usize, r: &mut [f32]) -> anyhow::Result<()> {
        let c = self.cfg.clone();
        let mut emb = Vec::with_capacity(c.embd);
        for row in self.ple_rows() {
            self.g
                .rows("per_layer_token_embd.weight", row, 1, &mut emb)?;
        }
        if let Ok(scale) = self.vec("per_layer_token_embd.scale") {
            emb.iter_mut().for_each(|v| *v *= scale[0]);
        }
        let p = |name: &str| format!("blk.{l}.{name}.weight");
        let key = self.group_norm(&self.matvec(&p("ple_key"), &emb)?, &p("ple_norm_key"))?;
        let value = self.matvec(&p("ple_value"), &emb)?;
        let query = self.group_norm(r, &p("ple_norm_query"))?;
        let mut gated = vec![0.0f32; c.hc_dim()];
        for s in 0..c.hc {
            let span = s * c.embd..(s + 1) * c.embd;
            let score = dot(&key[span.clone()], &query[span.clone()]) / (c.embd as f32).sqrt();
            let signed = score.signum() * score.abs().max(1e-6).sqrt();
            let gate = sigmoid(if score == 0.0 { 0.0 } else { signed });
            for (o, v) in gated[span].iter_mut().zip(&value) {
                *o = v * gate;
            }
        }
        let xn = self.group_norm(&gated, &p("ple_norm_conv"))?;
        let w = self.vec(&p("ple_conv1d"))?;
        // Taps k = 0..conv-1 read the inputs (conv-1-k)*ngram steps back; the newest is xn.
        let back = |steps: usize, ch: usize| -> f32 {
            if steps == 0 {
                xn[ch]
            } else {
                self.ple_hist[self.ple_hist.len() - steps][ch]
            }
        };
        for ch in 0..c.hc_dim() {
            let mut acc = 0.0f32;
            for k in 0..c.ple_conv {
                acc += w[ch * c.ple_conv + k] * back((c.ple_conv - 1 - k) * c.ple_ngram, ch);
            }
            r[ch] += gated[ch] + silu(acc);
        }
        self.ple_hist.remove(0);
        self.ple_hist.push(xn);
        Ok(())
    }

    /// Feeds one token and returns the logits after it.
    pub fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        let c = self.cfg.clone();
        self.tokens.push(token);
        let mut x0 = Vec::with_capacity(c.embd);
        self.g
            .rows("token_embd.weight", token as usize, 1, &mut x0)?;
        let mut r: Vec<f32> = x0.repeat(c.hc);
        for l in 0..c.layers {
            if l == c.ple_layer {
                self.ple(l, &mut r)?;
            }
            let p = |name: &str| format!("blk.{l}.{name}.weight");
            let (h, inj) = self.hc_mix(
                &r,
                &p("hc_attn_norm"),
                &p("hc_attn_down_inject"),
                &p("hc_attn_up"),
                true,
            )?;
            let y = if c.is_recurrent(l) {
                self.delta_net(l, &h)?
            } else {
                self.attention(l, &h)?
            };
            self.hc_combine(&mut r, &y, &inj);
            let (h, inj) = self.hc_mix(
                &r,
                &p("hc_ffn_norm"),
                &p("hc_ffn_down_inject"),
                &p("hc_ffn_up"),
                true,
            )?;
            let y = self.ffn(l, &h)?;
            self.hc_combine(&mut r, &y, &inj);
        }
        let (h, _) = self.hc_mix(
            &r,
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            false,
        )?;
        self.matvec("output.weight", &h)
    }

    /// Gated DeltaNet (spec 4.1).
    fn delta_net(&mut self, l: usize, h: &[f32]) -> anyhow::Result<Vec<f32>> {
        let c = self.cfg.clone();
        let p = |name: &str| format!("blk.{l}.{name}");
        let (dk, hv, hk) = (c.ssm_state, c.ssm_v_heads, c.ssm_k_heads);
        let key_dim = dk * hk;
        let conv_dim = c.conv_dim();
        let qkvz = self.matvec(&p("attn_qkv_gate.weight"), h)?;
        let (qkv, z) = qkvz.split_at(conv_dim);
        let ba = self.matvec(&p("ssm_beta_alpha.weight"), h)?;
        let dt_bias = self.vec(&p("ssm_dt.bias"))?;
        let a = self.vec(&p("ssm_a"))?;
        let w = self.vec(&p("ssm_conv1d.weight"))?;
        let norm = self.vec(&p("ssm_norm.weight"))?;
        let LayerState::Recurrent { conv, state } = &mut self.layers[l] else {
            anyhow::bail!("layer {l} is not recurrent");
        };
        // Causal depthwise convolution over [conv state | x], then SiLU.
        let k = c.conv_kernel;
        let mut xc = vec![0.0f32; conv_dim];
        for (ch, o) in xc.iter_mut().enumerate() {
            let mut acc = w[ch * k + k - 1] * qkv[ch];
            for (t, past) in conv.iter().enumerate() {
                acc += w[ch * k + t] * past[ch];
            }
            *o = silu(acc);
        }
        conv.remove(0);
        conv.push(qkv.to_vec());
        let (q, rest) = xc.split_at_mut(key_dim);
        let (kk, v) = rest.split_at_mut(key_dim);
        l2_norm(q, dk, c.eps);
        l2_norm(kk, dk, c.eps);
        let scale = 1.0 / (dk as f32).sqrt();
        let mut o = vec![0.0f32; hv * dk];
        for head in 0..hv {
            let beta = sigmoid(ba[head]);
            let decay = (softplus(ba[hv + head] + dt_bias[head]) * a[head]).exp();
            let kh = head % hk;
            let qh = &q[kh * dk..(kh + 1) * dk];
            let khv = &kk[kh * dk..(kh + 1) * dk];
            let vh = &v[head * dk..(head + 1) * dk];
            let s = &mut state[head];
            s.iter_mut().for_each(|x| *x *= decay);
            for j in 0..dk {
                let mem: f32 = (0..dk).map(|i| s[i * dk + j] * khv[i]).sum();
                let d = beta * (vh[j] - mem);
                for i in 0..dk {
                    s[i * dk + j] += khv[i] * d;
                }
            }
            for j in 0..dk {
                o[head * dk + j] = (0..dk).map(|i| s[i * dk + j] * qh[i]).sum::<f32>() * scale;
            }
        }
        rms_norm(&mut o, dk, &norm, c.eps);
        for (o, z) in o.iter_mut().zip(z) {
            *o *= sigmoid(*z);
        }
        self.matvec(&p("ssm_out.weight"), &o)
    }

    /// Partial NEOX rope on the first `rope_dims` of each `head_dim` head.
    fn rope(&self, x: &mut [f32], pos: usize) {
        let c = &self.cfg;
        let half = c.rope_dims / 2;
        for head in x.chunks_exact_mut(c.head_dim) {
            for i in 0..half {
                let theta = pos as f32 * c.rope_base.powf(-2.0 * i as f32 / c.rope_dims as f32);
                let (sin, cos) = theta.sin_cos();
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * cos - b * sin;
                head[i + half] = a * sin + b * cos;
            }
        }
    }

    /// Gated full attention (spec 4.2), dense (see the module notes).
    fn attention(&mut self, l: usize, h: &[f32]) -> anyhow::Result<Vec<f32>> {
        let c = self.cfg.clone();
        let p = |name: &str| format!("blk.{l}.{name}.weight");
        let d = c.head_dim;
        let qg = self.matvec(&p("attn_q"), h)?;
        let mut q = Vec::with_capacity(c.heads * d);
        let mut gate = Vec::with_capacity(c.heads * d);
        for head in qg.chunks_exact(2 * d) {
            q.extend_from_slice(&head[..d]);
            gate.extend_from_slice(&head[d..]);
        }
        let mut k = self.matvec(&p("attn_k"), h)?;
        let v = self.matvec(&p("attn_v"), h)?;
        rms_norm(&mut q, d, &self.vec(&p("attn_q_norm"))?, c.eps);
        rms_norm(&mut k, d, &self.vec(&p("attn_k_norm"))?, c.eps);
        let pos = self.tokens.len() - 1;
        self.rope(&mut q, pos);
        self.rope(&mut k, pos);
        let LayerState::Attention { keys, values } = &mut self.layers[l] else {
            anyhow::bail!("layer {l} is not an attention layer");
        };
        keys.push(k);
        values.push(v);
        let group = c.heads / c.kv_heads;
        let scale = 1.0 / (d as f32).sqrt();
        let mut o = vec![0.0f32; c.heads * d];
        for head in 0..c.heads {
            let kv = head / group;
            let qh = &q[head * d..(head + 1) * d];
            let scores: Vec<f32> = keys
                .iter()
                .map(|k| dot(qh, &k[kv * d..(kv + 1) * d]) * scale)
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let oh = &mut o[head * d..(head + 1) * d];
            for (e, v) in exps.iter().zip(values.iter()) {
                for (o, v) in oh.iter_mut().zip(&v[kv * d..(kv + 1) * d]) {
                    *o += e / sum * v;
                }
            }
        }
        for (o, g) in o.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        self.matvec(&p("attn_output"), &o)
    }

    /// One SwiGLU expert: `rows` of the stacked gate/up tensors from `first`.
    fn swiglu(
        &self,
        gate: &str,
        up: &str,
        down: &str,
        h: &[f32],
        expert: usize,
        ff: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let g = self.matvec_rows(gate, expert * ff, ff, h)?;
        let u = self.matvec_rows(up, expert * ff, ff, h)?;
        let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let embd = self.cfg.embd;
        self.matvec_rows(down, expert * embd, embd, &a)
    }

    /// The MoE FFN with its gated shared expert (spec 4.4).
    fn ffn(&self, l: usize, h: &[f32]) -> anyhow::Result<Vec<f32>> {
        let c = &self.cfg;
        let p = |name: &str| format!("blk.{l}.{name}.weight");
        let logits = self.matvec(&p("ffn_gate_inp"), h)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let mut order: Vec<usize> = (0..c.experts).collect();
        order.sort_by(|a, b| exps[*b].total_cmp(&exps[*a]));
        let chosen = &order[..c.experts_used];
        let picked: f32 = chosen.iter().map(|e| exps[*e] / total).sum();
        let norm = picked.max(6.103_515_625e-5);
        let ff = self.g.info(&p("ffn_gate_exps"))?.ne[1];
        let mut y = vec![0.0f32; c.embd];
        for &e in chosen {
            let w = exps[e] / total / norm;
            let out = self.swiglu(
                &p("ffn_gate_exps"),
                &p("ffn_up_exps"),
                &p("ffn_down_exps"),
                h,
                e,
                ff,
            )?;
            y.iter_mut().zip(&out).for_each(|(y, o)| *y += w * o);
        }
        let sff = self.g.info(&p("ffn_gate_shexp"))?.ne[1];
        let shared = self.swiglu(
            &p("ffn_gate_shexp"),
            &p("ffn_up_shexp"),
            &p("ffn_down_shexp"),
            h,
            0,
            sff,
        )?;
        let gate = sigmoid(dot(&self.vec(&p("ffn_gate_inp_shexp"))?, h));
        y.iter_mut().zip(&shared).for_each(|(y, s)| *y += gate * s);
        Ok(y)
    }
}
