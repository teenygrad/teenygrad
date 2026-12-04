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

//! A plain f32 CPU forward pass of GigaChat4, straight from the GGUF.
//!
//! It exists to pin down the architecture before the GPU kernels: every step follows
//! llama.cpp's `src/models/gigachat4.cpp` (and the ggml ops it calls) one for one, with
//! weights decoded on the fly, so the GPU path has a trustworthy model to match.
//! It is slow (seconds per token) and keeps everything in host memory.
//!
//! Not covered: the MTP block.

use rayon::prelude::*;

use super::config::Config;
use super::gguf::Gguf;

/// One layer's carried state.
enum LayerState {
    /// Gated DeltaNet: the last `conv_kernel - 1` convolution inputs (oldest first)
    /// and one `S_v x S_v` state per value head, stored transposed as ggml does
    /// (`m[j * S_v + i] = S[i][j]`).
    Recurrent {
        conv: Vec<Vec<f32>>,
        state: Vec<Vec<f32>>,
    },
    /// MLA: per position, the normalised latent (`kv_lora`) then the rotated key
    /// (`rope_dims`), and the DSA indexer's key.
    Attention {
        cache: Vec<Vec<f32>>,
        index: Vec<Vec<f32>>,
    },
}

pub struct Reference<'g> {
    g: &'g Gguf,
    pub cfg: Config,
    layers: Vec<LayerState>,
    pos: usize,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    // ggml_softplus: log(1 + exp(x)), returning x past 20 where they agree in f32.
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// ggml_swiglu_clamp: the gate is capped above at `limit`, the up projection to ±`limit`.
fn swiglu_clamp(gate: &[f32], up: &[f32], limit: f32) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let g = g.min(limit);
            silu(g) * u.clamp(-limit, limit)
        })
        .collect()
}

/// RMS-normalises each `dim`-long row of `x` in place, then multiplies by `w`.
fn rms_norm(x: &mut [f32], dim: usize, w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(dim) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for (v, w) in row.iter_mut().zip(w) {
            *v *= r * w;
        }
    }
}

impl<'g> Reference<'g> {
    pub fn new(g: &'g Gguf) -> anyhow::Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let mut me = Self {
            g,
            cfg,
            layers: Vec::new(),
            pos: 0,
        };
        me.reset();
        Ok(me)
    }

    pub fn reset(&mut self) {
        let c = &self.cfg;
        let conv_dim = 2 * c.ssm_k_heads * c.ssm_state + c.ssm_v_heads * c.ssm_state;
        self.layers = (0..c.layers)
            .map(|l| {
                if c.is_recurrent(l) {
                    LayerState::Recurrent {
                        conv: vec![vec![0.0; conv_dim]; c.conv_kernel - 1],
                        state: vec![vec![0.0; c.ssm_state * c.ssm_state]; c.ssm_v_heads],
                    }
                } else {
                    LayerState::Attention {
                        cache: Vec::new(),
                        index: Vec::new(),
                    }
                }
            })
            .collect();
        self.pos = 0;
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn vec(&self, name: &str) -> anyhow::Result<Vec<f32>> {
        self.g.f32(name)
    }

    /// `x` (`t` rows of the weight's `ne[0]`) times the weight's rows
    /// `[first, first + count)`, giving `t` rows of `count`.
    fn matmul_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
        x: &[f32],
        t: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let inner = self.g.info(name)?.row();
        anyhow::ensure!(
            x.len() == t * inner,
            "{name}: input of {} for {t} rows of {inner}",
            x.len()
        );
        const CHUNK: usize = 32;
        // Output rows of the weight first, so each chunk owns a contiguous slice.
        let mut by_row = vec![0.0f32; count * t];
        by_row.par_chunks_mut(CHUNK * t).enumerate().try_for_each(
            |(ci, out)| -> anyhow::Result<()> {
                let rows = out.len() / t;
                let mut w = Vec::with_capacity(rows * inner);
                self.g.rows(name, first + ci * CHUNK, rows, &mut w)?;
                for (r, wr) in w.chunks_exact(inner).enumerate() {
                    for (ti, xr) in x.chunks_exact(inner).enumerate() {
                        out[r * t + ti] = dot(wr, xr);
                    }
                }
                Ok(())
            },
        )?;
        let mut out = vec![0.0f32; t * count];
        for r in 0..count {
            for ti in 0..t {
                out[ti * count + r] = by_row[r * t + ti];
            }
        }
        Ok(out)
    }

    fn matmul(&self, name: &str, x: &[f32], t: usize) -> anyhow::Result<Vec<f32>> {
        let info = self.g.info(name)?;
        let rows = info.elements() / info.row();
        self.matmul_rows(name, 0, rows, x, t)
    }

    /// GigaChat4's gated RMS norm (`build_gated_norm`): the normalised rows times
    /// `2 sigmoid(down(silu(up(normed))))`, a rank-`norm_gate_rank` gate.
    fn gated_norm(&self, prefix: &str, x: &[f32], dim: usize) -> anyhow::Result<Vec<f32>> {
        let t = x.len() / dim;
        let mut out = x.to_vec();
        rms_norm(
            &mut out,
            dim,
            &self.vec(&format!("{prefix}.weight"))?,
            self.cfg.eps,
        );
        let mut gate = self.matmul(&format!("{prefix}_gate_up.weight"), &out, t)?;
        gate.iter_mut().for_each(|v| *v = silu(*v));
        let gate = self.matmul(&format!("{prefix}_gate_down.weight"), &gate, t)?;
        for (v, g) in out.iter_mut().zip(gate) {
            *v *= 2.0 * sigmoid(g);
        }
        Ok(out)
    }

    /// Feeds `tokens` at the next positions and returns the last token's logits.
    pub fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let c = self.cfg.clone();
        let t = tokens.len();
        anyhow::ensure!(t > 0, "no tokens");
        let mut x = Vec::with_capacity(t * c.embd);
        for &tok in tokens {
            self.g.rows("token_embd.weight", tok as usize, 1, &mut x)?;
        }
        for l in 0..c.layers {
            let p = format!("blk.{l}");
            let h = self.gated_norm(&format!("{p}.attn_norm"), &x, c.embd)?;
            let a = if c.is_recurrent(l) {
                self.delta_net(l, &h, t)?
            } else {
                self.mla(l, &h, t)?
            };
            let a = self.gated_norm(&format!("{p}.post_attention_norm"), &a, c.embd)?;
            x.iter_mut().zip(&a).for_each(|(x, a)| *x += a);
            let h = self.gated_norm(&format!("{p}.ffn_norm"), &x, c.embd)?;
            let f = if l < c.dense_lead {
                self.ffn(&p, "", &h, t, c.clamp_shexp[l])?
            } else {
                self.moe(l, &h, t)?
            };
            let f = self.gated_norm(&format!("{p}.post_ffw_norm"), &f, c.embd)?;
            x.iter_mut().zip(&f).for_each(|(x, f)| *x += f);
        }
        self.pos += t;
        let last = &x[(t - 1) * c.embd..];
        let h = self.gated_norm("output_norm", last, c.embd)?;
        let mut logits = self.matmul("output.weight", &h, 1)?;
        if c.softcap > 0.0 {
            logits
                .iter_mut()
                .for_each(|v| *v = c.softcap * (*v / c.softcap).tanh());
        }
        Ok(logits)
    }

    /// A SwiGLU feed-forward block (`ffn_{gate,up,down}{suffix}`).
    fn ffn(
        &self,
        p: &str,
        suffix: &str,
        x: &[f32],
        t: usize,
        limit: f32,
    ) -> anyhow::Result<Vec<f32>> {
        let gate = self.matmul(&format!("{p}.ffn_gate{suffix}.weight"), x, t)?;
        let up = self.matmul(&format!("{p}.ffn_up{suffix}.weight"), x, t)?;
        let act = swiglu_clamp(&gate, &up, limit);
        self.matmul(&format!("{p}.ffn_down{suffix}.weight"), &act, t)
    }

    /// The routed experts plus the shared expert (`build_moe_ffn`, sigmoid gating).
    fn moe(&self, l: usize, x: &[f32], t: usize) -> anyhow::Result<Vec<f32>> {
        let c = &self.cfg;
        let p = format!("blk.{l}");
        let logits = self.matmul(&format!("{p}.ffn_gate_inp.weight"), x, t)?;
        let bias = self.vec(&format!("{p}.exp_probs_b.bias"))?;
        // Per expert, the tokens routed to it and their weights.
        let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.experts];
        for ti in 0..t {
            let probs: Vec<f32> = logits[ti * c.experts..(ti + 1) * c.experts]
                .iter()
                .map(|&v| sigmoid(v))
                .collect();
            let mut order: Vec<usize> = (0..c.experts).collect();
            // The bias steers selection only; the weights are the unbiased probabilities.
            order.sort_by(|&a, &b| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])));
            let chosen = &order[..c.experts_used];
            let mut sum: f32 = chosen.iter().map(|&e| probs[e]).sum();
            if c.expert_norm {
                sum = sum.max(6.103_515_6e-5);
            } else {
                sum = 1.0;
            }
            for &e in chosen {
                routed[e].push((ti, probs[e] / sum * c.expert_scale));
            }
        }
        let mut out = self.ffn(&p, "_shexp", x, t, c.clamp_shexp[l])?;
        for (e, toks) in routed.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
            let n = toks.len();
            let xs: Vec<f32> = toks
                .iter()
                .flat_map(|&(ti, _)| x[ti * c.embd..(ti + 1) * c.embd].iter().copied())
                .collect();
            let gate = self.matmul_rows(
                &format!("{p}.ffn_gate_exps.weight"),
                e * c.ff_exp,
                c.ff_exp,
                &xs,
                n,
            )?;
            let up = self.matmul_rows(
                &format!("{p}.ffn_up_exps.weight"),
                e * c.ff_exp,
                c.ff_exp,
                &xs,
                n,
            )?;
            let act = swiglu_clamp(&gate, &up, c.clamp_exp[l]);
            let down = self.matmul_rows(
                &format!("{p}.ffn_down_exps.weight"),
                e * c.embd,
                c.embd,
                &act,
                n,
            )?;
            for (k, &(ti, w)) in toks.iter().enumerate() {
                let o = &mut out[ti * c.embd..(ti + 1) * c.embd];
                o.iter_mut()
                    .zip(&down[k * c.embd..(k + 1) * c.embd])
                    .for_each(|(o, d)| *o += w * d);
            }
        }
        Ok(out)
    }

    /// A Gated DeltaNet layer (`build_layer_attn_linear`), token by token.
    fn delta_net(&mut self, l: usize, x: &[f32], t: usize) -> anyhow::Result<Vec<f32>> {
        let c = self.cfg.clone();
        let p = format!("blk.{l}");
        let sv = c.ssm_state;
        let key_dim = c.ssm_k_heads * sv;
        let value_dim = c.ssm_v_heads * sv;
        let conv_dim = 2 * key_dim + value_dim;
        let repeat = c.ssm_v_heads / c.ssm_k_heads;

        let qkv = self.matmul(&format!("{p}.attn_qkv.weight"), x, t)?;
        let z = self.matmul(&format!("{p}.attn_gate.weight"), x, t)?;
        let beta = self.matmul(&format!("{p}.ssm_beta.weight"), x, t)?;
        let alpha = self.matmul(&format!("{p}.ssm_alpha.weight"), x, t)?;
        let dt = self.vec(&format!("{p}.ssm_dt.bias"))?;
        let a = self.vec(&format!("{p}.ssm_a"))?;
        let conv_w = self.vec(&format!("{p}.ssm_conv1d.weight"))?;
        let norm_w = self.vec(&format!("{p}.ssm_norm.weight"))?;
        let k = c.conv_kernel;

        let LayerState::Recurrent { conv, state } = &mut self.layers[l] else {
            anyhow::bail!("layer {l} is not recurrent");
        };
        let mut y = vec![0.0f32; t * value_dim];
        for ti in 0..t {
            // The causal depthwise convolution over the last `k` inputs, then SiLU.
            let cur = &qkv[ti * conv_dim..(ti + 1) * conv_dim];
            let mut mixed = vec![0.0f32; conv_dim];
            for (ch, m) in mixed.iter_mut().enumerate() {
                let w = &conv_w[ch * k..(ch + 1) * k];
                let mut s = 0.0;
                for (i, past) in conv.iter().enumerate() {
                    s += past[ch] * w[i];
                }
                s += cur[ch] * w[k - 1];
                *m = silu(s);
            }
            conv.remove(0);
            conv.push(cur.to_vec());

            // ggml's GDN L2 norm: x / sqrt(sum x^2 + eps).
            let l2 = |v: &mut [f32]| {
                for head in v.chunks_exact_mut(sv) {
                    let r = 1.0 / (head.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                    head.iter_mut().for_each(|x| *x *= r);
                }
            };
            let (q, rest) = mixed.split_at_mut(key_dim);
            let (kk, v) = rest.split_at_mut(key_dim);
            l2(q);
            l2(kk);
            let scale = 1.0 / (sv as f32).sqrt();
            let yt = &mut y[ti * value_dim..(ti + 1) * value_dim];
            state
                .par_iter_mut()
                .zip(yt.par_chunks_mut(sv))
                .enumerate()
                .for_each(|(h, (m, out))| {
                    let kh = h / repeat;
                    let qh = &q[kh * sv..(kh + 1) * sv];
                    let khv = &kk[kh * sv..(kh + 1) * sv];
                    let vh = &v[h * sv..(h + 1) * sv];
                    let b = sigmoid(beta[ti * c.ssm_v_heads + h]);
                    let g = softplus(alpha[ti * c.ssm_v_heads + h] + dt[h]) * a[h];
                    let decay = g.exp();
                    m.iter_mut().for_each(|s| *s *= decay);
                    for j in 0..sv {
                        let row = &mut m[j * sv..(j + 1) * sv];
                        let delta = (vh[j] - dot(row, khv)) * b;
                        row.iter_mut().zip(khv).for_each(|(s, k)| *s += k * delta);
                        out[j] = dot(row, qh) * scale;
                    }
                });
        }
        rms_norm(&mut y, sv, &norm_w, c.eps);
        for (v, zv) in y.iter_mut().zip(&z) {
            *v *= 2.0 * sigmoid(*zv);
        }
        self.matmul(&format!("{p}.ssm_out.weight"), &y, t)
    }

    /// Rotates consecutive pairs (`LLAMA_ROPE_TYPE_NORM`) of `v` for position `pos`.
    fn rope(&self, v: &mut [f32], pos: usize) {
        let corr = self.cfg.yarn_corr_dims();
        for (i, pair) in v.chunks_exact_mut(2).enumerate() {
            let th = self.cfg.rope_theta(pos, i, corr);
            let (s, co) = th.sin_cos();
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * co - b * s;
            pair[1] = a * s + b * co;
        }
    }

    /// Rotates the first `rope_dims` of `v` as NEOX halves (`LLAMA_ROPE_TYPE_NEOX`):
    /// element `i` pairs with `i + rope_dims / 2`. The indexer's rotation.
    fn rope_neox(&self, v: &mut [f32], pos: usize) {
        let corr = self.cfg.yarn_corr_dims();
        let half = self.cfg.rope_dims / 2;
        for i in 0..half {
            let th = self.cfg.rope_theta(pos, i, corr);
            let (s, co) = th.sin_cos();
            let (a, b) = (v[i], v[i + half]);
            v[i] = a * co - b * s;
            v[i + half] = a * s + b * co;
        }
    }

    /// The DSA lightning indexer (`build_indexer_mask`): stores this chunk's indexer
    /// keys and returns, per token, the positions its attention may read: all of them
    /// up to `idx_top_k`, else the `idx_top_k` with the highest
    /// `sum_h relu(q_h . k) w_h`.
    fn indexer(
        &mut self,
        l: usize,
        x: &[f32],
        qr: &[f32],
        t: usize,
    ) -> anyhow::Result<Vec<Option<Vec<usize>>>> {
        let c = self.cfg.clone();
        let p = format!("blk.{l}");
        let (heads, dim) = (c.idx_heads, c.idx_dim);
        let mut iq = self.matmul(&format!("{p}.indexer.attn_q_b.weight"), qr, t)?;
        let mut ik = self.matmul(&format!("{p}.indexer.attn_k.weight"), x, t)?;
        // Its own eps, and a plain RMS norm.
        rms_norm(
            &mut ik,
            dim,
            &self.vec(&format!("{p}.indexer.k_norm.weight"))?,
            1e-6,
        );
        let mut iw = self.matmul(&format!("{p}.indexer.proj.weight"), x, t)?;
        let scale = 1.0 / ((dim * heads) as f32).sqrt();
        iw.iter_mut().for_each(|v| *v *= scale);
        let base = self.pos;
        for ti in 0..t {
            self.rope_neox(&mut ik[ti * dim..(ti + 1) * dim], base + ti);
            for h in 0..heads {
                let at = (ti * heads + h) * dim;
                self.rope_neox(&mut iq[at..at + dim], base + ti);
            }
        }
        let LayerState::Attention { index, .. } = &mut self.layers[l] else {
            anyhow::bail!("layer {l} is not an attention layer");
        };
        index.extend(ik.chunks_exact(dim).map(<[f32]>::to_vec));
        let index: &Vec<Vec<f32>> = index;
        Ok((0..t)
            .into_par_iter()
            .map(|ti| {
                let seen = base + ti + 1;
                if seen <= c.idx_top_k {
                    return None;
                }
                let qt = &iq[ti * heads * dim..(ti + 1) * heads * dim];
                let wt = &iw[ti * heads..(ti + 1) * heads];
                let score: Vec<f32> = index[..seen]
                    .iter()
                    .map(|k| {
                        qt.chunks_exact(dim)
                            .zip(wt)
                            .map(|(q, w)| dot(q, k).max(0.0) * w)
                            .sum()
                    })
                    .collect();
                let mut order: Vec<usize> = (0..seen).collect();
                order.select_nth_unstable_by(c.idx_top_k - 1, |&a, &b| {
                    score[b].total_cmp(&score[a])
                });
                order.truncate(c.idx_top_k);
                Some(order)
            })
            .collect())
    }

    /// A multi-head latent attention layer (`build_layer_attn_mla`), in the absorbed
    /// form llama.cpp runs: queries move into the latent space, so the cache keeps
    /// one latent plus one rotated key per position.
    fn mla(&mut self, l: usize, x: &[f32], t: usize) -> anyhow::Result<Vec<f32>> {
        let c = self.cfg.clone();
        let p = format!("blk.{l}");
        let nope = c.head_k - c.rope_dims;
        let lat = c.kv_lora;
        let gate = self.matmul(&format!("{p}.attn_gate.weight"), x, t)?;

        let qr = self.matmul(&format!("{p}.attn_q_a.weight"), x, t)?;
        let mut qr = self.gated_norm(&format!("{p}.attn_q_a_norm"), &qr, c.q_lora)?;
        let alpha_q = (c.embd as f32 / c.q_lora as f32).sqrt();
        qr.iter_mut().for_each(|v| *v *= alpha_q);
        let mut q = self.matmul(&format!("{p}.attn_q_b.weight"), &qr, t)?;
        let selected = self.indexer(l, x, &qr, t)?;

        let kv = self.matmul(&format!("{p}.attn_kv_a_mqa.weight"), x, t)?;
        let (mut cmpr, mut kpe) = (
            Vec::with_capacity(t * lat),
            Vec::with_capacity(t * c.rope_dims),
        );
        for row in kv.chunks_exact(lat + c.rope_dims) {
            cmpr.extend_from_slice(&row[..lat]);
            kpe.extend_from_slice(&row[lat..]);
        }
        let mut cmpr = self.gated_norm(&format!("{p}.attn_kv_a_norm"), &cmpr, lat)?;
        let alpha_kv = (c.embd as f32 / lat as f32).sqrt();
        cmpr.iter_mut().for_each(|v| *v *= alpha_kv);

        let wk_b = self.vec(&format!("{p}.attn_k_b.weight"))?; // [head][lat][nope]
        let wv_b = self.vec(&format!("{p}.attn_v_b.weight"))?; // [head][head_v][lat]
        let base = self.pos;
        for ti in 0..t {
            self.rope(
                &mut kpe[ti * c.rope_dims..(ti + 1) * c.rope_dims],
                base + ti,
            );
            for h in 0..c.heads {
                let at = (ti * c.heads + h) * c.head_k + nope;
                self.rope(&mut q[at..at + c.rope_dims], base + ti);
            }
        }
        let LayerState::Attention { cache, .. } = &mut self.layers[l] else {
            anyhow::bail!("layer {l} is not an attention layer");
        };
        for ti in 0..t {
            let mut row = cmpr[ti * lat..(ti + 1) * lat].to_vec();
            row.extend_from_slice(&kpe[ti * c.rope_dims..(ti + 1) * c.rope_dims]);
            cache.push(row);
        }
        let scale = c.kq_scale();
        let cache: &Vec<Vec<f32>> = cache;
        let mut out = vec![0.0f32; t * c.heads * c.head_v];
        out.par_chunks_mut(c.head_v)
            .enumerate()
            .for_each(|(idx, o)| {
                let (ti, h) = (idx / c.heads, idx % c.heads);
                let qh = &q[(ti * c.heads + h) * c.head_k..][..c.head_k];
                // The no-RoPE query absorbed into the latent space: wk_b^T q_nope.
                let mut qa = vec![0.0f32; lat];
                for (ci, v) in qa.iter_mut().enumerate() {
                    *v = dot(&wk_b[(h * lat + ci) * nope..][..nope], &qh[..nope]);
                }
                let seen = base + ti + 1;
                let all: Vec<usize>;
                let keys = match &selected[ti] {
                    Some(sel) => sel,
                    None => {
                        all = (0..seen).collect();
                        &all
                    }
                };
                let mut s: Vec<f32> = keys
                    .iter()
                    .map(|&p| {
                        let k = &cache[p];
                        (dot(&qa, &k[..lat]) + dot(&qh[nope..], &k[lat..])) * scale
                    })
                    .collect();
                let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                s.iter_mut().for_each(|v| {
                    *v = (*v - mx).exp();
                    sum += *v;
                });
                let mut ol = vec![0.0f32; lat];
                for (w, &p) in s.iter().zip(keys) {
                    let k = &cache[p];
                    let w = w / sum;
                    ol.iter_mut().zip(&k[..lat]).for_each(|(o, k)| *o += w * k);
                }
                for (e, v) in o.iter_mut().enumerate() {
                    *v = dot(&wv_b[(h * c.head_v + e) * lat..][..lat], &ol);
                }
            });
        for (v, g) in out.iter_mut().zip(&gate) {
            *v *= sigmoid(*g);
        }
        self.matmul(&format!("{p}.attn_output.weight"), &out, t)
    }
}
