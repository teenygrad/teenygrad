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

//! GigaChat4's hyperparameters, read from the GGUF's `gigachat4.*` keys.

use super::gguf::Gguf;

#[derive(Debug, Clone)]
pub struct Config {
    pub vocab: usize,
    pub embd: usize,
    /// Trunk layers; the MTP block (`nextn_predict_layers`) follows them in the file.
    pub layers: usize,
    pub nextn: usize,
    pub dense_lead: usize,
    pub eps: f32,
    pub norm_gate_rank: usize,
    pub softcap: f32,

    // Feed-forward.
    pub ff: usize,
    pub ff_exp: usize,
    pub ff_shexp: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_scale: f32,
    pub expert_norm: bool,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,

    // Multi-head latent attention.
    pub heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    /// Per-head query/key length (no-RoPE part plus RoPE part) and value length.
    pub head_k: usize,
    pub head_v: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub rope_scale: f32,
    pub rope_orig_ctx: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_log_mul: f32,

    // DSA lightning indexer.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,

    // Gated DeltaNet.
    pub conv_kernel: usize,
    /// Key/value head dimension.
    pub ssm_state: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    /// Which trunk layers are recurrent (the rest are MLA).
    pub recurrent: Vec<bool>,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        let arch = g.str("general.architecture")?;
        anyhow::ensure!(arch == "gigachat4", "the GGUF is `{arch}`, not gigachat4");
        let k = |name: &str| format!("gigachat4.{name}");
        let u = |name: &str| g.usize(&k(name));
        let f = |name: &str| g.float(&k(name)).map(|v| v as f32);
        let floats = |name: &str| -> anyhow::Result<Vec<f32>> {
            g.array(&k(name))?
                .iter()
                .map(|v| match v {
                    super::gguf::Value::Float(x) => Ok(*x as f32),
                    other => anyhow::bail!("{name} holds {other:?}"),
                })
                .collect()
        };
        let nextn = u("nextn_predict_layers")?;
        let layers = u("block_count")? - nextn;
        let head_k_cache = u("attention.key_length")?;
        let kv_lora = u("attention.kv_lora_rank")?;
        let rope_dims = u("rope.dimension_count")?;
        anyhow::ensure!(
            head_k_cache == kv_lora + rope_dims,
            "the MLA cache key is not kv_lora + rope"
        );
        let ssm_state = u("ssm.state_size")?;
        let ssm_v_heads = u("ssm.time_step_rank")?;
        anyhow::ensure!(
            u("ssm.inner_size")? == ssm_state * ssm_v_heads,
            "SSM inner size"
        );
        let c = Self {
            vocab: u("vocab_size")?,
            embd: u("embedding_length")?,
            layers,
            nextn,
            dense_lead: u("leading_dense_block_count")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            norm_gate_rank: u("norm_gate_rank")?,
            softcap: f("final_logit_softcapping")?,
            ff: u("feed_forward_length")?,
            ff_exp: u("expert_feed_forward_length")?,
            ff_shexp: u("expert_shared_feed_forward_length")?,
            experts: u("expert_count")?,
            experts_used: u("expert_used_count")?,
            expert_scale: f("expert_weights_scale")?,
            expert_norm: matches!(
                g.get(&k("expert_weights_norm"))?,
                super::gguf::Value::Bool(true)
            ),
            clamp_exp: floats("swiglu_clamp_exp")?,
            clamp_shexp: floats("swiglu_clamp_shexp")?,
            heads: u("attention.head_count")?,
            q_lora: u("attention.q_lora_rank")?,
            kv_lora,
            head_k: u("attention.key_length_mla")?,
            head_v: u("attention.value_length_mla")?,
            rope_dims,
            rope_base: f("rope.freq_base")?,
            rope_scale: 1.0 / f("rope.scaling.factor")?,
            rope_orig_ctx: u("rope.scaling.original_context_length")?,
            yarn_beta_fast: f("rope.scaling.yarn_beta_fast")?,
            yarn_beta_slow: f("rope.scaling.yarn_beta_slow")?,
            // The converter multiplies by 0.1 (llama.cpp's TAG_DEEPSEEK2_YARN_LOG_MUL_FIX).
            yarn_log_mul: f("rope.scaling.yarn_log_multiplier")? / 0.1,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_top_k: u("attention.indexer.top_k")?,
            conv_kernel: u("ssm.conv_kernel")?,
            ssm_state,
            ssm_k_heads: u("ssm.group_count")?,
            ssm_v_heads,
            recurrent: g.bools(&k("attention.recurrent_layers"))?,
        };
        anyhow::ensure!(
            c.ssm_v_heads.is_multiple_of(c.ssm_k_heads),
            "SSM value heads not a multiple of key heads"
        );
        anyhow::ensure!(
            c.recurrent.len() >= c.layers,
            "recurrent_layers is too short"
        );
        Ok(c)
    }

    pub fn is_recurrent(&self, layer: usize) -> bool {
        layer < self.layers && self.recurrent[layer]
    }

    /// The YaRN magnitude correction, `1 + 0.1 ln(factor)`.
    fn yarn_mscale(&self, mul: f32) -> f32 {
        1.0 + 0.1 * mul * (1.0 / self.rope_scale).ln()
    }

    /// The attention logits' scale. llama.cpp folds YaRN's magnitude into it rather
    /// than into the rotated keys and queries (`yarn_kq_scale`): the rotation keeps
    /// unit magnitude and the score is scaled by `mscale^2 / sqrt(head_k)`.
    pub fn kq_scale(&self) -> f32 {
        let m = self.yarn_mscale(self.yarn_log_mul);
        m * m / (self.head_k as f32).sqrt()
    }

    /// YaRN's correction range `[low, high]` over the rotated pair index.
    pub fn yarn_corr_dims(&self) -> [f32; 2] {
        let n = self.rope_dims as f32;
        let dim = |beta: f32| {
            n * (self.rope_orig_ctx as f32 / (beta * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * self.rope_base.ln())
        };
        [
            dim(self.yarn_beta_fast).floor().max(0.0),
            dim(self.yarn_beta_slow).ceil().min(n - 1.0),
        ]
    }

    /// The rotation angle of pair `i` (of `rope_dims / 2`) at `pos`, as ggml's
    /// `rope_yarn` computes it with `ext_factor = 1`.
    pub fn rope_theta(&self, pos: usize, i: usize, corr: [f32; 2]) -> f32 {
        let extrap = pos as f32 * self.rope_base.powf(-2.0 * i as f32 / self.rope_dims as f32);
        let interp = self.rope_scale * extrap;
        let y = (i as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        interp * (1.0 - ramp) + extrap * ramp
    }
}
