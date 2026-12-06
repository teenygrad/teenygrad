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

//! Qwen4's hyperparameters, from llama.cpp's `qwen4exp` GGUF metadata (SPEC.md section 1).

use crate::models::gigachat4::gguf::{Gguf, Value};

#[derive(Debug, Clone)]
pub struct Config {
    /// Trunk layers, without the MTP block.
    pub layers: usize,
    /// The MTP blocks after the trunk.
    pub nextn: usize,
    pub embd: usize,
    pub vocab: usize,
    pub eps: f32,

    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,

    pub experts: usize,
    pub experts_used: usize,

    pub conv_kernel: usize,
    pub ssm_state: usize,
    pub ssm_v_heads: usize,
    pub ssm_k_heads: usize,

    /// Hyper-connection streams and the rank of their gates.
    pub hc: usize,
    pub hc_rank: usize,

    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    /// Tokens per indexer block on the sparse-attention layers (0: dense).
    pub compress: Vec<usize>,
    recurrent: Vec<bool>,

    /// The layer the n-gram embedding is added at.
    pub ple_layer: usize,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_head_dim: usize,
    pub ple_eos: u32,
    /// The token an image's rows stand for in the n-gram hashes (llama.cpp's
    /// ple_image_token_id, else the end of text).
    pub ple_image: u32,
    pub ple_mult: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

fn u64s(g: &Gguf, key: &str) -> anyhow::Result<Vec<u64>> {
    g.array(key)?
        .iter()
        .map(|v| match v {
            Value::Int(i) => Ok(u64::try_from(*i)?),
            other => anyhow::bail!("{key} holds {other:?}, not an integer"),
        })
        .collect()
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        let arch = g.str("general.architecture")?;
        anyhow::ensure!(arch == "qwen4exp", "architecture `{arch}` is not qwen4exp");
        let k = |name: &str| format!("qwen4exp.{name}");
        let all = g.usize(&k("block_count"))?;
        let nextn = g.usize(&k("nextn_predict_layers")).unwrap_or(0);
        let layers = all - nextn;
        let interval = g.usize(&k("full_attention_interval")).unwrap_or(4);
        let recurrent = match g.bools(&k("attention.recurrent_layers")) {
            Ok(v) => v,
            Err(_) => (0..all)
                .map(|i| i < layers && (i + 1) % interval != 0)
                .collect(),
        };
        let compress = u64s(g, &k("attention.compress_ratios"))?
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let ple_layers = u64s(g, &k("ple.layers"))?;
        anyhow::ensure!(ple_layers.len() == 1, "expected one n-gram embedding layer");
        let ple_layer = usize::try_from(ple_layers[0])?;
        anyhow::ensure!(recurrent[ple_layer], "the n-gram layer must be recurrent");
        let vocab = g.info("token_embd.weight")?.ne[1];
        let cfg = Self {
            layers,
            nextn,
            embd: g.usize(&k("embedding_length"))?,
            vocab,
            eps: g.float(&k("attention.layer_norm_rms_epsilon"))? as f32,
            heads: g.usize(&k("attention.head_count"))?,
            kv_heads: g.usize(&k("attention.head_count_kv"))?,
            head_dim: g.usize(&k("attention.key_length"))?,
            rope_dims: g.usize(&k("rope.dimension_count"))?,
            rope_base: g.float(&k("rope.freq_base"))? as f32,
            experts: g.usize(&k("expert_count"))?,
            experts_used: g.usize(&k("expert_used_count"))?,
            conv_kernel: g.usize(&k("ssm.conv_kernel"))?,
            ssm_state: g.usize(&k("ssm.state_size"))?,
            ssm_v_heads: g.usize(&k("ssm.time_step_rank"))?,
            ssm_k_heads: g.usize(&k("ssm.group_count"))?,
            hc: g.usize(&k("hyper_connection.count"))?,
            hc_rank: g.usize(&k("hyper_connection.low_rank"))?,
            idx_heads: g.usize(&k("attention.indexer.head_count"))?,
            idx_dim: g.usize(&k("attention.indexer.key_length"))?,
            idx_top_k: g.usize(&k("attention.indexer.top_k"))?,
            compress,
            recurrent,
            ple_layer,
            ple_ngram: g.usize(&k("ple.ngram_size"))?,
            ple_heads_per_ngram: g.usize(&k("ple.heads_per_ngram"))?,
            ple_conv: g.usize(&k("ple.conv_kernel"))?,
            ple_head_dim: g.usize(&k("embedding_length_per_layer_input"))?,
            ple_eos: u32::try_from(g.int(&k("ple.eos_token_id"))?)?,
            ple_image: match g.int(&k("ple.image_token_id")) {
                Ok(id) if id != 0 => u32::try_from(id)?,
                _ => u32::try_from(g.int(&k("ple.eos_token_id"))?)?,
            },
            ple_mult: u64s(g, &k("ple.layer_multipliers"))?,
            ple_offsets: u64s(g, &k("ple.head_offsets"))?,
            ple_vocab: u64s(g, &k("ple.head_vocab_sizes"))?,
        };
        anyhow::ensure!(
            cfg.ple_heads() * cfg.ple_head_dim == cfg.embd,
            "the n-gram embedding must be as wide as the model"
        );
        anyhow::ensure!(
            cfg.ple_mult.len() >= cfg.ple_ngram && cfg.ple_vocab.len() >= cfg.ple_heads(),
            "too few n-gram multipliers or tables"
        );
        Ok(cfg)
    }

    pub fn is_recurrent(&self, layer: usize) -> bool {
        self.recurrent[layer]
    }

    /// n-gram table heads: `heads_per_ngram` for each n-gram length from 2 up.
    pub fn ple_heads(&self) -> usize {
        (self.ple_ngram - 1) * self.ple_heads_per_ngram
    }

    /// The hyper-connection residual's width: `hc` streams of `embd`.
    pub fn hc_dim(&self) -> usize {
        self.hc * self.embd
    }

    /// The Gated DeltaNet channels that go through the convolution: q, k and v.
    pub fn conv_dim(&self) -> usize {
        2 * self.ssm_k_heads * self.ssm_state + self.ssm_v_heads * self.ssm_state
    }
}
