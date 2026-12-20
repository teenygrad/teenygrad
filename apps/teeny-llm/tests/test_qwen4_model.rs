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

//! The whole of Qwen4 on step graphs (`models::qwen4::Engine`) against Petr's CPU
//! reference (`models::qwen4::Reference`), on a small random model written as a GGUF:
//! three Gated DeltaNet layers (one with the n-gram embedding) and a gated attention
//! layer with an indexer, each with a mixture of experts, most matrices in Q8_0. A
//! prompt, then decode steps. Needs no model download.

#![cfg(all(
    feature = "qwen4",
    any(
        feature = "cuda",
        feature = "qemu",
        all(riscv_backend, target_arch = "riscv64"),
        all(x86_backend, target_arch = "x86_64")
    )
))]

use half::f16;
use teeny_llm::gguf::Gguf;
use teeny_llm::models::qwen4::{Engine, Reference};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// A metadata value of a GGUF.
enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
    U64s(Vec<u64>),
}

/// The bytes of a GGUF (version 3) holding `meta` and `tensors` (name, `ne`, GGML type,
/// bytes).
fn gguf(meta: &[(&str, Meta)], tensors: &[(String, Vec<usize>, u32, Vec<u8>)]) -> Vec<u8> {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        string(&mut out, key);
        match value {
            Meta::U32(v) => {
                out.extend(4u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Meta::F32(v) => {
                out.extend(6u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Meta::Str(v) => {
                out.extend(8u32.to_le_bytes());
                string(&mut out, v);
            }
            Meta::U64s(v) => {
                out.extend(9u32.to_le_bytes());
                out.extend(10u32.to_le_bytes());
                out.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|x| out.extend(x.to_le_bytes()));
            }
        }
    }
    let mut offset = 0usize;
    for (name, ne, kind, bytes) in tensors {
        string(&mut out, name);
        out.extend((ne.len() as u32).to_le_bytes());
        ne.iter()
            .for_each(|d| out.extend((*d as u64).to_le_bytes()));
        out.extend(kind.to_le_bytes());
        out.extend((offset as u64).to_le_bytes());
        offset += bytes.len().div_ceil(32) * 32;
    }
    out.resize(out.len().div_ceil(32) * 32, 0);
    for (_, _, _, bytes) in tensors {
        out.extend(bytes);
        out.resize(out.len().div_ceil(32) * 32, 0);
    }
    out
}

const F32: u32 = 0;
const Q8_0: u32 = 8;

// The model: small, but every dimension a kernel tiles is a multiple of 32.
const E: usize = 64;
const LAYERS: usize = 4;
const HC: usize = 4;
const LR: usize = 8;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HD: usize = 32;
const EXPERTS: usize = 4;
const FF: usize = 64;
const SFF: usize = 64;
const STATE: usize = 32;
const V_HEADS: usize = 4;
const K_HEADS: usize = 1;
const CONV: usize = 4;
const IDX_HEADS: usize = 2;
const IDX_DIM: usize = 32;
const PLE_LAYER: usize = 1;
const NGRAM: usize = 3;
const PLE_G: usize = 2;
const PLE_HD: usize = 16;
const PLE_CONV: usize = 3;
const EOS: u32 = 2;
const VOCAB: usize = 64;

struct Tensors {
    rng: Rng,
    all: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
}

impl Tensors {
    /// An f32 tensor of `ne`, around `centre` by up to `spread`.
    fn f32(&mut self, name: &str, ne: &[usize], centre: f32, spread: f32) {
        let n: usize = ne.iter().product();
        let bytes = (0..n)
            .flat_map(|_| (centre + self.rng.unit() * spread).to_le_bytes())
            .collect();
        self.all.push((name.to_string(), ne.to_vec(), F32, bytes));
    }

    /// A Q8_0 matrix of `ne` (`ne[0]` a multiple of 32), elements up to about `size`.
    fn q8_0(&mut self, name: &str, ne: &[usize], size: f32) {
        let n: usize = ne.iter().product();
        let mut bytes = Vec::with_capacity(n / 32 * 34);
        for _ in 0..n / 32 {
            let scale = size / 127.0 * (0.5 + 0.5 * self.rng.unit().abs());
            bytes.extend(f16::from_f32(scale).to_le_bytes());
            bytes.extend((0..32).map(|_| (self.rng.next() >> 56) as u8));
        }
        self.all.push((name.to_string(), ne.to_vec(), Q8_0, bytes));
    }
}

/// Writes the model to a file and returns its path.
fn write_model(seed: u64) -> std::path::PathBuf {
    let hcd = HC * E;
    let key_dim = K_HEADS * STATE;
    let value_dim = V_HEADS * STATE;
    let conv_dim = 2 * key_dim + value_dim;
    let ple_heads = (NGRAM - 1) * PLE_G;
    let vocab_sizes: Vec<u64> = vec![50, 60, 70, 80];
    let offsets: Vec<u64> = vocab_sizes
        .iter()
        .scan(0, |at, v| {
            let o = *at;
            *at += v;
            Some(o)
        })
        .collect();
    let rows: u64 = vocab_sizes.iter().sum();

    let mut t = Tensors {
        rng: Rng(seed),
        all: Vec::new(),
    };
    t.q8_0("token_embd.weight", &[E, VOCAB], 1.0);
    t.f32(
        "per_layer_token_embd.weight",
        &[PLE_HD, rows as usize],
        0.0,
        1.0,
    );
    for l in 0..LAYERS {
        let p = |n: &str| format!("blk.{l}.{n}");
        for part in ["attn", "ffn"] {
            t.f32(&p(&format!("hc_{part}_norm.weight")), &[E, HC], 1.0, 0.2);
            t.f32(
                &p(&format!("hc_{part}_down_inject.weight")),
                &[hcd, LR + HC],
                0.0,
                0.2,
            );
            t.f32(&p(&format!("hc_{part}_up.weight")), &[LR, hcd], 0.0, 0.5);
        }
        if l == PLE_LAYER {
            t.q8_0(&p("ple_key.weight"), &[E, hcd], 0.3);
            t.q8_0(&p("ple_value.weight"), &[E, E], 0.3);
            for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                t.f32(&p(&format!("{n}.weight")), &[E, HC], 1.0, 0.2);
            }
            t.f32(&p("ple_conv1d.weight"), &[PLE_CONV, 1, hcd], 0.0, 0.5);
        }
        if l < 3 {
            t.q8_0(&p("attn_qkv_gate.weight"), &[E, conv_dim + value_dim], 0.3);
            t.f32(&p("ssm_beta_alpha.weight"), &[E, 2 * V_HEADS], 0.0, 0.2);
            t.f32(&p("ssm_dt.bias"), &[V_HEADS], 0.0, 1.0);
            t.f32(&p("ssm_a"), &[V_HEADS], -1.0, 0.5);
            t.f32(&p("ssm_conv1d.weight"), &[CONV, conv_dim], 0.0, 0.5);
            t.f32(&p("ssm_norm.weight"), &[STATE], 1.0, 0.2);
            t.q8_0(&p("ssm_out.weight"), &[value_dim, E], 0.3);
        } else {
            t.q8_0(&p("attn_q.weight"), &[E, 2 * HEADS * HD], 0.3);
            t.q8_0(&p("attn_k.weight"), &[E, KV_HEADS * HD], 0.3);
            t.q8_0(&p("attn_v.weight"), &[E, KV_HEADS * HD], 0.3);
            t.f32(&p("attn_q_norm.weight"), &[HD], 1.0, 0.2);
            t.f32(&p("attn_k_norm.weight"), &[HD], 1.0, 0.2);
            t.q8_0(&p("attn_output.weight"), &[HEADS * HD, E], 0.3);
            t.f32(
                &p("indexer.q_proj.weight"),
                &[E, IDX_HEADS * IDX_DIM],
                0.0,
                0.2,
            );
            t.f32(&p("indexer.k_proj.weight"), &[E, IDX_DIM], 0.0, 0.2);
            t.f32(&p("indexer.q_norm.weight"), &[IDX_DIM], 1.0, 0.2);
            t.f32(&p("indexer.k_norm.weight"), &[IDX_DIM], 1.0, 0.2);
        }
        t.f32(&p("ffn_gate_inp.weight"), &[E, EXPERTS], 0.0, 0.5);
        t.q8_0(&p("ffn_gate_exps.weight"), &[E, FF, EXPERTS], 0.3);
        t.q8_0(&p("ffn_up_exps.weight"), &[E, FF, EXPERTS], 0.3);
        t.q8_0(&p("ffn_down_exps.weight"), &[FF, E, EXPERTS], 0.3);
        t.q8_0(&p("ffn_gate_shexp.weight"), &[E, SFF], 0.3);
        t.q8_0(&p("ffn_up_shexp.weight"), &[E, SFF], 0.3);
        t.q8_0(&p("ffn_down_shexp.weight"), &[SFF, E], 0.3);
        t.f32(&p("ffn_gate_inp_shexp.weight"), &[E], 0.0, 0.2);
    }
    t.f32("output_hc_norm.weight", &[E, HC], 1.0, 0.2);
    t.f32("output_hc_down.weight", &[hcd, LR], 0.0, 0.2);
    t.f32("output_hc_up.weight", &[LR, hcd], 0.0, 0.5);
    t.q8_0("output.weight", &[E, VOCAB], 0.3);

    let k = |n: &str| format!("qwen4exp.{n}");
    let keys: Vec<String> = [
        "block_count",
        "embedding_length",
        "attention.layer_norm_rms_epsilon",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "rope.dimension_count",
        "rope.freq_base",
        "expert_count",
        "expert_used_count",
        "ssm.conv_kernel",
        "ssm.state_size",
        "ssm.time_step_rank",
        "ssm.group_count",
        "hyper_connection.count",
        "hyper_connection.low_rank",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "attention.compress_ratios",
        "ple.layers",
        "ple.ngram_size",
        "ple.heads_per_ngram",
        "ple.conv_kernel",
        "embedding_length_per_layer_input",
        "ple.eos_token_id",
        "ple.layer_multipliers",
        "ple.head_offsets",
        "ple.head_vocab_sizes",
    ]
    .iter()
    .map(|n| k(n))
    .collect();
    let values = vec![
        Meta::U32(LAYERS as u32),
        Meta::U32(E as u32),
        Meta::F32(1e-6),
        Meta::U32(HEADS as u32),
        Meta::U32(KV_HEADS as u32),
        Meta::U32(HD as u32),
        Meta::U32(16),
        Meta::F32(10000.0),
        Meta::U32(EXPERTS as u32),
        Meta::U32(2),
        Meta::U32(CONV as u32),
        Meta::U32(STATE as u32),
        Meta::U32(V_HEADS as u32),
        Meta::U32(K_HEADS as u32),
        Meta::U32(HC as u32),
        Meta::U32(LR as u32),
        Meta::U32(IDX_HEADS as u32),
        Meta::U32(IDX_DIM as u32),
        // 16 blocks of 4: the tests stay below, where the selection is every block.
        Meta::U32(64),
        Meta::U64s(vec![0, 0, 0, 4]),
        Meta::U64s(vec![PLE_LAYER as u64]),
        Meta::U32(NGRAM as u32),
        Meta::U32(PLE_G as u32),
        Meta::U32(PLE_CONV as u32),
        Meta::U32(PLE_HD as u32),
        Meta::U32(EOS),
        // Large, so the products wrap, but under 2^63: the reader keeps integers as i64.
        Meta::U64s(vec![
            0x5E37_79B9_7F4A_7C15,
            0x42B2_AE3D_27D4_EB4F,
            0x1656_67B1_9E37_79F9,
        ]),
        Meta::U64s(offsets),
        Meta::U64s(vocab_sizes),
    ];
    assert_eq!(
        ple_heads * PLE_HD,
        E,
        "the n-gram embedding is as wide as the model"
    );
    let mut meta: Vec<(&str, Meta)> = vec![("general.architecture", Meta::Str("qwen4exp"))];
    meta.extend(keys.iter().map(String::as_str).zip(values));
    let bytes = gguf(&meta, &t.all);
    let path = std::env::temp_dir().join(format!("teeny-qwen4-{}-{seed}.gguf", std::process::id()));
    std::fs::write(&path, bytes).expect("writing the test model");
    path
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "logit count");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max)
}

#[test]
fn test_qwen4_logits_match_the_reference_over_a_prompt_and_decode_steps() {
    let path = write_model(7);
    let g = Gguf::open(&path).expect("reading the test model");
    let mut reference = Reference::new(&g).expect("the reference");
    let mut engine = Engine::new(&g, 32).expect("the engine");

    // An EOS mid-prompt exercises the n-gram hash's cut.
    let prompt = [5u32, 9, EOS, 17, 3];
    let mut want = Vec::new();
    for &tok in &prompt {
        want = reference.step(tok).expect("a reference step");
    }
    let got = engine.step(&prompt).expect("the prompt");
    let err = worst(&got, &want);
    println!("Qwen4 prompt: worst error {err:.2e} of the largest logit");
    assert!(err < 1e-4, "Qwen4 prompt: worst error {err:.2e}");

    for (i, tok) in [42u32, 7, 63].into_iter().enumerate() {
        let want = reference.step(tok).expect("a reference step");
        let got = engine.step(&[tok]).expect("a decode step");
        let err = worst(&got, &want);
        println!("Qwen4 decode step {i}: worst error {err:.2e} of the largest logit");
        assert!(err < 1e-4, "Qwen4 decode step {i}: worst error {err:.2e}");
    }
    std::fs::remove_file(&path).ok();
}
