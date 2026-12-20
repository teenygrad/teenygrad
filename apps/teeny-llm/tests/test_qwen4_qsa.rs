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

//! Qwen4's full attention with QSA sparse selection (`decoder::blocks::SparseAttention`)
//! and its kernels, compiled through teenyc and run on the device, against a host
//! reference of SPEC.md 4.2 and 4.3: exactly causal while a query sees no more than
//! `top_blocks` blocks, sparse past that, over a KV cache and within a prompt. Needs
//! no model.

#![cfg(all(
    feature = "qwen4",
    any(
        feature = "cuda",
        feature = "qemu",
        all(riscv_backend, target_arch = "riscv64"),
        all(x86_backend, target_arch = "x86_64")
    )
))]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use half::f16;
use teeny_core::graph::{CustomData, DtypeRepr, Graph, Op, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_kvcache::PastLen;
use teeny_llm::gguf::quants::{Kind, decode};
use teeny_llm::kernels::ggml::{ggml_rows, row_bytes};
use teeny_llm::kernels::sparse_attention::{HeadNormRopeOp, PartialRope, SparseAttentionSpec};
use teeny_llm::models::decoder::blocks::{
    Indexer, SparseAttention, SparseAttentionCaches, SparseAttentionKinds,
};
use teeny_llm::models::naming::{RecordNamed, name_scope};
use teeny_runtime as runtime;
use teeny_runtime::model::RuntimeModel;

const EPS: f32 = 1e-6;
const ROPE: PartialRope = PartialRope {
    rot: 16,
    theta: 10000.0,
};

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

    fn values(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

fn add_input(graph: &Rc<RefCell<Graph>>, shape: &[usize]) -> SymTensor {
    let shape: Vec<Option<usize>> = shape.iter().map(|&d| Some(d)).collect();
    let node_id = graph
        .borrow_mut()
        .add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    SymTensor {
        node_id,
        graph: graph.clone(),
        dtype: DtypeRepr::F32,
        shape,
    }
}

/// Compiles the graph `build` records on inputs of `inputs`' shapes (the first's
/// leading dimension being the step's tokens), loads `params` by the end of their slot
/// names, runs it on `inputs`' data and returns `build`'s outputs.
fn run(
    inputs: &[(&[usize], &[f32])],
    build: impl FnOnce(&[SymTensor]) -> Vec<SymTensor>,
    params: &HashMap<String, Vec<f32>>,
) -> Vec<Vec<f32>> {
    let (first, graph) = SymTensor::input(
        DtypeRepr::F32,
        inputs[0].0.iter().map(|&d| Some(d)).collect(),
    );
    let mut all = vec![first];
    all.extend(
        inputs[1..]
            .iter()
            .map(|(shape, _)| add_input(&graph, shape)),
    );
    let outs = {
        let _scope = name_scope("attn");
        build(&all)
    };
    let device = runtime::open().expect("opening the device");
    let graph_ref: &Graph = &graph.borrow();
    let lowering = TritonLowering::new();
    let (_, graph_to_dag) = lowering
        .lower_with_mapping(graph_ref, LoweringMode::Inference)
        .expect("lowering the graph");
    let target = runtime::default_target(&device).expect("the device's target");
    let mut model = RuntimeModel::compile(
        &device,
        graph_ref,
        &lowering,
        LoweringMode::Inference,
        &target,
        inputs[0].0[0],
        false,
    )
    .expect("compiling the graph through teenyc");
    let mut loaded = 0;
    for (name, node, idx) in model.param_info_named().collect::<Vec<_>>() {
        if name.ends_with(".inv_freq") {
            continue; // filled when the op loads
        }
        let (_, data) = params
            .iter()
            .find(|(end, _)| name.ends_with(end.as_str()))
            .unwrap_or_else(|| panic!("no data for parameter {name}"));
        model
            .load_param_f32(node, idx, data)
            .unwrap_or_else(|e| panic!("loading {name}: {e}"));
        loaded += 1;
    }
    assert_eq!(loaded, params.len(), "every parameter given is loaded");
    let feeds: Vec<&[f32]> = inputs.iter().map(|(_, d)| *d).collect();
    let nodes: Vec<_> = outs.iter().map(|o| graph_to_dag[o.node_id]).collect();
    model
        .run(&device, &feeds, &nodes)
        .expect("running the graph")
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "output length");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max)
}

fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    let err = worst(got, want);
    println!("{what}: worst error {err:.2e} of the largest value");
    assert!(err < tol, "{what}: worst error {err:.2e}, over {tol:.0e}");
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `rope(rmsnorm(x) * w, pos)`: partial NEOX, lane `i < rot / 2` paired with `i + rot / 2`.
fn norm_rope(x: &[f32], w: &[f32], pos: usize) -> Vec<f32> {
    let r = 1.0 / (dot(x, x) / x.len() as f32 + EPS).sqrt();
    let mut y: Vec<f32> = x.iter().zip(w).map(|(x, w)| x * r * w).collect();
    let half = ROPE.rot / 2;
    for (i, f) in ROPE.inv_freq().into_iter().enumerate() {
        let (s, c) = (f * pos as f32).sin_cos();
        let (a, b) = (y[i], y[i + half]);
        y[i] = a * c - b * s;
        y[i + half] = b * c + a * s;
    }
    y
}

fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|row| dot(row, x)).collect()
}

#[test]
fn test_head_norm_rope_reads_strided_heads_at_their_positions() {
    let (t, heads, hd, past) = (3, 2, 32, 7);
    let mut rng = Rng(1);
    // Rows of [q | gate] per head, as attn_q writes them.
    let x = rng.values(t * heads * 2 * hd, 1.0);
    let w = rng.values(hd, 1.0);
    let len = PastLen::default();
    len.set(past);
    let got = run(
        &[(&[t, heads * 2 * hd], &x)],
        |i| {
            vec![i[0].record_named(
                CustomData::new(HeadNormRopeOp {
                    heads,
                    head_dim: hd,
                    head_stride: 2 * hd,
                    rope: ROPE,
                    eps: EPS,
                    past: len.clone(),
                }),
                &[],
                None,
            )]
        },
        &HashMap::from([(".weight".to_string(), w.clone())]),
    );
    let want: Vec<f32> = (0..t)
        .flat_map(|r| {
            let (x, w) = (&x, &w);
            (0..heads)
                .flat_map(move |h| norm_rope(&x[(r * heads + h) * 2 * hd..][..hd], w, past + r))
        })
        .collect();
    assert_close("head norm rope", &got[0], &want, 1e-5);
}

const HIDDEN: usize = 128;
const CAPACITY: usize = 32;
const SPEC: SparseAttentionSpec = SparseAttentionSpec {
    heads: 4,
    kv_heads: 2,
    head_dim: 32,
    scale: 0.17677669,
};
const INDEXER: Indexer = Indexer {
    heads: 2,
    idx_dim: 32,
    kpool: 4,
    top_blocks: 2,
};

/// A layer's weights, and a host reference of it.
struct Layer {
    indexer: Option<Indexer>,
    params: HashMap<String, Vec<f32>>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    iq: Vec<f32>,
    ik: Vec<f32>,
    iq_norm: Vec<f32>,
    ik_norm: Vec<f32>,
}

/// What a sequence's tokens leave in the caches.
struct Cached {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    ik: Vec<Vec<f32>>,
}

impl Layer {
    fn new(rng: &mut Rng, indexer: Option<Indexer>) -> Self {
        let s = SPEC;
        let (hd, kv_row) = (s.head_dim, s.kv_heads * s.head_dim);
        // `k_proj` and `v_proj` in Q8_0, the rest in f32.
        let mut q8 = |rows: usize| {
            let mut raw: Vec<u8> = (0..rows * row_bytes(Kind::Q8_0, HIDDEN))
                .map(|_| (rng.next() >> 56) as u8)
                .collect();
            for b in raw.as_chunks_mut::<34>().0 {
                let v = f16::from_f32(rng.unit().abs() * 0.004 + 0.001).to_le_bytes();
                b[..2].copy_from_slice(&v);
            }
            let mut dec = Vec::new();
            decode(Kind::Q8_0, &raw, &mut dec);
            let rows = ggml_rows(Kind::Q8_0, &raw, 1, rows, HIDDEN).expect("regrouping the rows");
            (dec, rows)
        };
        let (k, k_rows) = q8(kv_row);
        let (v, v_rows) = q8(kv_row);
        let ix = INDEXER;
        let layer = Self {
            indexer,
            params: HashMap::new(),
            q: rng.values(2 * s.heads * hd * HIDDEN, 0.1),
            k,
            v,
            o: rng.values(HIDDEN * s.heads * hd, 0.1),
            q_norm: rng.values(hd, 1.0),
            k_norm: rng.values(hd, 1.0),
            iq: rng.values(ix.heads * ix.idx_dim * HIDDEN, 0.1),
            ik: rng.values(ix.idx_dim * HIDDEN, 0.1),
            iq_norm: rng.values(ix.idx_dim, 1.0),
            ik_norm: rng.values(ix.idx_dim, 1.0),
        };
        let mut params = HashMap::from([
            ("attn.q_proj.weight".to_string(), layer.q.clone()),
            ("attn.k_proj.weight".to_string(), k_rows),
            ("attn.v_proj.weight".to_string(), v_rows),
            ("attn.o_proj.weight".to_string(), layer.o.clone()),
            ("attn.q_norm.weight".to_string(), layer.q_norm.clone()),
            ("attn.k_norm.weight".to_string(), layer.k_norm.clone()),
        ]);
        if indexer.is_some() {
            params.extend([
                ("indexer.q_proj.weight".to_string(), layer.iq.clone()),
                ("indexer.k_proj.weight".to_string(), layer.ik.clone()),
                ("indexer.q_norm.weight".to_string(), layer.iq_norm.clone()),
                ("indexer.k_norm.weight".to_string(), layer.ik_norm.clone()),
            ]);
        }
        Self { params, ..layer }
    }

    /// The cache rows of tokens `h` at positions `0..`.
    fn cache(&self, h: &[f32]) -> Cached {
        let s = SPEC;
        let hd = s.head_dim;
        let mut c = Cached {
            k: Vec::new(),
            v: Vec::new(),
            ik: Vec::new(),
        };
        for (pos, x) in h.as_chunks::<HIDDEN>().0.iter().enumerate() {
            let k = matvec(&self.k, x);
            c.k.push(
                k.chunks_exact(hd)
                    .flat_map(|head| norm_rope(head, &self.k_norm, pos))
                    .collect(),
            );
            c.v.push(matvec(&self.v, x));
            c.ik.push(matvec(&self.ik, x));
        }
        c
    }

    /// The blocks and tail query `pos` attends to: every key up to it without an
    /// indexer, else its top blocks by the indexer's score (ties lowest first) and its
    /// unfinished block's keys.
    fn keys_seen(&self, c: &Cached, x: &[f32], pos: usize) -> Vec<usize> {
        let Some(ix) = self.indexer else {
            return (0..=pos).collect();
        };
        let seen = (pos + 1) / ix.kpool;
        let iq = matvec(&self.iq, x);
        let iq: Vec<Vec<f32>> = iq
            .chunks_exact(ix.idx_dim)
            .map(|head| norm_rope(head, &self.iq_norm, pos))
            .collect();
        let mut scored: Vec<(usize, f32)> = (0..seen)
            .map(|b| {
                let members = &c.ik[b * ix.kpool..][..ix.kpool];
                let mean: Vec<f32> = (0..ix.idx_dim)
                    .map(|d| members.iter().map(|m| m[d]).sum::<f32>() / ix.kpool as f32)
                    .collect();
                let key = norm_rope(&mean, &self.ik_norm, b * ix.kpool);
                let score: f32 = iq.iter().map(|q| dot(q, &key).max(0.0)).sum();
                (b, score / (ix.idx_dim as f32).sqrt())
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut keys: Vec<usize> = scored
            .iter()
            .take(ix.top_blocks)
            .flat_map(|&(b, _)| b * ix.kpool..(b + 1) * ix.kpool)
            .collect();
        keys.extend(seen * ix.kpool..=pos);
        keys
    }

    /// The layer on the host, for tokens `h` after `past` cached ones.
    fn reference(&self, all: &[f32], past: usize) -> Vec<f32> {
        let s = SPEC;
        let hd = s.head_dim;
        let c = self.cache(all);
        all.as_chunks::<HIDDEN>()
            .0
            .iter()
            .enumerate()
            .skip(past)
            .flat_map(|(pos, x)| {
                let qg = matvec(&self.q, x);
                let keys = self.keys_seen(&c, x, pos);
                let mut o = Vec::new();
                for h in 0..s.heads {
                    let head = &qg[h * 2 * hd..][..2 * hd];
                    let q = norm_rope(&head[..hd], &self.q_norm, pos);
                    let kvh = h / (s.heads / s.kv_heads);
                    let logits: Vec<f32> = keys
                        .iter()
                        .map(|&j| dot(&q, &c.k[j][kvh * hd..][..hd]) * s.scale)
                        .collect();
                    let top = logits.iter().cloned().fold(f32::MIN, f32::max);
                    let e: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
                    let sum: f32 = e.iter().sum();
                    for d in 0..hd {
                        let v: f32 = keys
                            .iter()
                            .zip(&e)
                            .map(|(&j, p)| p * c.v[j][kvh * hd + d])
                            .sum();
                        o.push(v / sum * sigmoid(head[hd + d]));
                    }
                }
                matvec(&self.o, &o)
            })
            .collect()
    }

    /// The layer on the device: the last `all.len() / HIDDEN - past` tokens, after
    /// `past` cached ones.
    fn run(&self, all: &[f32], past: usize) -> Vec<f32> {
        let s = SPEC;
        let kv_row = s.kv_heads * s.head_dim;
        let c = self.cache(&all[..past * HIDDEN]);
        let pad = |rows: &[Vec<f32>], width: usize| {
            let mut out: Vec<f32> = rows.concat();
            out.resize(CAPACITY * width, 0.0);
            out
        };
        let (kc, vc, ic) = (
            pad(&c.k, kv_row),
            pad(&c.v, kv_row),
            pad(&c.ik, INDEXER.idx_dim),
        );
        let h = &all[past * HIDDEN..];
        let t = h.len() / HIDDEN;
        let len = PastLen::default();
        len.set(past);
        let block = SparseAttention {
            hidden: HIDDEN,
            spec: s,
            rope: ROPE,
            eps: EPS,
            indexer: self.indexer,
            kinds: SparseAttentionKinds {
                q: Kind::F32,
                kv: Kind::Q8_0,
                o: Kind::F32,
                indexer: Kind::F32,
            },
            past: len,
        };
        let (h_shape, kv_shape) = ([t, HIDDEN], [CAPACITY, kv_row]);
        let mut inputs: Vec<(&[usize], &[f32])> =
            vec![(&h_shape, h), (&kv_shape, &kc), (&kv_shape, &vc)];
        let index_shape = [CAPACITY, INDEXER.idx_dim];
        if self.indexer.is_some() {
            inputs.push((&index_shape, &ic));
        }
        let mut params = self.params.clone();
        // The block records under `attn`; the indexer's scope is nested in it.
        for name in ["q_proj", "k_proj", "q_norm", "k_norm"] {
            if let Some(w) = params.remove(&format!("indexer.{name}.weight")) {
                params.insert(format!("attn.indexer.{name}.weight"), w);
            }
        }
        let mut out = run(
            &inputs,
            |i| {
                let caches = SparseAttentionCaches {
                    k: &i[1],
                    v: &i[2],
                    index: i.get(3),
                };
                vec![block.build(&i[0], &caches).out]
            },
            &params,
        );
        out.remove(0)
    }
}

/// Whether the selection drops any key, so the sparse output must differ from dense.
#[derive(Clone, Copy, PartialEq)]
enum Expect {
    Dense,
    Sparse,
}

fn check(
    what: &str,
    indexer: Option<Indexer>,
    seed: u64,
    past: usize,
    tokens: usize,
    expect: Expect,
) {
    let mut rng = Rng(seed);
    let mut layer = Layer::new(&mut rng, indexer);
    let all = rng.values((past + tokens) * HIDDEN, 1.0);
    let got = layer.run(&all, past);
    let want = layer.reference(&all, past);
    assert_close(what, &got, &want, 2e-5);
    layer.indexer = None;
    let dense = layer.reference(&all, past);
    let apart = worst(&want, &dense);
    match expect {
        Expect::Dense => assert!(apart < 1e-6, "{what}: {apart:.2e} from dense attention"),
        Expect::Sparse => assert!(
            apart > 1e-3,
            "{what}: only {apart:.2e} from dense attention"
        ),
    }
}

#[test]
fn test_sparse_attention_is_causal_while_every_block_fits() {
    // Positions 5..8 see at most 2 finished blocks of 4: all of them.
    check("QSA, dense regime", Some(INDEXER), 2, 5, 3, Expect::Dense);
    // The same query with no indexer at all.
    check("dense attention", None, 2, 5, 3, Expect::Dense);
}

#[test]
fn test_sparse_attention_keeps_the_top_blocks_and_the_tail_over_a_cache() {
    // Positions 21..24 see 5 or 6 finished blocks and keep 2, and their tail.
    check(
        "QSA, decode over a cache",
        Some(INDEXER),
        3,
        21,
        3,
        Expect::Sparse,
    );
    check(
        "QSA, one decode step",
        Some(INDEXER),
        4,
        23,
        1,
        Expect::Sparse,
    );
}

#[test]
fn test_sparse_attention_selects_within_a_prompt() {
    // A 24-token prompt from an empty cache: its later tokens select among blocks
    // finished earlier in the same step.
    check("QSA, a prompt", Some(INDEXER), 5, 0, 24, Expect::Sparse);
}

#[test]
fn test_dense_attention_reads_every_cached_key() {
    check(
        "dense attention over a cache",
        None,
        6,
        21,
        3,
        Expect::Dense,
    );
}
