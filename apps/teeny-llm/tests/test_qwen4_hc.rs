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

//! Qwen4's hyper-connections and per-layer n-gram embedding
//! (`decoder::blocks::{HyperConnections, PleInjection}`) and their kernels, compiled
//! through teenyc and run on the device, against a host reference of SPEC.md 2.3 and 3
//! (as Petr's CPU reference computes them). Needs no model.

#![cfg(all(
    feature = "qwen4",
    any(
        feature = "cuda",
        feature = "qemu",
        all(riscv_backend, target_arch = "riscv64"),
        all(x86_backend, target_arch = "x86_64")
    )
))]
// The reference walks rows of the streams' constant shape; slices read more plainly.
#![allow(clippy::chunks_exact_to_as_chunks)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use teeny_core::graph::{DtypeRepr, Graph, Op, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_llm::gguf::quants::Kind;
use teeny_llm::kernels::gated_delta::last_rows;
use teeny_llm::kernels::hyper::Streams;
use teeny_llm::models::decoder::blocks::{HyperConnections, PleInjection, PleKinds};
use teeny_llm::models::naming::{name_scope, within};
use teeny_runtime as runtime;
use teeny_runtime::model::RuntimeModel;

const EPS: f32 = 1e-6;
const ST: Streams = Streams {
    width: 64,
    streams: 4,
};
const LR: usize = 8;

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
        let _scope = name_scope("blk");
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

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// Each `E`-wide stream RMS-normed, times its gamma.
fn group_norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    x.chunks_exact(ST.width)
        .zip(w.chunks_exact(ST.width))
        .flat_map(|(x, w)| {
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / ST.width as f32 + EPS).sqrt();
            x.iter()
                .zip(w)
                .map(move |(x, w)| x * r * w)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn hc() -> HyperConnections {
    HyperConnections {
        streams: ST,
        low_rank: LR,
        eps: EPS,
        kind: Kind::F32,
    }
}

/// A mix's weights.
struct Mix {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
}

impl Mix {
    fn new(rng: &mut Rng, inject: bool) -> Self {
        let n = if inject { LR + ST.streams } else { LR };
        Self {
            norm: rng.values(ST.dim(), 1.0),
            down: rng.values(n * ST.dim(), 0.2),
            up: rng.values(ST.dim() * LR, 0.5),
        }
    }

    fn params(&self, scope: &str, params: &mut HashMap<String, Vec<f32>>) {
        params.insert(format!("{scope}.norm.weight"), self.norm.clone());
        params.insert(format!("{scope}.down_proj.weight"), self.down.clone());
        params.insert(format!("{scope}.up_proj.weight"), self.up.clone());
    }

    /// Petr's `hc_mix`: the block's input and the stream weights (if any).
    fn reference(&self, r: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let hcf = ST.streams as f32;
        let xn = group_norm(r, &self.norm);
        let both = matvec(&self.down, &xn);
        let lo: Vec<f32> = both[..LR].iter().map(|v| silu(v / hcf)).collect();
        let inj: Vec<f32> = both[LR..].iter().map(|v| v / hcf).collect();
        let gate = matvec(&self.up, &lo);
        let mut h = vec![0f32; ST.width];
        for s in 0..ST.streams {
            for (e, h) in h.iter_mut().enumerate() {
                let i = s * ST.width + e;
                *h += xn[i] * sigmoid(gate[i]) / hcf;
            }
        }
        (h, inj)
    }
}

#[test]
fn test_hc_mix_and_combine_match_the_reference() {
    let t = 3;
    let mut rng = Rng(1);
    let mix = Mix::new(&mut rng, true);
    let r = rng.values(t * ST.dim(), 1.0);
    let y = rng.values(t * ST.width, 1.0);
    let mut params = HashMap::new();
    mix.params("mix", &mut params);
    let got = run(
        &[(&[t, ST.dim()], &r), (&[t, ST.width], &y)],
        |i| {
            let m = within("mix", || hc().mix(&i[0], true));
            let r2 = hc().combine(&i[0], &i[1], &m);
            vec![m.h, r2]
        },
        &params,
    );
    let (mut h_want, mut r_want) = (Vec::new(), Vec::new());
    for (r, y) in r.chunks_exact(ST.dim()).zip(y.chunks_exact(ST.width)) {
        let (h, inj) = mix.reference(r);
        h_want.extend(h);
        for (stream, w) in r.chunks_exact(ST.width).zip(&inj) {
            let w = 2.0 * sigmoid(*w);
            r_want.extend(stream.iter().zip(y).map(|(r, y)| r + w * y));
        }
    }
    assert_close("hc mix", &got[0], &h_want, 1e-5);
    assert_close("hc combine", &got[1], &r_want, 1e-5);
}

#[test]
fn test_hc_head_mix_has_no_stream_weights() {
    let t = 2;
    let mut rng = Rng(2);
    let mix = Mix::new(&mut rng, false);
    let r = rng.values(t * ST.dim(), 1.0);
    let mut params = HashMap::new();
    mix.params("head", &mut params);
    let got = run(
        &[(&[t, ST.dim()], &r)],
        |i| vec![within("head", || hc().mix(&i[0], false)).h],
        &params,
    );
    let want: Vec<f32> = r
        .chunks_exact(ST.dim())
        .flat_map(|r| mix.reference(r).0)
        .collect();
    assert_close("hc head mix", &got[0], &want, 1e-5);
}

#[test]
fn test_hc_expand_copies_the_embedding_into_every_stream() {
    let t = 2;
    let mut rng = Rng(3);
    let x = rng.values(t * ST.width, 1.0);
    let got = run(
        &[(&[t, ST.width], &x)],
        |i| vec![hc().expand(&i[0])],
        &HashMap::new(),
    );
    let want: Vec<f32> = x
        .chunks_exact(ST.width)
        .flat_map(|x| x.repeat(ST.streams))
        .collect();
    assert_eq!(got[0], want, "hc expand: a copy is exact");
}

const NGRAM: usize = 3;
const KP: usize = 3;

/// An injection's weights, and Petr's `ple` over a sequence.
struct Ple {
    key: Vec<f32>,
    value: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

impl Ple {
    fn new(rng: &mut Rng) -> Self {
        let (e, hcd) = (ST.width, ST.dim());
        Self {
            key: rng.values(hcd * e, 0.2),
            value: rng.values(e * e, 0.2),
            norm_key: rng.values(hcd, 1.0),
            norm_query: rng.values(hcd, 1.0),
            norm_conv: rng.values(hcd, 1.0),
            conv: rng.values(hcd * KP, 0.5),
        }
    }

    fn params(&self) -> HashMap<String, Vec<f32>> {
        HashMap::from([
            ("ple.key_proj.weight".to_string(), self.key.clone()),
            ("ple.value_proj.weight".to_string(), self.value.clone()),
            ("ple.norm_key.weight".to_string(), self.norm_key.clone()),
            ("ple.norm_query.weight".to_string(), self.norm_query.clone()),
            ("ple.norm_conv.weight".to_string(), self.norm_conv.clone()),
            ("ple.conv.weight".to_string(), self.conv.clone()),
        ])
    }

    /// The residual after each token, from `hist` (oldest row first).
    fn reference(&self, r: &[f32], emb: &[f32], hist: &[f32]) -> Vec<f32> {
        let (e, hcd) = (ST.width, ST.dim());
        let mut past: Vec<Vec<f32>> = hist.chunks_exact(hcd).map(<[f32]>::to_vec).collect();
        let mut out = Vec::new();
        for (r, emb) in r.chunks_exact(hcd).zip(emb.chunks_exact(e)) {
            let key = group_norm(&matvec(&self.key, emb), &self.norm_key);
            let value = matvec(&self.value, emb);
            let query = group_norm(r, &self.norm_query);
            let mut gated = vec![0f32; hcd];
            for s in 0..ST.streams {
                let span = s * e..(s + 1) * e;
                let score: f32 = key[span.clone()]
                    .iter()
                    .zip(&query[span.clone()])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / (e as f32).sqrt();
                let signed = score.signum() * score.abs().max(1e-6).sqrt();
                let gate = sigmoid(if score == 0.0 { 0.0 } else { signed });
                for (o, v) in gated[span].iter_mut().zip(&value) {
                    *o = v * gate;
                }
            }
            let xn = group_norm(&gated, &self.norm_conv);
            let back = |steps: usize, ch: usize| {
                if steps == 0 {
                    xn[ch]
                } else {
                    past[past.len() - steps][ch]
                }
            };
            for ch in 0..hcd {
                let acc: f32 = (0..KP)
                    .map(|k| self.conv[ch * KP + k] * back((KP - 1 - k) * NGRAM, ch))
                    .sum();
                out.push(r[ch] + gated[ch] + silu(acc));
            }
            past.remove(0);
            past.push(xn);
        }
        out
    }

    fn run(&self, r: &[f32], emb: &[f32], hist: &[f32]) -> Vec<Vec<f32>> {
        let t = emb.len() / ST.width;
        let block = PleInjection {
            streams: ST,
            ngram: NGRAM,
            conv_width: KP,
            eps: EPS,
            kinds: PleKinds {
                key: Kind::F32,
                value: Kind::F32,
            },
        };
        run(
            &[
                (&[t, ST.dim()], r),
                (&[t, ST.width], emb),
                (&[(KP - 1) * NGRAM, ST.dim()], hist),
            ],
            |i| {
                let o = within("ple", || block.build(&i[0], &i[1], &i[2]));
                vec![o.r, o.xn]
            },
            &self.params(),
        )
    }
}

#[test]
fn test_ple_injection_matches_the_reference_across_steps() {
    let (t, hcd) = (8, ST.dim());
    let mut rng = Rng(4);
    let ple = Ple::new(&mut rng);
    let r = rng.values(t * hcd, 1.0);
    let emb = rng.values(t * ST.width, 1.0);
    let rows = (KP - 1) * NGRAM;
    let hist0 = rng.values(rows * hcd, 0.5);
    let want = ple.reference(&r, &emb, &hist0);

    let whole = ple.run(&r, &emb, &hist0);
    assert_close("PLE, one prompt", &whole[0], &want, 1e-5);

    // The first five tokens, then the other three from the history they leave.
    let split = 5;
    let first = ple.run(&r[..split * hcd], &emb[..split * ST.width], &hist0);
    let hist = last_rows(&hist0, &first[1], hcd, rows, split);
    let rest = ple.run(&r[split * hcd..], &emb[split * ST.width..], &hist);
    assert_close("PLE, a prompt", &first[0], &want[..split * hcd], 1e-5);
    assert_close("PLE, resumed", &rest[0], &want[split * hcd..], 1e-5);
}
