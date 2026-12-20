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

//! Gated DeltaNet (`decoder::blocks::GatedDeltaNet`) and its kernels, compiled through
//! teenyc and run on the device, against a host reference of Qwen4's SPEC.md 4.1: the
//! convolution, the scan, and a whole layer run as a prompt then a decode step, as one
//! prompt, and rolled back. Needs no model.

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
use teeny_llm::gguf::quants::{Kind, decode};
use teeny_llm::kernels::gated_delta::{GdnConvOp, GdnDims, GdnScanOp, next_history, state_after};
use teeny_llm::kernels::ggml::{ggml_rows, row_bytes};
use teeny_llm::models::decoder::blocks::{GatedDeltaNet, GdnKinds};
use teeny_llm::models::naming::{RecordNamed, name_scope};
use teeny_runtime as runtime;
use teeny_runtime::model::RuntimeModel;

const EPS: f32 = 1e-6;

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

    /// Random Q8_0 blocks for `rows` rows of `k`, with real f16 scales.
    fn q8_0(&mut self, rows: usize, k: usize) -> Vec<u8> {
        let mut raw: Vec<u8> = (0..rows * row_bytes(Kind::Q8_0, k))
            .map(|_| (self.next() >> 56) as u8)
            .collect();
        for b in raw.as_chunks_mut::<34>().0 {
            let v = f16::from_f32(self.unit().abs() * 0.002 + 0.0005).to_le_bytes();
            b[..2].copy_from_slice(&v);
        }
        raw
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
        let _scope = name_scope("layer");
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

/// `silu(sum(k) w[c, k] * [hist; x][t + k, c])`.
fn conv_reference(x: &[f32], hist: &[f32], w: &[f32], c: usize, width: usize) -> Vec<f32> {
    let stacked: Vec<f32> = hist.iter().chain(x).copied().collect();
    let t = x.len() / c;
    let mut out = vec![0f32; t * c];
    for row in 0..t {
        for ch in 0..c {
            let s: f32 = (0..width)
                .map(|k| w[ch * width + k] * stacked[(row + k) * c + ch])
                .sum();
            out[row * c + ch] = s * sigmoid(s);
        }
    }
    out
}

fn l2norm(x: &[f32]) -> Vec<f32> {
    let n = (x.iter().map(|v| v * v).sum::<f32>() + EPS).sqrt();
    x.iter().map(|v| v / n).collect()
}

/// SPEC.md 4.1's scan: the outputs `[T, value_dim]`, and the state after each token.
fn scan_reference(
    d: GdnDims,
    xc: &[f32],
    b: &[f32],
    a: &[f32],
    state: &[f32],
    dt: &[f32],
    decay: &[f32],
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let (dk, vd, kd, cd) = (d.head_dim, d.value_dim(), d.key_dim(), d.conv_dim());
    let t = xc.len() / cd;
    let mut s = state.to_vec();
    let mut out = vec![0f32; t * vd];
    let mut states = Vec::new();
    for tok in 0..t {
        let row = &xc[tok * cd..][..cd];
        for hv in 0..d.value_heads {
            let kh = hv % d.key_heads;
            let q = l2norm(&row[kh * dk..][..dk]);
            let k = l2norm(&row[kd + kh * dk..][..dk]);
            let v = &row[2 * kd + hv * dk..][..dk];
            let beta = sigmoid(b[tok * d.value_heads + hv]);
            let x = a[tok * d.value_heads + hv] + dt[hv];
            let g = if x > 20.0 { x } else { x.exp().ln_1p() } * decay[hv];
            for (j, &vj) in v.iter().enumerate() {
                let col = hv * dk + j;
                let at = |i: usize| i * vd + col;
                for i in 0..dk {
                    s[at(i)] *= g.exp();
                }
                let sk: f32 = (0..dk).map(|i| s[at(i)] * k[i]).sum();
                let delta = beta * (vj - sk);
                for i in 0..dk {
                    s[at(i)] += k[i] * delta;
                }
                out[tok * vd + col] =
                    (0..dk).map(|i| s[at(i)] * q[i]).sum::<f32>() / (dk as f32).sqrt();
            }
        }
        states.push(s.clone());
    }
    (out, states)
}

fn dims() -> GdnDims {
    GdnDims {
        key_heads: 2,
        value_heads: 4,
        head_dim: 32,
        eps: EPS,
    }
}

#[test]
fn test_gdn_conv_reads_its_history_before_the_step() {
    let (t, c, width) = (5, 300, 4);
    let mut rng = Rng(1);
    let x = rng.values(t * c, 1.0);
    let hist = rng.values((width - 1) * c, 1.0);
    let w = rng.values(c * width, 0.5);
    let got = run(
        &[(&[t, c], &x), (&[width - 1, c], &hist)],
        |i| {
            vec![i[0].record_named(
                CustomData::new(GdnConvOp {
                    channels: c,
                    width,
                    dilation: 1,
                }),
                &[&i[1]],
                None,
            )]
        },
        &HashMap::from([(".weight".to_string(), w.clone())]),
    );
    assert_close(
        "GDN conv",
        &got[0],
        &conv_reference(&x, &hist, &w, c, width),
        1e-6,
    );
}

#[test]
fn test_gdn_scan_matches_the_delta_rule_and_keeps_the_last_states() {
    let d = dims();
    let (t, keep, hv) = (5, 3, d.value_heads);
    let mut rng = Rng(2);
    let xc = rng.values(t * d.conv_dim(), 1.0);
    let b = rng.values(t * hv, 2.0);
    let a = rng.values(t * hv, 2.0);
    let state = rng.values(d.head_dim * d.value_dim(), 0.5);
    let dt = rng.values(hv, 1.0);
    let decay: Vec<f32> = rng.values(hv, 1.0).iter().map(|v| -v.exp()).collect();
    let got = run(
        &[
            (&[t, d.conv_dim()], &xc),
            (&[t, hv], &b),
            (&[t, hv], &a),
            (&[d.head_dim, d.value_dim()], &state),
        ],
        |i| {
            vec![i[0].record_named(
                CustomData::new(GdnScanOp::new(d, keep)),
                &[&i[1], &i[2], &i[3]],
                None,
            )]
        },
        &HashMap::from([
            (".dt_bias".to_string(), dt.clone()),
            (".a".to_string(), decay.clone()),
        ]),
    );
    let (want, states) = scan_reference(d, &xc, &b, &a, &state, &dt, &decay);
    assert_close(
        "GDN scan outputs",
        &got[0][..t * d.value_dim()],
        &want,
        1e-5,
    );
    for (token, want) in states.iter().enumerate().skip(t - keep) {
        let kept = state_after(&got[0], d, t, keep, token).expect("a kept state");
        assert_close(&format!("GDN state after token {token}"), kept, want, 1e-5);
    }
    assert!(state_after(&got[0], d, t, keep, t - keep - 1).is_err());
}

/// A layer's weights, and a host reference of it.
struct Layer {
    hidden: usize,
    width: usize,
    params: HashMap<String, Vec<f32>>,
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    conv: Vec<f32>,
    dt: Vec<f32>,
    decay: Vec<f32>,
    norm: Vec<f32>,
    out: Vec<f32>,
}

impl Layer {
    fn new(rng: &mut Rng, hidden: usize, width: usize) -> Self {
        let d = dims();
        let (cd, vd, hv) = (d.conv_dim(), d.value_dim(), d.value_heads);
        // `qkv_proj` in Q8_0, the rest in f32.
        let qkv_raw = rng.q8_0(cd, hidden);
        let mut qkv = Vec::new();
        decode(Kind::Q8_0, &qkv_raw, &mut qkv);
        let layer = Self {
            hidden,
            width,
            params: HashMap::new(),
            qkv,
            z: rng.values(vd * hidden, 0.05),
            beta: rng.values(hv * hidden, 0.05),
            alpha: rng.values(hv * hidden, 0.05),
            conv: rng.values(cd * width, 0.5),
            dt: rng.values(hv, 1.0),
            decay: rng.values(hv, 1.0).iter().map(|v| -v.exp()).collect(),
            norm: rng.values(d.head_dim, 1.0),
            out: rng.values(hidden * vd, 0.05),
        };
        let params = HashMap::from([
            (
                "qkv_proj.weight".to_string(),
                ggml_rows(Kind::Q8_0, &qkv_raw, 1, cd, hidden).expect("regrouping the rows"),
            ),
            ("gate_proj.weight".to_string(), layer.z.clone()),
            ("beta_proj.weight".to_string(), layer.beta.clone()),
            ("alpha_proj.weight".to_string(), layer.alpha.clone()),
            ("conv.weight".to_string(), layer.conv.clone()),
            ("scan.dt_bias".to_string(), layer.dt.clone()),
            ("scan.a".to_string(), layer.decay.clone()),
            ("norm.weight".to_string(), layer.norm.clone()),
            ("out_proj.weight".to_string(), layer.out.clone()),
        ]);
        Self { params, ..layer }
    }

    fn block(&self, keep: usize) -> GatedDeltaNet {
        GatedDeltaNet {
            hidden: self.hidden,
            dims: dims(),
            conv_width: self.width,
            kinds: GdnKinds {
                qkv: Kind::Q8_0,
                gate: Kind::F32,
                beta_alpha: Kind::F32,
                out: Kind::F32,
            },
            keep,
        }
    }

    /// Runs the layer on the device: its output, `qkv`, and the scan's output.
    fn run(&self, h: &[f32], hist: &[f32], state: &[f32], keep: usize) -> Vec<Vec<f32>> {
        let d = dims();
        let t = h.len() / self.hidden;
        run(
            &[
                (&[t, self.hidden], h),
                (&[self.width - 1, d.conv_dim()], hist),
                (&[d.head_dim, d.value_dim()], state),
            ],
            |i| {
                let o = self.block(keep).build(&i[0], &i[1], &i[2]);
                vec![o.out, o.qkv, o.scan]
            },
            &self.params,
        )
    }

    /// The layer on the host: its output and the state after each token.
    fn reference(&self, h: &[f32], hist: &[f32], state: &[f32]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let d = dims();
        let mm = |w: &[f32], x: &[f32], k: usize| -> Vec<f32> {
            x.chunks_exact(k)
                .flat_map(|row| {
                    w.chunks_exact(k)
                        .map(|wr| wr.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let qkv = mm(&self.qkv, h, self.hidden);
        let z = mm(&self.z, h, self.hidden);
        let b = mm(&self.beta, h, self.hidden);
        let a = mm(&self.alpha, h, self.hidden);
        let xc = conv_reference(&qkv, hist, &self.conv, d.conv_dim(), self.width);
        let (o, states) = scan_reference(d, &xc, &b, &a, state, &self.dt, &self.decay);
        let dk = d.head_dim;
        let normed: Vec<f32> = o
            .chunks_exact(dk)
            .zip(z.chunks_exact(dk))
            .flat_map(|(o, z)| {
                let ms = o.iter().map(|v| v * v).sum::<f32>() / dk as f32;
                let r = (ms + EPS).sqrt();
                o.iter()
                    .zip(z)
                    .zip(&self.norm)
                    .map(move |((o, z), w)| o / r * w * sigmoid(*z))
                    .collect::<Vec<_>>()
            })
            .collect();
        (mm(&self.out, &normed, d.value_dim()), states)
    }
}

#[test]
fn test_gdn_layer_prompt_then_decode_matches_one_pass_and_the_reference() {
    let d = dims();
    let (hidden, width, t) = (128, 4, 6);
    let mut rng = Rng(3);
    let layer = Layer::new(&mut rng, hidden, width);
    let h = rng.values(t * hidden, 1.0);
    let hist0 = vec![0f32; (width - 1) * d.conv_dim()];
    let state0 = vec![0f32; d.head_dim * d.value_dim()];

    // The whole sequence as one prompt.
    let (want, states) = layer.reference(&h, &hist0, &state0);
    let whole = layer.run(&h, &hist0, &state0, 1);
    assert_close("GDN layer, one prompt", &whole[0], &want, 1e-5);
    let last = state_after(&whole[2], d, t, 1, t - 1).expect("the last state");
    assert_close("GDN layer, its last state", last, &states[t - 1], 1e-5);

    // A prompt of all but the last token, then the last as a decode step from its
    // history and state.
    let split = (t - 1) * hidden;
    let prompt = layer.run(&h[..split], &hist0, &state0, 1);
    let hist = next_history(&hist0, &prompt[1], d.conv_dim(), width, t - 1);
    let state = state_after(&prompt[2], d, t - 1, 1, t - 2).expect("the prompt's state");
    let step = layer.run(&h[split..], &hist, state, 1);
    assert_close("GDN layer, the prompt", &prompt[0], &want[..split], 1e-5);
    assert_close("GDN layer, the decode step", &step[0], &want[split..], 1e-5);
}

#[test]
fn test_gdn_layer_rolls_back_to_a_kept_state() {
    let d = dims();
    let (hidden, width, t, keep) = (128, 4, 5, 4);
    let mut rng = Rng(4);
    let layer = Layer::new(&mut rng, hidden, width);
    let h = rng.values((t + 1) * hidden, 1.0);
    let hist0 = rng.values((width - 1) * d.conv_dim(), 0.5);
    let state0 = rng.values(d.head_dim * d.value_dim(), 0.2);
    let (want, _) = layer.reference(&h, &hist0, &state0);

    // Verify a draft of `t` tokens, keep the first two, and resume after them with a
    // token that differs from the third.
    let draft = layer.run(&h[..t * hidden], &hist0, &state0, keep);
    let accepted = 2;
    let hist = next_history(&hist0, &draft[1], d.conv_dim(), width, accepted);
    let state = state_after(&draft[2], d, t, keep, accepted - 1).expect("a kept state");
    let mut resumed_h = h[..accepted * hidden].to_vec();
    resumed_h.extend_from_slice(&h[t * hidden..]);
    let (resumed_want, _) = layer.reference(&resumed_h, &hist0, &state0);
    let resumed = layer.run(&h[t * hidden..], &hist, state, 1);
    assert_close("GDN layer, the draft", &draft[0], &want[..t * hidden], 1e-5);
    assert_close(
        "GDN layer, resumed after the rollback",
        &resumed[0],
        &resumed_want[accepted * hidden..],
        1e-5,
    );
}
