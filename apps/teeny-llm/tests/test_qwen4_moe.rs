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

//! The mixture-of-experts block (`decoder::blocks::MoeMlp`) and its kernels, compiled
//! through teenyc and run on the device, against a host reference of Qwen4's SPEC.md 4.4
//! over the same (decoded) weights. Needs no model.

#![cfg(all(
    feature = "qwen4",
    any(
        feature = "cuda",
        feature = "qemu",
        all(riscv_backend, target_arch = "riscv64"),
        all(x86_backend, target_arch = "x86_64")
    )
))]

use std::collections::HashMap;

use half::f16;
use teeny_core::graph::{CustomData, DtypeRepr, Graph, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_llm::gguf::quants::{Kind, decode};
use teeny_llm::kernels::ggml::{ggml_rows, row_bytes};
use teeny_llm::kernels::moe::{SharedExpertGateOp, SoftmaxRouterOp};
use teeny_llm::models::decoder::blocks::{Mlp, MoeKinds, MoeMlp};
use teeny_llm::models::naming::{RecordNamed, name_scope};
use teeny_runtime as runtime;
use teeny_runtime::model::RuntimeModel;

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

    /// Random `kind` blocks for `rows` rows of `k`, with real f16 scales.
    fn blocks(&mut self, kind: Kind, rows: usize, k: usize) -> Vec<u8> {
        let (_, block) = kind.block();
        let mut raw: Vec<u8> = (0..rows * row_bytes(kind, k))
            .map(|_| (self.next() >> 56) as u8)
            .collect();
        let scales: &[(usize, f32)] = match kind {
            Kind::Q8_0 => &[(0, 0.004)],
            Kind::Q4K => &[(0, 0.001), (2, 0.001)],
            other => panic!("no test blocks for {other:?}"),
        };
        for b in raw.chunks_exact_mut(block) {
            for &(at, size) in scales {
                let v = f16::from_f32(self.unit().abs() * size + size * 0.1).to_le_bytes();
                b[at..at + 2].copy_from_slice(&v);
            }
        }
        raw
    }
}

/// Compiles the graph recorded by `build` on an input of `shape`, loads `params` by the
/// end of their slot names, runs it on `feeds` (one per input, in the order they were
/// recorded) and returns the output.
fn run(
    shape: [usize; 2],
    build: impl FnOnce(&SymTensor) -> SymTensor,
    feeds: &[&[f32]],
    params: &HashMap<&str, Vec<f32>>,
) -> Vec<f32> {
    let (input, graph) = SymTensor::input(DtypeRepr::F32, shape.iter().map(|&d| Some(d)).collect());
    let out = {
        let _scope = name_scope("mlp");
        build(&input)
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
        shape[0],
        false,
    )
    .expect("compiling the graph through teenyc");
    let mut loaded = 0;
    for (name, node, idx) in model.param_info_named().collect::<Vec<_>>() {
        if let Some((_, data)) = params.iter().find(|(end, _)| name.ends_with(*end)) {
            model
                .load_param_f32(node, idx, data)
                .unwrap_or_else(|e| panic!("loading {name}: {e}"));
            loaded += 1;
        } else {
            assert!(name.ends_with(".grid"), "no data for parameter {name}");
        }
    }
    assert_eq!(loaded, params.len(), "every parameter given is loaded");
    let mut got = model
        .run(&device, feeds, &[graph_to_dag[out.node_id]])
        .expect("running the graph");
    got.remove(0)
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "output length");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max)
}

/// SPEC.md 4.4's router: softmax, the top `k` (lowest index first on a tie), renormalised.
fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let top = logits.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
    let sum: f32 = e.iter().sum();
    let p: Vec<f32> = e.iter().map(|v| v / sum).collect();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    let picked = &order[..k];
    let total: f32 = picked.iter().map(|&i| p[i]).sum();
    picked
        .iter()
        .map(|&i| (i, p[i] / total.max(2f32.powi(-14))))
        .collect()
}

fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn swiglu(gate: &[f32], up: &[f32], down: &[f32], x: &[f32]) -> Vec<f32> {
    let g = matvec(gate, x);
    let u = matvec(up, x);
    let act: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    matvec(down, &act)
}

#[test]
fn test_softmax_router_picks_and_renormalises_like_the_reference() {
    let (t, experts, top_k) = (3, 16, 4);
    let mut rng = Rng(1);
    let logits = rng.values(t * experts, 3.0);
    let got = run(
        [t, experts],
        |x| {
            x.record_named(
                CustomData::new(SoftmaxRouterOp::new(experts, top_k)),
                &[],
                None,
            )
        },
        &[&logits],
        &HashMap::new(),
    );
    for (row, (got, logits)) in got
        .chunks_exact(2 * top_k)
        .zip(logits.chunks_exact(experts))
        .enumerate()
    {
        let want = route(logits, top_k);
        for (slot, &(id, w)) in want.iter().enumerate() {
            assert_eq!(
                got[top_k + slot],
                id as f32,
                "row {row} slot {slot}: expert"
            );
            assert!(
                (got[slot] - w).abs() < 1e-6,
                "row {row} slot {slot}: weight {} vs {w}",
                got[slot]
            );
        }
        let total: f32 = got[..top_k].iter().sum();
        assert!(
            (total - 1.0).abs() < 1e-5,
            "row {row}: weights sum to {total}"
        );
    }
}

#[test]
fn test_shared_expert_gate_adds_the_gated_shared_output() {
    let (t, n) = (2, 300);
    let mut rng = Rng(2);
    let inputs = rng.values(3 * t * n, 1.0);
    let (moe, rest) = inputs.split_at(t * n);
    let (shared, h) = rest.split_at(t * n);
    let w = rng.values(n, 0.1);
    let got = run(
        [t, n],
        |moe_in| {
            // The other two inputs are recorded after the first, in feed order.
            let graph = moe_in.graph.clone();
            let add = |g: &std::rc::Rc<std::cell::RefCell<Graph>>| {
                let shape = vec![Some(t), Some(n)];
                let node_id = g.borrow_mut().add_node(
                    teeny_core::graph::Op::Input,
                    vec![],
                    DtypeRepr::F32,
                    shape.clone(),
                );
                SymTensor {
                    node_id,
                    graph: g.clone(),
                    dtype: DtypeRepr::F32,
                    shape,
                }
            };
            let (sh, hh) = (add(&graph), add(&graph));
            moe_in.record_named(CustomData::new(SharedExpertGateOp { n }), &[&sh, &hh], None)
        },
        &[moe, shared, h],
        &HashMap::from([(".weight", w.clone())]),
    );
    let want: Vec<f32> = (0..t)
        .flat_map(|r| {
            let row = |v: &[f32]| v[r * n..][..n].to_vec();
            let s: f32 = row(h).iter().zip(&w).map(|(a, b)| a * b).sum();
            let g = 1.0 / (1.0 + (-s).exp());
            row(moe)
                .into_iter()
                .zip(row(shared))
                .map(move |(m, sh)| m + sh * g)
        })
        .collect();
    let err = worst(&got, &want);
    assert!(err < 1e-6, "shared expert gate: worst error {err:.2e}");
}

#[test]
fn test_moe_block_matches_the_spec_s_reference() {
    let (t, hidden, experts, top_k, ff, shared_ff) = (3, 256, 4, 2, 256, 256);
    let kinds = MoeKinds {
        expert_gate_up: Kind::Q4K,
        expert_down: Kind::Q8_0,
        shared_gate_up: Kind::Q4K,
        shared_down: Kind::Q8_0,
    };
    let mut rng = Rng(3);
    let h = rng.values(t * hidden, 1.0);
    let router = rng.values(experts * hidden, 0.1);
    let shared_gate = rng.values(hidden, 0.05);
    let mut raw = HashMap::new();
    for (name, kind, rows, k) in [
        (
            "experts.gate_proj",
            kinds.expert_gate_up,
            experts * ff,
            hidden,
        ),
        (
            "experts.up_proj",
            kinds.expert_gate_up,
            experts * ff,
            hidden,
        ),
        ("experts.down_proj", kinds.expert_down, experts * hidden, ff),
        (
            "shared_expert.gate_proj",
            kinds.shared_gate_up,
            shared_ff,
            hidden,
        ),
        (
            "shared_expert.up_proj",
            kinds.shared_gate_up,
            shared_ff,
            hidden,
        ),
        (
            "shared_expert.down_proj",
            kinds.shared_down,
            hidden,
            shared_ff,
        ),
    ] {
        raw.insert(name, (kind, rows, k, rng.blocks(kind, rows, k)));
    }
    let decoded = |name: &str| {
        let (kind, _, _, bytes) = &raw[name];
        let mut out = Vec::new();
        decode(*kind, bytes, &mut out);
        out
    };

    let mut params: HashMap<String, Vec<f32>> = HashMap::new();
    for (name, (kind, rows, k, bytes)) in &raw {
        let expert_count = if name.starts_with("experts.") {
            experts
        } else {
            1
        };
        let words = ggml_rows(*kind, bytes, expert_count, rows / expert_count, *k)
            .expect("regrouping the rows");
        params.insert(format!("{name}.weight"), words);
    }
    params.insert("router.weight".into(), router.clone());
    params.insert("shared_expert_gate.weight".into(), shared_gate.clone());
    let params: HashMap<&str, Vec<f32>> = params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();

    let block = MoeMlp {
        hidden,
        experts,
        top_k,
        expert_ff: ff,
        shared_ff,
        kinds,
    };
    let got = run([t, hidden], |x| block.build(x), &[&h], &params);

    let (eg, eu, ed) = (
        decoded("experts.gate_proj"),
        decoded("experts.up_proj"),
        decoded("experts.down_proj"),
    );
    let (sg, su, sd) = (
        decoded("shared_expert.gate_proj"),
        decoded("shared_expert.up_proj"),
        decoded("shared_expert.down_proj"),
    );
    let want: Vec<f32> = h
        .chunks_exact(hidden)
        .flat_map(|x| {
            let mut out = vec![0f32; hidden];
            for (e, w) in route(&matvec(&router, x), top_k) {
                let y = swiglu(
                    &eg[e * ff * hidden..][..ff * hidden],
                    &eu[e * ff * hidden..][..ff * hidden],
                    &ed[e * hidden * ff..][..hidden * ff],
                    x,
                );
                for (o, v) in out.iter_mut().zip(y) {
                    *o += w * v;
                }
            }
            let sh = swiglu(&sg, &su, &sd, x);
            let s: f32 = x.iter().zip(&shared_gate).map(|(a, b)| a * b).sum();
            let g = 1.0 / (1.0 + (-s).exp());
            out.into_iter().zip(sh).map(move |(m, s)| m + s * g)
        })
        .collect();
    let err = worst(&got, &want);
    println!("MoE block: worst error {err:.2e} of the largest value");
    assert!(err < 1e-5, "MoE block: worst error {err:.2e}");
}
