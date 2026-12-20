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

//! The GGML projections (`teeny_llm::kernels::ggml`), each as a one-op graph compiled
//! through teenyc and run on the device, against the GGUF reader's CPU decoder followed
//! by an f32 product. Random blocks, with scales that are real f16 values, so every bit
//! pattern of the quantised values is exercised. Needs no model.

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
use std::rc::Rc;

use half::f16;
use teeny_core::graph::{CustomData, DtypeRepr, Graph, Op, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_llm::gguf::quants::{Kind, decode};
use teeny_llm::kernels::ggml::{ExpertInputs, GgmlLinearOp, ROWS, Routing, ggml_rows, row_bytes};
use teeny_llm::models::naming::{RecordNamed, name_scope};
use teeny_runtime as runtime;
use teeny_runtime::model::RuntimeModel;

/// A deterministic stream of 64-bit values.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 56) as u8).collect()
    }
}

/// Random blocks of `kind` for `rows` rows of `k`: random bytes, with each f16 scale
/// overwritten by a real value of a size the format's own scales take.
fn blocks(kind: Kind, rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let (_, block) = kind.block();
    let mut raw = rng.bytes(rows * row_bytes(kind, k));
    // Where each block keeps its f16 scales, and their size.
    let scales: &[(usize, f32)] = match kind {
        Kind::Q8_0 => &[(0, 0.01)],
        Kind::Q4K | Kind::Q5K => &[(0, 0.002), (2, 0.002)],
        Kind::Q6K => &[(208, 0.002)],
        Kind::IQ3S | Kind::IQ3XXS => &[(0, 0.01)],
        Kind::IQ4XS => &[(0, 0.0005)],
        other => panic!("no test blocks for {other:?}"),
    };
    for b in raw.chunks_exact_mut(block) {
        for &(at, size) in scales {
            let v = f16::from_f32(rng.unit().abs() * size + size * 0.1).to_le_bytes();
            b[at..at + 2].copy_from_slice(&v);
        }
    }
    raw
}

/// `y[r] = W[expert(r)] x[token(r)]` on the host, from the decoded weights.
fn reference(
    raw: &[u8],
    kind: Kind,
    n: usize,
    k: usize,
    x: &[f32],
    rows: &[(usize, usize)],
) -> Vec<f32> {
    let mut w = Vec::new();
    decode(kind, raw, &mut w);
    rows.iter()
        .flat_map(|&(token, expert)| {
            let x = &x[token * k..][..k];
            let w = &w[expert * n * k..][..n * k];
            w.chunks_exact(k)
                .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Compiles `op` on `x` (and `ids`, if routed), loads `weight`, and runs it.
fn run(
    op: GgmlLinearOp,
    x: &[f32],
    t: usize,
    ids: Option<(&[f32], usize)>,
    weight: &[f32],
) -> Vec<f32> {
    let k = op.k;
    let (first, graph): (SymTensor, Rc<RefCell<Graph>>) =
        SymTensor::input(DtypeRepr::F32, vec![Some(t), Some(k)]);
    let ids_input = ids.map(|(ids, width)| {
        let shape = vec![Some(ids.len() / width), Some(width)];
        let node_id = graph
            .borrow_mut()
            .add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
        SymTensor {
            node_id,
            graph: graph.clone(),
            dtype: DtypeRepr::F32,
            shape,
        }
    });
    let out = {
        let _scope = name_scope("op");
        let others: Vec<&SymTensor> = ids_input.iter().collect();
        first.record_named(CustomData::new(op), &others, None)
    };
    let device = runtime::open().expect("opening the device");
    let graph_ref: &Graph = &graph.borrow();
    let lowering = TritonLowering::new();
    let (_, graph_to_dag) = lowering
        .lower_with_mapping(graph_ref, LoweringMode::Inference)
        .expect("lowering the one-op graph");
    let target = runtime::default_target(&device).expect("the device's target");
    let mut model = RuntimeModel::compile(
        &device,
        graph_ref,
        &lowering,
        LoweringMode::Inference,
        &target,
        t,
        false,
    )
    .expect("compiling the op through teenyc");
    // Only the weights: IQ3_S's codebook slot is filled by the op.
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    let (_, node, idx) = slots
        .iter()
        .find(|(name, ..)| name.ends_with(".weight"))
        .unwrap_or_else(|| panic!("no weight slot in {slots:?}"));
    model
        .load_param_f32(*node, *idx, weight)
        .expect("loading the weights");
    let mut feeds: Vec<&[f32]> = vec![x];
    if let Some((ids, _)) = ids {
        feeds.push(ids);
    }
    let mut got = model
        .run(&device, &feeds, &[graph_to_dag[out.node_id]])
        .expect("running the op");
    got.remove(0)
}

/// Asserts `got` matches `want` to `tol` of the largest value.
fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: output length");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max);
    println!("{what}: worst error {worst:.2e} of the largest value");
    assert!(
        worst <= tol,
        "{what}: worst error {worst:.2e} exceeds {tol:.0e}"
    );
}

fn check_dense(kind: Kind, n: usize, k: usize, t: usize, seed: u64) {
    let mut rng = Rng(seed);
    let raw = blocks(kind, n, k, &mut rng);
    let x: Vec<f32> = (0..t * k).map(|_| rng.unit()).collect();
    let weight = ggml_rows(kind, &raw, 1, n, k).expect("regrouping the rows");
    let got = run(
        GgmlLinearOp::new(kind, n, k, Routing::Dense),
        &x,
        t,
        None,
        &weight,
    );
    let rows: Vec<(usize, usize)> = (0..t).map(|token| (token, 0)).collect();
    let want = reference(&raw, kind, n, k, &x, &rows);
    assert_close(
        &format!("{kind:?} dense [{t}, {k}] -> {n}"),
        &got,
        &want,
        1e-5,
    );
}

fn check_experts(kind: Kind, n: usize, k: usize, seed: u64) {
    let (experts, top_k, t) = (3, 2, 2);
    let mut rng = Rng(seed);
    let raw = blocks(kind, experts * n, k, &mut rng);
    let x: Vec<f32> = (0..t * k).map(|_| rng.unit()).collect();
    // A router's rows: a value that must not be read (where its weights are), then the
    // two expert ids.
    let ids = [9.0, 2.0, 0.0, 9.0, 1.0, 2.0];
    let weight = ggml_rows(kind, &raw, experts, n, k).expect("regrouping the rows");
    let routing = Routing::Experts {
        experts,
        top_k,
        inputs: ExpertInputs::PerToken,
    };
    let got = run(
        GgmlLinearOp::new(kind, n, k, routing),
        &x,
        t,
        Some((&ids, 3)),
        &weight,
    );
    let rows = [(0, 2), (0, 0), (1, 1), (1, 2)];
    let want = reference(&raw, kind, n, k, &x, &rows);
    assert_close(&format!("{kind:?} experts"), &got, &want, 1e-5);

    // The same slots, each reading its own row of `xs` (`[T * top_k, k]`).
    let xs: Vec<f32> = (0..t * top_k * k).map(|_| rng.unit()).collect();
    let routing = Routing::Experts {
        experts,
        top_k,
        inputs: ExpertInputs::PerSlot,
    };
    let got = run(
        GgmlLinearOp::new(kind, n, k, routing),
        &xs,
        t * top_k,
        Some((&ids, 3)),
        &weight,
    );
    let rows = [(0, 2), (1, 0), (2, 1), (3, 2)];
    let want = reference(&raw, kind, n, k, &xs, &rows);
    assert_close(&format!("{kind:?} experts per slot"), &got, &want, 1e-5);
}

#[test]
fn test_q8_0_dense_matches_the_decoded_weights() {
    check_dense(Kind::Q8_0, 2 * ROWS, 128, 3, 1);
}

#[test]
fn test_q8_0_experts_use_each_slot_s_expert() {
    check_experts(Kind::Q8_0, ROWS, 64, 2);
}

#[test]
fn test_q4_k_dense_matches_the_decoded_weights() {
    check_dense(Kind::Q4K, 2 * ROWS, 512, 3, 3);
}

#[test]
fn test_q4_k_experts_use_each_slot_s_expert() {
    check_experts(Kind::Q4K, ROWS, 256, 4);
}

#[test]
fn test_q6_k_dense_matches_the_decoded_weights() {
    check_dense(Kind::Q6K, 2 * ROWS, 512, 3, 5);
}

#[test]
fn test_q6_k_experts_use_each_slot_s_expert() {
    check_experts(Kind::Q6K, ROWS, 256, 6);
}

#[test]
fn test_iq3_s_dense_matches_the_decoded_weights() {
    check_dense(Kind::IQ3S, 2 * ROWS, 512, 3, 7);
}

#[test]
fn test_iq3_s_experts_use_each_slot_s_expert() {
    check_experts(Kind::IQ3S, ROWS, 256, 8);
}

#[test]
fn test_q5_k_dense_matches_the_decoded_weights() {
    check_dense(Kind::Q5K, 2 * ROWS, 512, 3, 9);
}

#[test]
fn test_q5_k_experts_use_each_slot_s_expert() {
    check_experts(Kind::Q5K, ROWS, 256, 10);
}

#[test]
fn test_iq3_xxs_dense_matches_the_decoded_weights() {
    check_dense(Kind::IQ3XXS, 2 * ROWS, 512, 3, 11);
}

#[test]
fn test_iq3_xxs_experts_use_each_slot_s_expert() {
    check_experts(Kind::IQ3XXS, ROWS, 256, 12);
}

#[test]
fn test_iq4_xs_dense_matches_the_decoded_weights() {
    check_dense(Kind::IQ4XS, 2 * ROWS, 512, 3, 13);
}

#[test]
fn test_iq4_xs_experts_use_each_slot_s_expert() {
    check_experts(Kind::IQ4XS, ROWS, 256, 14);
}
