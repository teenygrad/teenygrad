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

// One model on two backends in one process (teenygrad#333): `BackendModel<'a, B>` is generic
// over the backend, so a build with both `x86` and `qemu` compiles and runs the same graph on
// x86 natively and on RISC-V under QEMU, and the answers agree.
//
//   cargo test -p teeny-kernels --no-default-features \
//       --features x86,qemu,hardware,training --test test_two_backends

#![cfg(all(feature = "hardware", feature = "x86", feature = "riscv"))]

use teeny_core::device::backend::Backend;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::model::{BackendModel, CompileOptions};

const ROWS: usize = 4;
const IN: usize = 32;
const OUT: usize = 16;

/// `x [4, 32] -> Linear 32->16`, with the Linear's node.
fn graph() -> (Graph, usize) {
    let mut g = Graph::new();
    let x = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let linear = g.add_node(
        Op::Linear {
            in_features: IN,
            out_features: OUT,
            has_bias: true,
        },
        vec![x],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    (g, linear)
}

/// A value in [-1, 1) that differs from one index (and `salt`) to the next.
fn value(i: usize, salt: usize) -> f32 {
    ((i * 37 + salt * 11) % 64) as f32 / 32.0 - 1.0
}

fn weight() -> Vec<f32> {
    (0..OUT * IN).map(|i| value(i, 1)).collect()
}

fn bias() -> Vec<f32> {
    (0..OUT).map(|i| value(i, 2)).collect()
}

fn input() -> Vec<f32> {
    (0..ROWS * IN).map(|i| value(i, 3)).collect()
}

/// `x W^T + b`, with `W` as `[OUT, IN]`.
fn reference() -> Vec<f32> {
    let (w, b, x) = (weight(), bias(), input());
    (0..ROWS * OUT)
        .map(|i| {
            let (r, o) = (i / OUT, i % OUT);
            b[o] + (0..IN).map(|k| x[r * IN + k] * w[o * IN + k]).sum::<f32>()
        })
        .collect()
}

/// The graph compiled for `target` on backend `B`'s `device`, fed and run once.
fn run_on<B: Backend>(device: &B::Device<'_>, target: &B::Target) -> Vec<f32> {
    let (g, linear) = graph();
    let mut model = BackendModel::<B>::compile_with(
        device,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        target,
        ROWS,
        false,
        &CompileOptions::default(),
    )
    .unwrap_or_else(|e| panic!("compiling on {}: {e:#}", B::NAME));
    let node = model.graph_to_dag()[linear];
    model.load_param_f32(node, 0, &weight()).expect("weight");
    model.load_param_f32(node, 1, &bias()).expect("bias");
    let mut out = model
        .run(device, &[&input()], &[node])
        .unwrap_or_else(|e| panic!("running on {}: {e:#}", B::NAME));
    out.remove(0)
}

fn assert_close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "{name}[{i}] = {g}, want {w}"
        );
    }
}

#[test]
fn test_one_model_runs_on_x86_and_riscv_in_one_process() {
    dotenv::dotenv().ok();
    use teeny_runtime::backends::{Riscv, X86};
    let x86 = <X86 as Backend>::Device::new(Default::default());
    let x86_out = run_on::<X86>(
        &x86,
        &teeny_x86::compiler::target::Target::new(teeny_x86::compiler::target::Capability::Native),
    );
    let riscv = <Riscv as Backend>::Device::new(Default::default());
    let riscv_out = run_on::<Riscv>(
        &riscv,
        &teeny_riscv::compiler::target::Target::new(
            teeny_riscv::compiler::target::Capability::SpacemitK3,
        ),
    );
    let want = reference();
    assert_close("x86", &x86_out, &want);
    assert_close("riscv", &riscv_out, &want);
}
