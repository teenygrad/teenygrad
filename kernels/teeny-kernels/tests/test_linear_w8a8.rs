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

//! The W8A8 linear (teenygrad#384): against PyTorch's f32 linear to int8's precision, and
//! against the same int8 sums done one at a time, which it matches to f32 rounding.

use insta::assert_debug_snapshot;
use std::path::PathBuf;
use teeny_core::device::program::Kernel;
use teeny_kernels::nn::mlp::linear_w8a8::{Bias, LinearW8a8Forward, LinearW8a8Op};

#[cfg(feature = "hardware")]
mod testing;

#[test]
fn test_linear_w8a8_asm_output() -> anyhow::Result<()> {
    dotenv::dotenv().ok();

    let kernel = LinearW8a8Forward::<f32>::new(1);
    let target = teeny_runtime::reference_target();
    let path = teeny_runtime::compile_kernel(&kernel, &target, true, false)?;
    let asm = teeny_test::read_compiled_asm(PathBuf::from(path));

    assert_debug_snapshot!(
        format!("linear_w8a8_source_{}", teeny_runtime::BACKEND_NAME),
        kernel.source()
    );
    assert_debug_snapshot!(
        format!("linear_w8a8_asm_{}", teeny_runtime::BACKEND_NAME),
        asm
    );
    Ok(())
}

#[test]
#[should_panic(expected = "a multiple of 8 outputs, not 12")]
fn test_outputs_that_do_not_fill_tiles_are_refused() {
    LinearW8a8Op::<f32>::new(16, 12, Bias::Without);
}

/// Each K3 core group gets its own matrix instruction, one to a tile, and a target without
/// the extension gets none, all from one source.
#[cfg(all(riscv_backend, not(feature = "cuda")))]
#[test]
fn test_each_k3_core_group_gets_its_matrix_tile() -> anyhow::Result<()> {
    use teeny_riscv::compiler::target::Capability;

    dotenv::dotenv().ok();
    let kernel = LinearW8a8Forward::<f32>::new(0);
    let tiles = |capability| -> anyhow::Result<usize> {
        let target = teeny_runtime::Target::new(capability);
        let path = teeny_runtime::compile_kernel(&kernel, &target, true, false)?;
        let asm = std::fs::read_to_string(PathBuf::from(path).with_extension("s"))?;
        Ok(asm.matches("smt.vmadot").count())
    };
    assert_eq!(tiles(Capability::SpacemitK3)?, 0);
    // An A100 multiplies an 8x16 tile at once. An X100's loops have two steps each.
    assert_eq!(tiles(Capability::SpacemitK3A100)?, 1);
    let x100 = tiles(Capability::SpacemitK3X100)?;
    assert!(x100 > 0 && x100.is_multiple_of(2), "{x100} on an X100");
    Ok(())
}

#[cfg(feature = "hardware")]
const N: usize = 24;
#[cfg(feature = "hardware")]
const K: usize = 112;

#[cfg(feature = "hardware")]
fn fixture(name: &str) -> Vec<f32> {
    teeny_test::load_fixture(
        env!("CARGO_MANIFEST_DIR"),
        &format!("linear_w8a8/{name}.bin"),
    )
}

/// Rows to int8 and their scales, as `QuantTokenI8Op` and the weights do it.
#[cfg(feature = "hardware")]
fn quantise(rows: &[f32]) -> (Vec<i8>, Vec<f32>) {
    rows.chunks(K)
        .map(|row| {
            let scale = row.iter().fold(0.0f32, |a, v| a.max(v.abs())) / 127.0;
            let safe = if scale > 0.0 { scale } else { 1.0 };
            let q: Vec<i8> = row.iter().map(|v| (v / safe).round() as i8).collect();
            (q, scale)
        })
        .fold((Vec::new(), Vec::new()), |(mut q, mut s), (row, scale)| {
            q.extend(row);
            s.push(scale);
            (q, s)
        })
}

/// Runs the quantiser and the linear on `x`.
#[cfg(feature = "hardware")]
fn run(x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    use teeny_core::graph::{CustomData, DtypeRepr, SymTensor};
    use teeny_core::model::LoweringMode;
    use teeny_kernels::nn::mlp::{linear_w8a8::pack_w8a8_weights, quant_token::QuantTokenI8Op};

    let rows = x.len() / K;
    let (w, scales) = quantise(&fixture("w"));
    let with = if bias.is_some() {
        Bias::With
    } else {
        Bias::Without
    };
    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![Some(rows), Some(K)]);
    let q = input.record_custom(CustomData::new(QuantTokenI8Op::<f32>::new(K)), &[], None);
    let op = LinearW8a8Op::<f32>::new(K, N, with);
    let y = q.record_custom(CustomData::new(op), &[], None);
    let (device, target) = testing::device_and_target();
    let graph = graph.borrow();
    let mut model = testing::compile(&device, &target, &graph, rows, LoweringMode::Inference);
    let packed = pack_w8a8_weights(&w, &scales, bias, N, K);
    let words: Vec<f32> = packed
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from_le_bytes(*b)))
        .collect();
    let dag = model.graph_to_dag()[y.node_id];
    model.load_param_f32(dag, 0, &words).expect("load weights");
    model.run(&device, &[x], &[dag]).expect("run").remove(0)
}

#[cfg(feature = "hardware")]
#[test]
fn test_w8a8_linear_matches_f32_within_int8_tolerance() {
    let (x, b, want) = (fixture("x"), fixture("b"), fixture("y"));
    let got = run(&x, Some(&b));
    assert_eq!(got.len(), want.len());
    let (_, xs) = quantise(&x);
    let w = fixture("w");
    let (_, ws) = quantise(&w);
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        let (m, n) = (i / N, i % N);
        // Each value is off by at most half a step, so this bounds the sum's error.
        let (x, w) = (&x[m * K..][..K], &w[n * K..][..K]);
        let bound: f32 = x
            .iter()
            .zip(w)
            .map(|(x, w)| 0.5 * (xs[m] * w.abs() + ws[n] * x.abs()) + 0.25 * xs[m] * ws[n])
            .sum();
        assert!(
            (got - want).abs() <= bound * 1.001 + 1e-5,
            "[{m}, {n}]: {got} against {want}, more than {bound} apart"
        );
    }
}

/// The int8 sums are exact, so only the scaling rounds. One row, as in decoding, a whole
/// tile, and a tile and a part, each with and without a bias.
#[cfg(feature = "hardware")]
#[test]
fn test_w8a8_linear_sums_are_exact() {
    let (x, b) = (fixture("x"), fixture("b"));
    let (w, ws) = quantise(&fixture("w"));
    for rows in [1, 3, 5, 8, 11] {
        let x = &x[..rows * K];
        let (q, qs) = quantise(x);
        for bias in [None, Some(&b[..])] {
            let got = run(x, bias);
            assert_eq!(got.len(), rows * N);
            for (i, got) in got.iter().enumerate() {
                let (m, n) = (i / N, i % N);
                let sum: i32 = (0..K)
                    .map(|k| i32::from(q[m * K + k]) * i32::from(w[n * K + k]))
                    .sum();
                let scaled = f64::from(sum) * f64::from(ws[n]) * f64::from(qs[m]);
                let want = scaled + bias.map_or(0.0, |b| f64::from(b[n]));
                let tolerance = 1e-6 * scaled.abs().max(want.abs()) + 1e-12;
                assert!(
                    (f64::from(*got) - want).abs() <= tolerance,
                    "{rows} rows, [{m}, {n}]: {got} against {want}"
                );
            }
        }
    }
}
