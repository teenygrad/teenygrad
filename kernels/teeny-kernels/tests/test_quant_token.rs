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

//! Per-token int8 quantisation (teenygrad#383): against PyTorch's, and its shape limits.

use insta::assert_debug_snapshot;
use std::path::PathBuf;
use teeny_core::device::program::Kernel;
use teeny_kernels::nn::mlp::quant_token::QuantTokenI8Forward;

#[cfg(feature = "hardware")]
mod testing;

#[test]
fn test_quant_token_asm_output() -> anyhow::Result<()> {
    dotenv::dotenv().ok();

    let kernel = QuantTokenI8Forward::<f32>::new(64);
    let target = teeny_runtime::reference_target();
    let path = teeny_runtime::compile_kernel(&kernel, &target, true, false)?;
    let asm = teeny_test::read_compiled_asm(PathBuf::from(path));

    assert_debug_snapshot!(
        format!("quant_token_source_{}", teeny_runtime::BACKEND_NAME),
        kernel.source()
    );
    assert_debug_snapshot!(
        format!("quant_token_asm_{}", teeny_runtime::BACKEND_NAME),
        asm
    );
    Ok(())
}

#[test]
#[should_panic(expected = "a multiple of 16, not 40")]
fn test_a_row_that_does_not_fill_tiles_is_refused() {
    teeny_kernels::nn::mlp::quant_token::QuantTokenI8Op::<f32>::new(40);
}

/// The quantised values are exact, and each scale to a rounding, for ordinary, large and
/// tiny rows, a row of zeros, and a row whose largest value is in the last, partial block.
#[cfg(feature = "hardware")]
#[test]
fn test_token_absmax_quant_matches_fixture() {
    use teeny_core::graph::{CustomData, DtypeRepr, SymTensor};
    use teeny_core::model::LoweringMode;
    use teeny_kernels::nn::mlp::quant_token::{QuantTokenI8Op, quant_token_words};

    const K: usize = 112;
    let fixture = |name: &str| {
        teeny_test::load_fixture(
            env!("CARGO_MANIFEST_DIR"),
            &format!("quant_token/{name}.bin"),
        )
    };
    let (x, q, s) = (fixture("x"), fixture("q"), fixture("s"));
    let rows = x.len() / K;

    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![Some(rows), Some(K)]);
    let out = input.record_custom(CustomData::new(QuantTokenI8Op::<f32>::new(K)), &[], None);
    let (device, target) = testing::device_and_target();
    let graph = graph.borrow();
    let mut model = testing::compile(&device, &target, &graph, rows, LoweringMode::Inference);
    let dag = model.graph_to_dag()[out.node_id];
    let got = model.run(&device, &[&x], &[dag]).expect("run").remove(0);

    assert_eq!(got.len(), rows * quant_token_words(K));
    let (bytes, scales) = got.split_at(rows * K / 4);
    let bytes: Vec<f32> = bytes
        .iter()
        .flat_map(|w| w.to_bits().to_le_bytes())
        .map(|b| f32::from(b as i8))
        .collect();
    for m in 0..rows {
        // 16 values of each row in the tile, then the next 16.
        let first = m / 8 * 8;
        let in_tile = (rows - first).min(8);
        let row: Vec<f32> = (0..K)
            .map(|k| bytes[first * K + (k / 16 * in_tile + m - first) * 16 + k % 16])
            .collect();
        assert_eq!(row, q[m * K..(m + 1) * K], "row {m}'s int8 values");
        let (scale, want) = (scales[m], s[m]);
        assert!(
            (scale - want).abs() <= want * 1e-6,
            "row {m}'s scale is {scale:e}, not {want:e}"
        );
    }
}
