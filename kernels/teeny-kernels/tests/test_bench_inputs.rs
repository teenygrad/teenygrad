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

// What a tune times index-reading ops on (teenygrad#476): a Gather of constant indices
// gets its own indices (its init data), and a ScatterElements or ScatterND gets in-range
// i64 indices, where both used to get random words. The slots that feed a kernel's integer
// pointers are found from the kernel's own entry point.
//
//   cargo test -p teeny-kernels --features hardware --test test_bench_inputs

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

mod testing;

use teeny_core::graph::{ConstantMap, ConstantTensor, DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::model::RuntimeModel;
use teeny_runtime::tune::Rng;

use crate::testing::device_and_target;

fn dims(s: &[usize]) -> Vec<Option<usize>> {
    s.iter().map(|&d| Some(d)).collect()
}

/// `graph` compiled with `TritonLowering` and `constants`; the DAG index of graph node
/// `node`.
fn compile(
    device: &teeny_runtime::Device<'static>,
    graph: &Graph,
    constants: ConstantMap,
    node: usize,
) -> (RuntimeModel<'static>, usize) {
    let (_, target) = device_and_target();
    let model = RuntimeModel::compile(
        device,
        graph,
        &TritonLowering::new().with_constants(constants),
        LoweringMode::Inference,
        &target,
        1,
        false,
    )
    .unwrap_or_else(|e| panic!("compiling: {e:#}"));
    let dag = model.graph_to_dag()[node];
    (model, dag)
}

/// Each `i64` in `words`, two words to one, low first.
fn i64s(words: &[f32]) -> Vec<i64> {
    words
        .chunks(2)
        .map(|w| i64::from(w[0].to_bits()) | i64::from(w[1].to_bits()) << 32)
        .collect()
}

#[test]
fn test_a_constant_gather_is_tuned_on_its_own_indices() {
    let indices: [i64; 5] = [3, 0, 2, -1, 1];
    let mut g = Graph::new();
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, dims(&[4, 6]));
    let i = g.add_node(
        Op::Constant {
            dtype: DtypeRepr::I64,
            shape: vec![Some(indices.len())],
        },
        vec![],
        DtypeRepr::I64,
        vec![Some(indices.len())],
    );
    let gather = g.add_node(
        Op::Gather { axis: 0 },
        vec![x, i],
        DtypeRepr::F32,
        dims(&[5, 6]),
    );
    let mut constants = ConstantMap::new();
    constants.insert(
        i,
        ConstantTensor {
            dtype: DtypeRepr::I64,
            shape: vec![Some(indices.len())],
            bytes: indices.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
    );

    let (device, _) = device_and_target();
    let (model, node) = compile(&device, &g, constants, gather);
    let index_args = model.index_args(node);
    assert_eq!(index_args.len(), 1, "{index_args:?}");
    assert_eq!(
        (
            index_args[0].slot,
            index_args[0].arg.as_str(),
            index_args[0].pointee.as_str()
        ),
        (1, "i_ptr", "i32"),
        "the indices parameter feeds the kernel's i32 pointer"
    );

    let slots = model
        .bench_inputs(node, &mut Rng::new(1))
        .expect("a kernel")
        .expect("bench inputs");
    // Normalised as the model loads them: -1 is the last row.
    let got: Vec<i32> = slots[1][..indices.len()]
        .iter()
        .map(|w| w.to_bits() as i32)
        .collect();
    assert_eq!(got, [3, 0, 2, 3, 1]);
}

#[test]
fn test_scatter_elements_is_tuned_on_in_range_indices() {
    // Data [5, 3], two rows of updates along axis 0.
    let mut g = Graph::new();
    let d = g.add_node(Op::Input, vec![], DtypeRepr::F32, dims(&[5, 3]));
    let i = g.add_node(Op::Input, vec![], DtypeRepr::I64, dims(&[2, 3]));
    let u = g.add_node(Op::Input, vec![], DtypeRepr::F32, dims(&[2, 3]));
    let scatter = g.add_node(
        Op::ScatterElements { axis: 0 },
        vec![d, i, u],
        DtypeRepr::F32,
        dims(&[5, 3]),
    );

    let (device, _) = device_and_target();
    let (model, node) = compile(&device, &g, ConstantMap::new(), scatter);
    let index_args = model.index_args(node);
    assert!(
        index_args
            .iter()
            .any(|a| a.slot == 1 && a.arg == "idx_ptr" && a.pointee == "i64"),
        "{index_args:?}"
    );

    let slots = model
        .bench_inputs(node, &mut Rng::new(2))
        .expect("a kernel")
        .expect("bench inputs");
    let indices = i64s(&slots[1]);
    assert_eq!(indices.len(), 6);
    assert!(indices.iter().all(|&v| (0..5).contains(&v)), "{indices:?}");
}

#[test]
fn test_scatter_nd_is_tuned_on_in_range_coordinates_and_its_own_metadata() {
    // Data [4, 6, 2], three rows of two coordinates each into its first two axes.
    let mut g = Graph::new();
    let d = g.add_node(Op::Input, vec![], DtypeRepr::F32, dims(&[4, 6, 2]));
    let i = g.add_node(Op::Input, vec![], DtypeRepr::I64, dims(&[3, 2]));
    let u = g.add_node(Op::Input, vec![], DtypeRepr::F32, dims(&[3, 2]));
    let scatter = g.add_node(
        Op::ScatterND,
        vec![d, i, u],
        DtypeRepr::F32,
        dims(&[4, 6, 2]),
    );

    let (device, _) = device_and_target();
    let (model, node) = compile(&device, &g, ConstantMap::new(), scatter);
    let slots = model
        .bench_inputs(node, &mut Rng::new(3))
        .expect("a kernel")
        .expect("bench inputs");
    let coords = i64s(&slots[1]);
    assert_eq!(coords.len(), 6);
    assert!(coords.iter().all(|&v| (0..4).contains(&v)), "{coords:?}");
    // The metadata parameter holds the strides and extents of the indexed axes.
    let meta: Vec<i32> = slots[3][..4].iter().map(|w| w.to_bits() as i32).collect();
    assert_eq!(meta, [12, 2, 4, 6]);
}

/// Integer tensors that are data, not indices, are filled without complaint: an Add of two
/// `i64` tensors, whose kernel is generic over the dtype, so no slot reads integers; and a
/// Cast from `i64`, whose kernel declares an `i32` pointer but whose op asks for random
/// bytes there.
#[test]
fn test_integer_data_is_not_taken_for_indices() {
    let mut g = Graph::new();
    let a = g.add_node(Op::Input, vec![], DtypeRepr::I64, dims(&[4, 8]));
    let b = g.add_node(Op::Input, vec![], DtypeRepr::I64, dims(&[4, 8]));
    let sum = g.add_node(Op::Add, vec![a, b], DtypeRepr::I64, dims(&[4, 8]));
    let cast = g.add_node(
        Op::Cast { to: DtypeRepr::F32 },
        vec![sum],
        DtypeRepr::F32,
        dims(&[4, 8]),
    );

    let (device, _) = device_and_target();
    for (node, reads_integers) in [(sum, false), (cast, true)] {
        let (model, dag) = compile(&device, &g, ConstantMap::new(), node);
        assert_eq!(
            !model.index_args(dag).is_empty(),
            reads_integers,
            "node {node}"
        );
        model
            .bench_inputs(dag, &mut Rng::new(4))
            .expect("a kernel")
            .unwrap_or_else(|e| panic!("node {node}: {e:#}"));
    }
}
