// Kernel keys (teenygrad#374): a model launches far fewer distinct kernels than it makes
// launches, since its layers repeat, and the tuner times each key once.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_kernel_keys

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

mod testing;

use crate::testing::{compile, device_and_target};
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;

const ROWS: usize = 4;
const WIDTH: usize = 16;

/// `layers` Linear 16->16 + ReLU pairs, one after another.
fn stack(layers: usize) -> Graph {
    let mut g = Graph::new();
    let shape = vec![Some(ROWS), Some(WIDTH)];
    let mut last = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    for _ in 0..layers {
        let linear = g.add_node(
            Op::Linear {
                in_features: WIDTH,
                out_features: WIDTH,
                has_bias: true,
            },
            vec![last],
            DtypeRepr::F32,
            shape.clone(),
        );
        last = g.add_node(Op::Relu, vec![linear], DtypeRepr::F32, shape.clone());
    }
    g
}

#[test]
fn test_repeated_layers_share_a_kernel_key() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let one = compile(&device, &target, &stack(1), ROWS, LoweringMode::Inference).kernel_keys();
    let three = compile(&device, &target, &stack(3), ROWS, LoweringMode::Inference).kernel_keys();
    assert_eq!(three.launches(), 3 * one.launches());
    assert_eq!(
        three.distinct(),
        one.distinct(),
        "three identical layers, one layer's keys"
    );
    assert!(
        one.distinct().len() >= 2,
        "a Linear and a ReLU: {:?}",
        one.distinct()
    );
    // Each node keeps its own keys, in launch order.
    assert_eq!(three.nodes.len(), 3 * one.nodes.len());
    assert_eq!(three.nodes[0].1, three.nodes[one.nodes.len()].1);
}
