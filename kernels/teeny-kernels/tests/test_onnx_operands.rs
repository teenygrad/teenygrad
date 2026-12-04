// An imported model's weights reach its kernels, and nothing about running one is
// left to guesswork (teenygrad#131).
//
// The ONNX importer turns every initializer into an `Op::Input`, while a Conv,
// BatchNorm2d or LayerNorm kernel reads its weights from parameter slots. These
// inputs used to be left dangling: `run` still wanted a feed for each one, in an order
// nothing exposed, and a slot nobody loaded ran as zeros without a word. Now the
// lowering says which operand fills which slot, `RuntimeModel` takes no feed for
// them, loads them with `load_operand_f32`, and refuses to run with one unloaded.
//
// The fixture (tests/fixtures/onnx_operands, from its generate.py) leaves every node
// unnamed, as many exporters do:
//
//   x -> Conv 3x3 (w1, b1) -> BatchNormalization -> Relu -> Conv 1x1 (w2)
//     -> LayerNormalization (ln_scale, ln_bias) -> y
//
//   cargo test -p teeny-kernels --features hardware --test test_onnx_operands
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware \
//       --test test_onnx_operands
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware \
//       --test test_onnx_operands

use std::collections::BTreeMap;

use teeny_core::graph::Graph;
use teeny_core::model::{Lowering, LoweringMode, ParamBinding};
use teeny_kernels::graph::TritonLowering;
use teeny_onnx::{Onnx, TensorData};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/onnx_operands");

fn import() -> (Graph, BTreeMap<usize, TensorData>) {
    Onnx::from_path_with_tensors(format!("{DIR}/model.onnx")).expect("import")
}

/// The graph node of the value named `name`.
fn node_named(graph: &Graph, name: &str) -> usize {
    graph
        .names
        .iter()
        .find_map(|(&i, n)| (n == name).then_some(i))
        .unwrap_or_else(|| panic!("no node named {name}"))
}

/// Each binding as `(operand name, DAG node, slot)`, sorted.
fn bindings(graph: &Graph, mode: LoweringMode) -> (Vec<(String, usize, usize)>, Vec<usize>) {
    let lowering = TritonLowering::new();
    let (_, graph_to_dag) = lowering.lower_with_mapping(graph, mode).expect("lower");
    let mut named: Vec<(String, usize, usize)> = lowering
        .param_bindings(graph, &graph_to_dag, mode)
        .into_iter()
        .map(
            |ParamBinding {
                 operand,
                 node,
                 param,
                 ..
             }| (graph.names[&operand].clone(), node, param),
        )
        .collect();
    named.sort();
    (named, graph_to_dag)
}

/// Every initializer fills exactly the slot its op's kernel reads it from.
#[test]
fn test_every_initializer_is_bound_to_its_slot() {
    let (graph, _) = import();
    let (got, graph_to_dag) = bindings(&graph, LoweringMode::Inference);
    let consumer = |input: &str| {
        let operand = node_named(&graph, input);
        let g = graph
            .nodes
            .iter()
            .position(|n| n.inputs.contains(&operand))
            .expect("a consumer");
        graph_to_dag[g]
    };
    let (conv1, bn, conv2, ln) = (
        consumer("w1"),
        consumer("bn_scale"),
        consumer("w2"),
        consumer("ln_scale"),
    );
    let mut want: Vec<(String, usize, usize)> = [
        ("w1", conv1, 0),
        ("b1", conv1, 1),
        ("bn_scale", bn, 0),
        ("bn_shift", bn, 1),
        ("bn_mean", bn, 2),
        ("bn_var", bn, 3),
        ("w2", conv2, 0),
        ("ln_scale", ln, 0),
        ("ln_bias", ln, 1),
    ]
    .into_iter()
    .map(|(n, d, p)| (n.to_string(), d, p))
    .collect();
    want.sort();
    assert_eq!(got, want);
}

/// Training splits a biased Conv2d into the convolution and a bias add after it; the
/// bias is bound to, and read by, the bias add alone.
#[test]
fn test_a_split_conv_binds_its_bias_to_the_bias_add() {
    let (graph, _) = import();
    let (got, graph_to_dag) = bindings(&graph, LoweringMode::Training);
    let w1 = got.iter().find(|b| b.0 == "w1").expect("w1 bound");
    let b1 = got.iter().find(|b| b.0 == "b1").expect("b1 bound");
    assert_eq!(
        (b1.1, b1.2),
        (w1.1 + 1, 0),
        "bias goes to the node after the conv"
    );

    let lowering = TritonLowering::new();
    let dag = lowering
        .lower(&graph, LoweringMode::Training)
        .expect("lower");
    let b1_dag = graph_to_dag[node_named(&graph, "b1")];
    let readers: Vec<usize> = (0..dag.len())
        .filter(|&d| dag.node(d).parents.contains(&b1_dag))
        .collect();
    assert_eq!(readers, vec![b1.1], "only the bias add has b1 as a parent");
}

#[cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]
mod execution {
    use super::*;
    use teeny_runtime::Target;
    use teeny_runtime::model::RuntimeModel;

    #[cfg(feature = "cuda")]
    fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
        let env = teeny_test::cuda::setup_cuda_env().expect("cuda env");
        let target = Target::new(env.capability);
        (env.device, target)
    }

    #[cfg(all(riscv_backend, not(feature = "cuda")))]
    fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
        use teeny_riscv::compiler::target::Capability;
        (
            teeny_runtime::Device::new(Default::default()),
            Target::new(Capability::SpacemitK3),
        )
    }

    #[cfg(all(x86_backend, not(any(feature = "cuda", riscv_backend))))]
    fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
        use teeny_x86::compiler::target::Capability;
        (
            teeny_runtime::Device::new(Default::default()),
            Target::new(Capability::Native),
        )
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    fn fixture(name: &str) -> Vec<f32> {
        floats(&std::fs::read(format!("{DIR}/{name}")).expect("fixture"))
    }

    fn compile<'a>(
        device: &teeny_runtime::Device<'a>,
        target: &Target,
        graph: &Graph,
    ) -> RuntimeModel<'a> {
        RuntimeModel::compile(
            device,
            graph,
            &TritonLowering::new(),
            LoweringMode::Inference,
            target,
            1,
            false,
        )
        .expect("compile")
    }

    /// Loads every initializer into the slots that read it.
    fn load_operands(
        model: &mut RuntimeModel<'_>,
        graph: &Graph,
        tensors: &BTreeMap<usize, TensorData>,
    ) {
        let operands: Vec<usize> = model.operand_inputs().collect();
        for (&g, tensor) in tensors {
            let d = model.graph_to_dag()[g];
            assert!(
                operands.contains(&d),
                "initializer {} is not an operand input",
                graph.names[&g]
            );
            model
                .load_operand_f32(d, &floats(&tensor.bytes))
                .expect("load operand");
        }
    }

    /// Fed only `x`, with the weights loaded as operands, the model matches ONNX Runtime.
    #[test]
    fn test_an_imported_model_matches_onnxruntime() {
        dotenv::dotenv().ok();
        let (graph, tensors) = import();
        let (device, target) = device_and_target();
        let mut model = compile(&device, &target, &graph);
        assert_eq!(model.feed_names(), vec!["x".to_string()]);
        assert_eq!(model.operand_inputs().count(), tensors.len());
        load_operands(&mut model, &graph, &tensors);

        let x = fixture("x.bin");
        let want = fixture("y.bin");
        let y = model.graph_to_dag()[graph.nodes.len() - 1];
        for got in [
            model.run(&device, &[&x], &[y]).expect("run"),
            model
                .run_named(&device, &[("x", &x)], &[y])
                .expect("run_named"),
        ] {
            let worst = got[0]
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f32, f32::max);
            assert!(worst <= 1e-5, "worst |teenygrad - onnxruntime| = {worst}");
        }
    }

    /// A slot that reads an initializer nobody loaded is an error, not zeros.
    #[test]
    fn test_running_with_an_unloaded_operand_is_refused() {
        dotenv::dotenv().ok();
        let (graph, tensors) = import();
        let (device, target) = device_and_target();
        let mut model = compile(&device, &target, &graph);
        let x = fixture("x.bin");
        let y = model.graph_to_dag()[graph.nodes.len() - 1];

        let err = model.run(&device, &[&x], &[y]).expect_err("nothing loaded");
        assert!(err.to_string().contains("never loaded"), "{err}");

        // All but one loaded: still refused, and the error names the one left.
        let ln_bias = node_named(&graph, "ln_bias");
        let rest: BTreeMap<usize, TensorData> =
            tensors.into_iter().filter(|&(g, _)| g != ln_bias).collect();
        load_operands(&mut model, &graph, &rest);
        let err = model
            .run(&device, &[&x], &[y])
            .expect_err("ln_bias missing");
        assert!(err.to_string().contains("ln_bias"), "{err}");
    }

    /// The wrong number of feeds, a feed of the wrong size, or an unknown name each
    /// fail with the feeds the model expects.
    #[test]
    fn test_bad_feeds_are_refused_with_the_expected_order() {
        dotenv::dotenv().ok();
        let (graph, tensors) = import();
        let (device, target) = device_and_target();
        let mut model = compile(&device, &target, &graph);
        load_operands(&mut model, &graph, &tensors);
        let x = fixture("x.bin");
        let y = model.graph_to_dag()[graph.nodes.len() - 1];

        let too_many = model.run(&device, &[&x, &x], &[y]).expect_err("two feeds");
        assert!(too_many.to_string().contains("[\"x\"]"), "{too_many}");
        let short = model
            .run(&device, &[&x[1..]], &[y])
            .expect_err("short feed");
        assert!(short.to_string().contains("feed 0 (x)"), "{short}");
        let unknown = model
            .run_named(&device, &[("w1", &x)], &[y])
            .expect_err("w1 is not a feed");
        assert!(unknown.to_string().contains("[\"x\"]"), "{unknown}");
    }

    /// Unnamed nodes still list their slots, keyed by node index.
    #[test]
    fn test_unnamed_nodes_list_their_slots() {
        dotenv::dotenv().ok();
        let (graph, _) = import();
        let (device, target) = device_and_target();
        let model = compile(&device, &target, &graph);
        let keys: Vec<String> = model.param_info_named().map(|(k, _, _)| k).collect();
        assert_eq!(keys.len(), 9, "{keys:?}");
        assert!(
            keys.iter().all(|k| k.starts_with('#')
                && (k.contains(".weight") || k.contains(".bias") || k.contains(".running_"))),
            "{keys:?}"
        );
    }
}
