// How many programs compiling a model once per unit loads (teenygrad#366):
// `VariantPolicy::Single` builds unit 0's alone, `All` one artifact per capability, shared
// by the groups that run it.
//
// The x86 backend, with fake core groups from `TEENY_X86_GROUPS`. One test in a binary of its
// own, since another test's compiles would load the programs it counts.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_variant_loads

#![cfg(all(feature = "hardware", x86_backend))]

mod testing;

use std::sync::Once;

use teeny_core::device::topology::UnitId;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_runtime::model::{CompileOptions, RuntimeModel, VariantPolicy, program_loads};

use crate::testing::device_and_target;

const ROWS: usize = 3;
const IN: usize = 8;
const OUT: usize = 4;

/// Units 1 and 3 run `x86-64-v2`, unit 2 `x86-64-v3`. The guard keeps the tests one at a
/// time, so no other test's loads land in one counting them.
fn init() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        dotenv::dotenv().ok();
        // Safety: every test calls this first, and `Once` runs it before any of them reads
        // the environment.
        unsafe {
            std::env::set_var(
                "TEENY_X86_GROUPS",
                "v2:1:x86-64-v2,v3:1:x86-64-v3,v2b:1:x86-64-v2",
            )
        };
    });
    guard
}

/// `x [3, 8] -> relu -> Linear 8->4`, with a bias.
fn graph() -> (Graph, [usize; 2]) {
    let mut g = Graph::new();
    let x = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let a = g.add_node(
        Op::Relu,
        vec![x],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let b = g.add_node(
        Op::Linear {
            in_features: IN,
            out_features: OUT,
            has_bias: true,
        },
        vec![a],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    (g, [a, b])
}

fn compile(policy: VariantPolicy) -> (teeny_runtime::Device<'static>, RuntimeModel<'static>) {
    let (graph, _) = graph();
    let (device, target) = device_and_target();
    let model = RuntimeModel::compile_with(
        &device,
        &graph,
        &teeny_kernels::graph::TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
        &CompileOptions {
            policy,
            ..Default::default()
        },
    )
    .expect("compile");
    (device, model)
}

#[test]
fn test_single_policy_compiles_one_variant_and_all_one_artifact_per_capability() {
    let _serial = init();
    let (_, nodes) = graph();

    let before = program_loads();
    let (_device, single) = compile(VariantPolicy::Single);
    let per_variant = program_loads() - before;
    assert!(per_variant > 0, "the model loaded no programs");
    for g in nodes {
        let node = single.graph_to_dag()[g];
        assert_eq!(
            single.variant_units(node),
            Some(vec![UnitId(0)]),
            "node {node}"
        );
    }

    let (_device, all) = compile(VariantPolicy::All);
    for g in nodes {
        let node = all.graph_to_dag()[g];
        assert_eq!(
            all.variant_units(node),
            Some((0..4).map(UnitId).collect()),
            "node {node}"
        );
    }
    // Unit 0's programs were loaded already; the three groups add one variant for
    // x86-64-v2, shared by units 1 and 3, and one for x86-64-v3.
    assert_eq!(program_loads() - before, 3 * per_variant);
}
