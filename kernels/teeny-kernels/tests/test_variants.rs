// Compiling a model's kernels once per unit (teenygrad#366): with `VariantPolicy::All` the
// model still runs unit 0's kernels, and each group's are built for its own capability.
// test_variant_loads counts the artifacts each policy loads.
//
// The x86 backend, with fake core groups from `TEENY_X86_GROUPS`, which is read once per
// process: hence a test binary of its own, every test setting it the same way first.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_variants

#![cfg(all(feature = "hardware", x86_backend))]

mod testing;

use std::process::Command;
use std::sync::Once;

use teeny_core::device::topology::UnitId;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::nn::activation::relu::ReluForward;
use teeny_runtime::model::{CompileOptions, RuntimeModel, VariantPolicy};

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

/// Runs `model` on `x` with every weight 0.5, and returns the Linear's output.
fn run(
    device: &teeny_runtime::Device<'static>,
    model: &mut RuntimeModel<'static>,
    x: &[f32],
) -> Vec<f32> {
    let view = &*model;
    let slots: Vec<(usize, usize)> = (0..view.graph_to_dag().len())
        .flat_map(|node| {
            (0..)
                .take_while(move |&param| view.param_shape(node, param).is_some())
                .map(move |param| (node, param))
                .collect::<Vec<_>>()
        })
        .collect();
    for (node, param) in slots {
        let n: usize = model.param_shape(node, param).unwrap().iter().product();
        model.load_param_f32(node, param, &vec![0.5; n]).unwrap();
    }
    let out = model.graph_to_dag()[graph().1[1]];
    model.run(device, &[x], &[out]).expect("run").remove(0)
}

#[test]
fn test_off_placement_runs_the_same_values_as_before() {
    let _serial = init();
    let x: Vec<f32> = (0..ROWS * IN).map(|i| i as f32 * 0.25 - 2.0).collect();
    let (device, mut single) = compile(VariantPolicy::Single);
    let (_, mut all) = compile(VariantPolicy::All);
    let want = run(&device, &mut single, &x);
    assert_eq!(run(&device, &mut all, &x), want);
    let expected: Vec<f32> = x
        .chunks(IN)
        .flat_map(|row| [row.iter().map(|v| v.max(0.0)).sum::<f32>() * 0.5 + 0.5; OUT])
        .collect();
    assert_eq!(want, expected);
}

/// The disassembly of the ReLU kernel compiled for `unit`'s target.
fn relu_disassembly(unit: UnitId) -> String {
    let (device, _) = device_and_target();
    let targets = teeny_runtime::unit_targets(&device).expect("unit targets");
    let (_, target) = targets
        .iter()
        .find(|(u, _)| *u == unit)
        .unwrap_or_else(|| panic!("no {unit} in {targets:?}"));
    let path = teeny_runtime::compile_kernel(&ReluForward::<f32>::new(1024), target, false, false)
        .expect("compile");
    let out = Command::new("objdump")
        .args(["-d", "--no-show-raw-insn", &path])
        .output()
        .expect("running objdump");
    assert!(
        out.status.success(),
        "objdump {path}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// Compile-only, so any x86_64 machine runs it: each group's binary is built for its own
/// capability. The v3 group's kernel uses AVX2's 256-bit registers; the v2 group's can't.
#[test]
fn test_each_group_gets_a_binary_for_its_capability() {
    let _serial = init();
    let v2 = relu_disassembly(UnitId(1));
    let v3 = relu_disassembly(UnitId(2));
    assert!(
        v3.contains("%ymm"),
        "the x86-64-v3 group's ReLU uses no AVX2 register"
    );
    assert!(
        !v2.contains("%ymm"),
        "the x86-64-v2 group's ReLU uses AVX2 registers"
    );
}
