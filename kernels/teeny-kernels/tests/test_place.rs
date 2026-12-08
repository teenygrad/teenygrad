// Pinning a model's nodes to units (teenygrad#367): a pinned node runs on its core group,
// synchronously, and the others on unit 0; a pin naming a unit the device doesn't have
// fails the load and lists the units.
//
// The x86 backend, with fake core groups from `TEENY_X86_GROUPS`, which is read once per
// process: hence a test binary of its own.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_place

#![cfg(all(feature = "hardware", x86_backend))]

mod testing;

use std::sync::Once;

use teeny_core::device::topology::UnitId;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::model::{CompileOptions, Pins, RuntimeModel};

use crate::testing::device_and_target;

const ROWS: usize = 3;
const IN: usize = 8;
const OUT: usize = 4;

/// Unit 1, `v2`, runs `x86-64-v2` on one worker; unit 2, `v3`, `x86-64-v3` on two.
fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        dotenv::dotenv().ok();
        // Safety: every test calls this first, and `Once` runs it before any of them reads
        // the environment.
        unsafe { std::env::set_var("TEENY_X86_GROUPS", "v2:1:x86-64-v2,v3:2:x86-64-v3") };
    });
}

/// `x [3, 8] -> relu (act) -> Linear 8->4 (proj)`, with a bias.
fn graph() -> (Graph, [usize; 2]) {
    let mut g = Graph::new();
    let x = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let act = g.add_node(
        Op::Relu,
        vec![x],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let proj = g.add_node(
        Op::Linear {
            in_features: IN,
            out_features: OUT,
            has_bias: true,
        },
        vec![act],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    g.names.insert(act, "act".to_string());
    g.names.insert(proj, "proj".to_string());
    (g, [act, proj])
}

fn compile(
    device: &teeny_runtime::Device<'static>,
    target: &teeny_runtime::Target,
    pins: &str,
) -> anyhow::Result<RuntimeModel<'static>> {
    let (graph, _) = graph();
    RuntimeModel::compile_with(
        device,
        &graph,
        &TritonLowering::new(),
        LoweringMode::Inference,
        target,
        ROWS,
        false,
        &CompileOptions {
            pins: Pins::parse(pins)?,
            ..Default::default()
        },
    )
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
fn test_place_pin_runs_the_named_node_on_that_unit() {
    init();
    let (device, target) = device_and_target();
    let x: Vec<f32> = (0..ROWS * IN).map(|i| i as f32 * 0.25 - 2.0).collect();
    let mut unpinned = compile(&device, &target, "").unwrap();
    let want = run(&device, &mut unpinned, &x);

    let mut pinned = compile(&device, &target, "ac*=v3").unwrap();
    let [act, proj] = graph().1.map(|g| pinned.graph_to_dag()[g]);
    assert_eq!(pinned.node_unit(act), Some(UnitId(2)));
    assert_eq!(pinned.node_unit(proj), Some(UnitId(0)));
    assert_eq!(pinned.variant_units(act), Some(vec![UnitId(0), UnitId(2)]));

    let (v2, v3) = (
        teeny_x86::device::group_launches("v2"),
        teeny_x86::device::group_launches("v3"),
    );
    assert_eq!(run(&device, &mut pinned, &x), want);
    assert!(
        teeny_x86::device::group_launches("v3") > v3,
        "the pinned relu didn't run on the v3 group"
    );
    assert_eq!(teeny_x86::device::group_launches("v2"), v2);
}

#[test]
fn test_place_unknown_unit_names_the_known_ones() {
    init();
    let (device, target) = device_and_target();
    let err = compile(&device, &target, "act=a100")
        .err()
        .expect("a pin to a unit that doesn't exist compiled")
        .to_string();
    assert!(err.contains("`a100`"), "{err}");
    assert!(err.contains("device, v2, v3"), "{err}");
}

/// A capture of a pinned model runs in a lane per unit (#372), and gives what a run does.
#[test]
fn test_a_pinned_model_captures_into_lanes() {
    init();
    let (device, target) = device_and_target();
    let x: Vec<f32> = (0..ROWS * IN).map(|i| i as f32 * 0.25 - 2.0).collect();
    let mut pinned = compile(&device, &target, "proj=v3").unwrap();
    let want = run(&device, &mut pinned, &x);
    let out = pinned.graph_to_dag()[graph().1[1]];
    let capture = pinned.capture(&device, &[out]).expect("capture");
    assert_eq!(capture.units(), [UnitId(0), UnitId(2)]);
    assert_eq!(capture.unit_events(), 1);
    // Other tests run alongside, so only the pinned group's count is known to move.
    let v3 = teeny_x86::device::group_launches("v3");
    let got = pinned
        .run_captured(&device, &capture, &[&x])
        .expect("replay");
    assert_eq!(got, vec![want]);
    assert!(teeny_x86::device::group_launches("v3") > v3);
}
