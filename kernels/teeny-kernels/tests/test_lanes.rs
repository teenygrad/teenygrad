// A schedule on several units at once (teenygrad#372): with nodes pinned to different core
// groups, `TEENY_PLACEMENT=sequential` runs a lane per unit at the same time, the lanes
// waiting on one another only where a node reads another unit's output.
//
// The x86 backend, with fake core groups from `TEENY_X86_GROUPS`, which is read once per
// process: hence a test binary of its own.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_lanes

#![cfg(all(feature = "hardware", x86_backend))]

mod testing;

use std::sync::Once;

use teeny_core::device::topology::UnitId;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::model::{CompileOptions, Pins, Placement, RuntimeModel};

use crate::testing::device_and_target;

const ROWS: usize = 128;
const IN: usize = 256;
const OUT: usize = 256;

/// Units 1 and 2, `a` and `b`, run `x86-64-v3` on two workers each; unit 3, `c`,
/// `x86-64-v2` on two.
fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        dotenv::dotenv().ok();
        // Safety: every test calls this first, and `Once` runs it before any of them reads
        // the environment.
        unsafe {
            std::env::set_var(
                "TEENY_X86_GROUPS",
                "a:2:x86-64-v3,b:2:x86-64-v3,c:2:x86-64-v2",
            )
        };
    });
}

/// A diamond: `x [128, 256]` into two Linear 256->256 + ReLU branches, `left` and `right`,
/// added at `join`.
fn graph() -> (Graph, usize) {
    let mut g = Graph::new();
    let shape = |n| vec![Some(ROWS), Some(n)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape(IN));
    let mut branch = |name: &str| {
        let linear = g.add_node(
            Op::Linear {
                in_features: IN,
                out_features: OUT,
                has_bias: true,
            },
            vec![x],
            DtypeRepr::F32,
            shape(OUT),
        );
        let relu = g.add_node(Op::Relu, vec![linear], DtypeRepr::F32, shape(OUT));
        g.names.insert(linear, format!("{name}_linear"));
        g.names.insert(relu, format!("{name}_relu"));
        relu
    };
    let (left, right) = (branch("left"), branch("right"));
    let join = g.add_node(Op::Add, vec![left, right], DtypeRepr::F32, shape(OUT));
    g.names.insert(join, "join".to_string());
    (g, join)
}

fn compile(
    device: &teeny_runtime::Device<'static>,
    target: &teeny_runtime::Target,
    pins: &str,
    placement: Placement,
) -> RuntimeModel<'static> {
    let (graph, _) = graph();
    let mut model = RuntimeModel::compile_with(
        device,
        &graph,
        &TritonLowering::new(),
        LoweringMode::Inference,
        target,
        ROWS,
        false,
        &CompileOptions {
            pins: Pins::parse(pins).unwrap(),
            ..Default::default()
        },
    )
    .expect("compile");
    model.set_placement(placement);
    let view = &model;
    let slots: Vec<(usize, usize)> = (0..view.graph_to_dag().len())
        .flat_map(|node| {
            (0..)
                .take_while(move |&param| view.param_shape(node, param).is_some())
                .map(move |param| (node, param))
                .collect::<Vec<_>>()
        })
        .collect();
    for (k, (node, param)) in slots.into_iter().enumerate() {
        let n: usize = model.param_shape(node, param).unwrap().iter().product();
        let values: Vec<f32> = (0..n)
            .map(|i| ((i * 7 + k * 3) % 17) as f32 / 64.0 - 0.125)
            .collect();
        model.load_param_f32(node, param, &values).unwrap();
    }
    model
}

fn input(salt: usize) -> Vec<f32> {
    (0..ROWS * IN)
        .map(|i| ((i * 5 + salt) % 11) as f32 / 8.0 - 0.5)
        .collect()
}

fn run(
    device: &teeny_runtime::Device<'static>,
    model: &mut RuntimeModel<'static>,
    x: &[f32],
) -> Vec<f32> {
    let out = model.graph_to_dag()[graph().1];
    model.run(device, &[x], &[out]).expect("run").remove(0)
}

#[test]
fn test_diamond_branches_overlap_in_time() {
    init();
    let (device, target) = device_and_target();
    let pins = "left_*=a,right_*=b";
    let mut off = compile(&device, &target, pins, Placement::Off);
    let mut lanes = compile(&device, &target, pins, Placement::Sequential);
    assert_eq!(lanes.schedule_refusal(), None);

    let mut overlapped = false;
    for salt in 0..5 {
        let x = input(salt);
        // The same programs on the same units, so the same bits.
        assert_eq!(
            run(&device, &mut lanes, &x),
            run(&device, &mut off, &x),
            "feed {salt}"
        );
        let (units, timings) = lanes.schedule_units().expect("a schedule");
        assert_eq!(units, [UnitId::WHOLE_DEVICE, UnitId(1), UnitId(2)]);
        let on = |unit| {
            let mut t = timings.iter().filter(move |t| t.unit == unit);
            let first = t.next().expect("a launch on the unit");
            t.fold((first.start, first.end), |(s, e), t| {
                (s.min(t.start), e.max(t.end))
            })
        };
        let ((l0, l1), (r0, r1)) = (on(UnitId(1)), on(UnitId(2)));
        overlapped |= l0.max(r0) < l1.min(r1);
    }
    assert!(
        overlapped,
        "the two branches never ran at the same time in five replays"
    );
}

/// The same diamond with its branches on groups compiled for different capabilities: the
/// branches' kernels differ, so the sums match within f32 rounding.
#[test]
fn test_diamond_on_two_capabilities_matches_within_tolerance() {
    init();
    let (device, target) = device_and_target();
    let mut lanes = compile(
        &device,
        &target,
        "left_*=a,right_*=c",
        Placement::Sequential,
    );
    let mut whole = compile(&device, &target, "", Placement::Off);
    let x = input(3);
    let (got, want) = (run(&device, &mut lanes, &x), run(&device, &mut whole, &x));
    assert_eq!(
        lanes.schedule_units().unwrap().0,
        [UnitId(0), UnitId(1), UnitId(3)]
    );
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "element {i}: {g} on two capabilities, {w} on unit 0"
        );
    }
}
