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

/// A chain across two units, `x -> a1 (a) -> b1 (b) -> a2 (a) -> b2 (b)`, each step a
/// ReLU: every link waits for the one before, so a lane schedule orders every buffer
/// against the next but one and shares their bytes (#373), as a schedule on one unit would.
#[test]
fn test_lane_schedule_shares_storage_it_can_order() {
    init();
    let (device, target) = device_and_target();
    let mut g = Graph::new();
    let shape = vec![Some(ROWS), Some(IN)];
    let mut last = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let x = last;
    for name in ["a1", "b1", "a2", "b2"] {
        last = g.add_node(Op::Relu, vec![last], DtypeRepr::F32, shape.clone());
        g.names.insert(last, name.to_string());
    }
    let mut model = RuntimeModel::compile_with(
        &device,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
        &CompileOptions {
            pins: Pins::parse("a*=a,b*=b").unwrap(),
            ..Default::default()
        },
    )
    .expect("compile");
    let out = model.graph_to_dag()[last];
    let capture = model.capture(&device, &[out]).expect("capture");
    assert_eq!(capture.units(), [UnitId(1), UnitId(2)]);
    let stats = capture.buffer_stats();
    // Four activations of ROWS * IN words: a1's bytes serve a2 once b1 has read them.
    assert!(
        stats.allocated_words < 4 * ROWS * IN && stats.reused > 0,
        "{stats:?}"
    );
    let feed: Vec<f32> = (0..ROWS * IN).map(|i| i as f32 % 7.0 - 3.0).collect();
    let got = model
        .run_captured(&device, &capture, &[&feed])
        .expect("replay");
    let want: Vec<f32> = feed.iter().map(|v| v.max(0.0)).collect();
    assert_eq!(got, vec![want]);
    let _ = x;
}

/// The model's input buffers are never arena memory: the planner places only what the
/// schedule writes, which a debug build checks as it lays the arena out.
#[test]
fn test_feed_pointer_is_not_in_the_arena() {
    init();
    let (device, target) = device_and_target();
    let mut lanes = compile(
        &device,
        &target,
        "left_*=a,right_*=b",
        Placement::Sequential,
    );
    let out = lanes.graph_to_dag()[graph().1];
    let capture = lanes.capture(&device, &[out]).expect("capture");
    let (a, b) = (input(1), input(2));
    let first = lanes.run_captured(&device, &capture, &[&a]).unwrap();
    let second = lanes.run_captured(&device, &capture, &[&b]).unwrap();
    assert_ne!(first, second, "the second feed didn't reach the kernels");
    assert_eq!(lanes.run_captured(&device, &capture, &[&a]).unwrap(), first);
}

/// A cap below what the arena needs fails laying the schedule out, not the run.
#[test]
fn test_arena_cap_fails_planning() {
    init();
    let (device, target) = device_and_target();
    let (graph, join) = graph();
    let mut model = RuntimeModel::compile_with(
        &device,
        &graph,
        &TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
        &CompileOptions {
            arena_cap_words: Some(1024),
            ..Default::default()
        },
    )
    .expect("compile");
    let out = model.graph_to_dag()[join];
    let err = model
        .capture(&device, &[out])
        .err()
        .expect("over the cap")
        .to_string();
    assert!(err.contains("1024-word cap"), "{err}");
}
