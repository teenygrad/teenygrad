// `TEENY_RUNTIME_PROFILE` with a schedule on several units (teenygrad#372): each node's time
// is what its own unit measured, and a replay's total is its wall time, not the sum of the
// units' busy times.
//
// The x86 backend, with fake core groups from `TEENY_X86_GROUPS`; the groups and the
// profile are per process, and the profile sums every model's runs, hence a test binary of
// its own.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_lanes_profile

#![cfg(all(feature = "hardware", x86_backend))]

mod testing;

use std::sync::Once;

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
            );
            std::env::set_var("TEENY_RUNTIME_PROFILE", profile_path());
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

fn profile_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("teeny_lanes_profile_{}.tsv", std::process::id()))
}

#[test]
fn test_profile_does_not_sum_overlapping_units() {
    init();
    let (device, target) = device_and_target();
    let mut lanes = compile(
        &device,
        &target,
        "left_*=a,right_*=b",
        Placement::Sequential,
    );
    for salt in 0..5 {
        run(&device, &mut lanes, &input(salt));
    }
    // Dropping a model writes the profile.
    drop(lanes);
    let text = std::fs::read_to_string(profile_path()).expect("the profile");
    let _ = std::fs::remove_file(profile_path());
    let ms = |name: &str| -> f64 {
        text.lines()
            .find_map(|line| {
                let mut cols = line.split('\t');
                let ms: f64 = cols.next()?.parse().ok()?;
                (cols.nth(1)? == name).then_some(ms)
            })
            .unwrap_or_else(|| panic!("no {name} in the profile:\n{text}"))
    };
    let total = ms("(replay) total");
    let (left, right) = (
        ms("left_linear") + ms("left_relu"),
        ms("right_linear") + ms("right_relu"),
    );
    assert!(
        total >= left.max(right),
        "a replay ({total} ms) can't be shorter than one unit's work ({left}, {right} ms)"
    );
    assert!(
        total < left + right + ms("join"),
        "the replays' total ({total} ms) sums the units' times ({left} + {right} ms)"
    );
}
