// Timing each variant of a kernel on its unit, cold, and checking it against the reference
// unit's output (teenygrad#376).
//
// The x86 backend, with fake core groups from `TEENY_X86_GROUPS` and a delay on one of them
// from `TEENY_X86_GROUP_DELAY_US` (teeny-elf's groups), both read once per process: hence a
// test binary of its own.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_tune_measure

#![cfg(all(feature = "hardware", x86_backend))]

mod testing;

use std::sync::{Mutex, MutexGuard, Once};
use std::time::Duration;

use teeny_core::device::topology::UnitId;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::model::{CompileOptions, RuntimeModel, VariantPolicy};
use teeny_runtime::tune::{Fingerprint, Rng, TuneDb, TuneOptions, Verdict, bench_words};

use crate::testing::device_and_target;

const ROWS: usize = 8;
const IN: usize = 64;
const OUT: usize = 64;

/// Units 1 and 2, `fast` and `slow`, both `x86-64-v3` on two workers; every launch on
/// `slow` sleeps 3 ms more.
/// Also serialises the tests: timings and the allocation count are per process. Each process
/// gets a kernel and plan cache of its own.
fn init() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    let guard = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        dotenv::dotenv().ok();
        // Safety: every test calls this first, and `Once` runs it before any of them reads
        // the environment.
        unsafe {
            std::env::set_var("TEENY_X86_GROUPS", "fast:2:x86-64-v3,slow:2:x86-64-v3");
            std::env::set_var("TEENY_X86_GROUP_DELAY_US", "slow:3000");
            // A cache of this process's own: nextest runs each test in a process, and the
            // plans one writes would otherwise be found by another, mid-test.
            std::env::set_var(
                "TEENYC_CACHE_DIR",
                std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
                    .join(format!("tune-measure-{}", std::process::id())),
            );
        };
    });
    guard
}

/// `x [8, 64] -> Linear 64->64`, compiled for every unit; the Linear's node.
fn model(device: &teeny_runtime::Device<'static>) -> (RuntimeModel<'static>, usize) {
    model_with(
        device,
        &CompileOptions {
            policy: VariantPolicy::All,
            ..Default::default()
        },
    )
}

/// [`model`] compiled with `options`.
fn model_with(
    device: &teeny_runtime::Device<'static>,
    options: &CompileOptions,
) -> (RuntimeModel<'static>, usize) {
    let (_, target) = device_and_target();
    let mut g = Graph::new();
    let x = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let linear = g.add_node(
        Op::Linear {
            in_features: IN,
            out_features: OUT,
            has_bias: true,
        },
        vec![x],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    let model = RuntimeModel::compile_with(
        device,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
        options,
    )
    .expect("compile");
    let node = model.graph_to_dag()[linear];
    (model, node)
}

fn quick() -> TuneOptions {
    TuneOptions {
        warmup: 1,
        min_runs: 5,
        max_runs: 15,
        budget: Duration::from_millis(500),
        ..Default::default()
    }
}

#[test]
fn test_group_delay_makes_the_slower_unit_lose() {
    let _serial = init();
    let (device, _) = device_and_target();
    let (model, node) = model(&device);
    let measured = model
        .tune_node(&device, node, &mut Rng::new(1), &quick())
        .expect("tune");
    let median = |unit| {
        measured
            .iter()
            .find(|m| m.unit == unit)
            .and_then(|m| m.timing)
            .unwrap_or_else(|| panic!("no timing on {unit}: {measured:?}"))
            .median
    };
    assert!(
        measured.iter().all(|m| m.verdict == Verdict::Valid),
        "{measured:?}"
    );
    let (fast, slow) = (median(UnitId(1)), median(UnitId(2)));
    assert!(
        slow >= fast + Duration::from_millis(2),
        "the delayed group ({slow:?}) should lose to the other ({fast:?})"
    );
}

#[test]
fn test_broken_variant_is_marked_invalid() {
    let _serial = init();
    let (device, _) = device_and_target();
    let (model, node) = model(&device);
    let options = TuneOptions {
        corrupt: Some(UnitId(1)),
        ..quick()
    };
    let measured = model
        .tune_node(&device, node, &mut Rng::new(2), &options)
        .expect("tune");
    let on = |unit| measured.iter().find(|m| m.unit == unit).unwrap();
    match &on(UnitId(1)).verdict {
        Verdict::Invalid(why) => {
            assert!(
                why.contains("unit 1") && why.contains("worst at output 0"),
                "{why}"
            );
            assert!(on(UnitId(1)).timing.is_none());
        }
        Verdict::Valid => panic!("the corrupted variant passed: {measured:?}"),
    }
    assert_eq!(on(UnitId(2)).verdict, Verdict::Valid);
}

#[test]
fn test_large_parameter_is_not_duplicated() {
    let _serial = init();
    let (device, _) = device_and_target();
    let (model, node) = model(&device);
    let units = model.variant_units(node).unwrap().len();
    assert!(units >= 3, "unit 0 and two groups: {units}");
    let before = bench_words();
    model
        .tune_node(&device, node, &mut Rng::new(3), &quick())
        .expect("tune");
    // The input, the weight and the bias, once, though three units read them.
    let once = ROWS * IN + OUT * IN + OUT;
    let allocated = bench_words() - before;
    assert!(
        allocated >= once && allocated < 2 * once,
        "{allocated} words for {units} units; one copy is {once}"
    );
}

#[test]
fn test_second_tune_skips_a_key_already_present() {
    let _serial = init();
    let (device, _) = device_and_target();
    let (model, _) = model(&device);
    let dir = std::env::temp_dir().join(format!("teeny-tune-db-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let fingerprint = Fingerprint::of(&device).expect("fingerprint");
    let mut db = TuneDb::open(&dir, &fingerprint).expect("open");
    let first = model
        .tune_into(&device, &mut db, &mut Rng::new(4), &quick())
        .expect("first tune");
    assert!(first.tuned >= 1 && first.written >= 3, "{first:?}");
    // A fresh process's view: what's on disk, not what the first DB remembered.
    let mut again = TuneDb::open(&dir, &fingerprint).expect("reopen");
    assert_eq!(again.records().count(), first.written);
    let second = model
        .tune_into(&device, &mut again, &mut Rng::new(5), &quick())
        .expect("second tune");
    assert_eq!((second.tuned, second.written), (0, 0), "{second:?}");
    assert_eq!(second.skipped, first.tuned + first.skipped);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_heft_plan_avoids_the_delayed_unit() {
    use teeny_runtime::place::PlanBody;
    let _serial = init();
    let (device, _) = device_and_target();
    let (model, node) = model(&device);
    let dir = std::env::temp_dir().join(format!("teeny-heft-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut db = TuneDb::open(&dir, &Fingerprint::of(&device).expect("fingerprint")).expect("db");
    model
        .tune_into(&device, &mut db, &mut Rng::new(6), &quick())
        .expect("tune");
    let (_, plan) = model
        .plan_heft(&device, &db, "rows=8", 20_000.0)
        .expect("plan");
    let PlanBody::Placed { nodes, expected_ns } = &plan.body else {
        panic!("not a placed plan: {plan:?}");
    };
    let linear = nodes
        .iter()
        .find(|n| n.node == node)
        .expect("the Linear is placed");
    assert_ne!(linear.unit, "slow", "{plan:?}");
    assert!(*expected_ns > 0);
    let cache = teeny_runtime::tune::cache_dir();
    plan.check_binaries(|b| teeny_runtime::model::plan_binary_present(&cache, b))
        .expect("the plan's binaries are in the kernel cache");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_budget_miss_writes_no_plan_and_keeps_keys() {
    use teeny_runtime::place::{Decision, KeepOptions};
    let _serial = init();
    let (device, _) = device_and_target();
    let (mut model, _) = model(&device);
    let dir = std::env::temp_dir().join(format!("teeny-keep-budget-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let fingerprint = Fingerprint::of(&device).expect("fingerprint");
    let mut db = TuneDb::open(&dir, &fingerprint).expect("db");
    let tuned = model
        .tune_into(&device, &mut db, &mut Rng::new(7), &quick())
        .expect("tune");
    let keep = KeepOptions {
        rounds: 2,
        budget: Duration::ZERO,
    };
    let (decision, path) = model
        .plan_auto(&device, &db, "rows=8", &dir, &keep, 20_000.0)
        .expect("plan_auto");
    assert!(
        matches!(decision, Decision::NoPlan(ref why) if why.contains("budget")),
        "{decision:?}"
    );
    assert_eq!(path, None);
    assert!(!dir.join("plans").exists(), "no plan was written");
    let again = TuneDb::open(&dir, &fingerprint).expect("reopen");
    assert_eq!(again.records().count(), tuned.written);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_kept_plan_is_written_and_avoids_the_delayed_unit() {
    use teeny_runtime::place::{Decision, KeepOptions, Plan, PlanBody};
    let _serial = init();
    let (device, _) = device_and_target();
    let (mut model, node) = model(&device);
    let dir = std::env::temp_dir().join(format!("teeny-keep-write-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut db = TuneDb::open(&dir, &Fingerprint::of(&device).expect("fingerprint")).expect("db");
    model
        .tune_into(&device, &mut db, &mut Rng::new(8), &quick())
        .expect("tune");
    let keep = KeepOptions {
        rounds: 2,
        budget: Duration::from_secs(30),
    };
    let (decision, path) = model
        .plan_auto(&device, &db, "rows=8", &dir, &keep, 20_000.0)
        .expect("plan_auto");
    let path = path.unwrap_or_else(|| panic!("no plan written: {decision:?}"));
    assert!(path.exists());
    let units: Vec<String> = {
        use teeny_core::device::Device as _;
        device
            .units()
            .unwrap()
            .into_iter()
            .map(|u| u.name)
            .collect()
    };
    let plan = Plan::read(&dir, &model.graph_identity(&units).hash(), "rows=8")
        .expect("read")
        .expect("the plan is there");
    match (&decision, &plan.body) {
        (Decision::Placed { .. }, PlanBody::Placed { nodes, .. }) => {
            let linear = nodes.iter().find(|n| n.node == node).expect("placed");
            assert_ne!(linear.unit, "slow", "{plan:?}");
        }
        (Decision::Sequential { .. }, PlanBody::Sequential) => {}
        other => panic!("the plan doesn't match the decision: {other:?}"),
    }
    // The model runs as before.
    assert_eq!(model.node_unit(node), Some(UnitId::WHOLE_DEVICE));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The units' names, unit 0 first.
fn unit_names(device: &teeny_runtime::Device<'static>) -> Vec<String> {
    use teeny_core::device::Device as _;
    device
        .units()
        .unwrap()
        .into_iter()
        .map(|u| u.name)
        .collect()
}

/// Compiles the model for `TEENY_PLACEMENT=auto` with `pins`, and removes any plan an
/// earlier run left for it.
fn auto_model(
    device: &teeny_runtime::Device<'static>,
    pins: &str,
) -> (RuntimeModel<'static>, usize) {
    use teeny_runtime::model::{Pins, Placement};
    let (model, node) = model_with(
        device,
        &CompileOptions {
            policy: VariantPolicy::All,
            pins: Pins::parse(pins).unwrap(),
            placement: Placement::Auto,
            ..Default::default()
        },
    );
    let path = teeny_runtime::place::Plan::path(
        &teeny_runtime::tune::cache_dir(),
        &model.graph_identity(&unit_names(device)).hash(),
        &format!("rows={ROWS}"),
    );
    let _ = std::fs::remove_file(path);
    (model, node)
}

#[test]
fn test_second_load_does_not_tune() {
    use teeny_runtime::model::auto_tunes;
    let _serial = init();
    let (device, _) = device_and_target();
    let x = vec![0.5f32; ROWS * IN];
    let (mut first, node) = auto_model(&device, "");
    let tunes = auto_tunes();
    let want = first.run(&device, &[&x], &[node]).expect("first run");
    assert_eq!(auto_tunes(), tunes + 1, "the first load tunes");
    let placed_on = first.node_unit(node);
    // A second load of the same graph: the plan is on disk now.
    let (mut second, node) = model_with(
        &device,
        &CompileOptions {
            policy: VariantPolicy::All,
            placement: teeny_runtime::model::Placement::Auto,
            ..Default::default()
        },
    );
    let got = second.run(&device, &[&x], &[node]).expect("second run");
    assert_eq!(auto_tunes(), tunes + 1, "the second load found the plan");
    assert_eq!(second.node_unit(node), placed_on);
    assert_eq!(got, want);
}

#[test]
fn test_pinned_plan_does_not_load_unpinned() {
    use teeny_runtime::model::auto_tunes;
    let _serial = init();
    let (device, _) = device_and_target();
    let x = vec![0.25f32; ROWS * IN];
    let (mut pinned, node) = auto_model(&device, "*=fast");
    let (mut unpinned, _) = auto_model(&device, "");
    let units = unit_names(&device);
    assert_ne!(
        pinned.graph_identity(&units).hash(),
        unpinned.graph_identity(&units).hash()
    );
    let tunes = auto_tunes();
    pinned.run(&device, &[&x], &[node]).expect("pinned run");
    assert_eq!(pinned.node_unit(node), Some(UnitId(1)), "the pin holds");
    assert_eq!(auto_tunes(), tunes + 1);
    // The pinned plan is on disk; the unpinned model doesn't take it, and tunes its own.
    unpinned.run(&device, &[&x], &[node]).expect("unpinned run");
    assert_eq!(
        auto_tunes(),
        tunes + 2,
        "the unpinned load tuned for its own plan"
    );
}
