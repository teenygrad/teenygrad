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
/// Also serialises the tests: timings and the allocation count are per process.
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
        };
    });
    guard
}

/// `x [8, 64] -> Linear 64->64`, compiled for every unit; the Linear's node.
fn model(device: &teeny_runtime::Device<'static>) -> (RuntimeModel<'static>, usize) {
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
        &CompileOptions {
            policy: VariantPolicy::All,
            ..Default::default()
        },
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
