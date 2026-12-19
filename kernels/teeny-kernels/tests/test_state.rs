// State kept from run to run, such as a KV cache (teenygrad#513): a model reads a state
// buffer where it is, and `run_updating` writes the run's new rows into it, with the
// `kv_write` kernel in a GPU's memory and a memory copy in the host's.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_state

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

mod testing;

use crate::testing::device_and_target;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::memory::MemoryLimits;
use teeny_runtime::model::{CompileOptions, Feed, Placement, RuntimeModel};
use teeny_runtime::state::{StateBuffer, StateUpdate};

/// New rows a run, rows the state holds, and a row's width: several blocks of the kernel
/// that writes them, and not a whole number of them.
const ROWS: usize = 3;
const CAPACITY: usize = 16;
const WIDTH: usize = 700;

fn vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + salt) % 251) as f32 * 0.0625 - 4.0)
        .collect()
}

/// The model, and the DAG indices of `k_new`, `v_new` and `seen`.
struct Step<'a> {
    model: RuntimeModel<'a>,
    k: usize,
    v: usize,
    seen: usize,
}

/// `k_new = relu(x)`, `v_new = x + x`, and `seen = k_cache + v_cache` over the whole state.
fn step<'a>(
    device: &teeny_runtime::Device<'a>,
    target: &teeny_runtime::Target,
    placement: Placement,
    memory: MemoryLimits,
) -> anyhow::Result<Step<'a>> {
    let mut g = Graph::new();
    let rows = vec![Some(ROWS), Some(WIDTH)];
    let state = vec![Some(CAPACITY), Some(WIDTH)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, rows.clone());
    let kc = g.add_node(Op::Input, vec![], DtypeRepr::F32, state.clone());
    let vc = g.add_node(Op::Input, vec![], DtypeRepr::F32, state.clone());
    let k = g.add_node(Op::Relu, vec![x], DtypeRepr::F32, rows.clone());
    let v = g.add_node(Op::Add, vec![x, x], DtypeRepr::F32, rows);
    let seen = g.add_node(Op::Add, vec![kc, vc], DtypeRepr::F32, state);
    let model = RuntimeModel::compile_with(
        device,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        target,
        ROWS,
        false,
        &CompileOptions {
            placement,
            memory,
            states: [kc, vc].into(),
            ..CompileOptions::default()
        },
    )?;
    let dag = |n: usize| model.graph_to_dag()[n];
    let (k, v, seen) = (dag(k), dag(v), dag(seen));
    Ok(Step { model, k, v, seen })
}

fn read(state: &StateBuffer<'_>) -> Vec<f32> {
    let mut out = vec![0.0; state.words()];
    state.read(0, &mut out).unwrap();
    out
}

/// Two steps and then a step over an earlier row, as a truncated cache is: each reads the
/// state as the last left it, and changes only its own rows.
fn check(placement: Placement) {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let mut s = step(&device, &target, placement, MemoryLimits::default()).unwrap();
    let words = CAPACITY * WIDTH;
    let kc = s.model.alloc_state(&device, words).unwrap();
    let vc = s.model.alloc_state(&device, words).unwrap();
    assert_eq!(kc.domain(), s.model.memory_domain());
    let (mut want_k, mut want_v) = (vec![0.0; words], vec![0.0; words]);
    for (salt, row) in [(1, 0), (2, ROWS), (3, 1), (4, CAPACITY - ROWS)] {
        let x = vals(ROWS * WIDTH, salt);
        let update = StateUpdate {
            rows: [s.k, s.v],
            into: [&kc, &vc],
        };
        let feeds = [Feed::Copy(&x), Feed::State(&kc), Feed::State(&vc)];
        let got = s
            .model
            .run_updating(&device, &feeds, &[s.seen], &[update], row)
            .unwrap();
        let before: Vec<f32> = want_k.iter().zip(&want_v).map(|(a, b)| a + b).collect();
        assert_eq!(got.len(), 1);
        assert!(
            got[0] == before,
            "row {row}: the state read isn't the last step's"
        );
        assert_eq!(
            s.model.copied_input_words(),
            x.len(),
            "the state was copied"
        );
        for (i, x) in x.iter().enumerate() {
            want_k[row * WIDTH + i] = x.max(0.0);
            want_v[row * WIDTH + i] = x + x;
        }
        assert!(read(&kc) == want_k, "row {row}: the first buffer differs");
        assert!(read(&vc) == want_v, "row {row}: the second buffer differs");
    }
}

#[test]
fn test_run_updating_writes_each_steps_rows() {
    check(Placement::Off);
}

#[test]
fn test_run_updating_writes_each_steps_rows_in_a_schedule() {
    check(Placement::Sequential);
}

/// State in host memory works with a model on any device: a GPU is sent a copy, and the new
/// rows come back.
#[test]
fn test_state_in_host_memory_updates_from_any_device() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    for placement in [Placement::Off, Placement::Sequential] {
        let mut s = step(&device, &target, placement, MemoryLimits::default()).unwrap();
        let words = CAPACITY * WIDTH;
        let host = || StateBuffer::on_host(words, &MemoryLimits::default()).unwrap();
        let (kc, vc) = (host(), host());
        let x = vals(ROWS * WIDTH, 5);
        for row in [0, 4] {
            let update = StateUpdate {
                rows: [s.k, s.v],
                into: [&kc, &vc],
            };
            let before: Vec<f32> = read(&kc)
                .iter()
                .zip(read(&vc))
                .map(|(a, b)| a + b)
                .collect();
            let feeds = [Feed::Copy(&x), Feed::State(&kc), Feed::State(&vc)];
            let got = s
                .model
                .run_updating(&device, &feeds, &[s.seen], &[update], row)
                .unwrap();
            assert!(got[0] == before, "row {row}");
            let at = row * WIDTH;
            let k: Vec<f32> = x.iter().map(|x| x.max(0.0)).collect();
            assert!(read(&kc)[at..at + x.len()] == k, "row {row}");
        }
    }
}

#[test]
fn test_an_update_past_the_state_is_refused_before_running() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let mut s = step(&device, &target, Placement::Off, MemoryLimits::default()).unwrap();
    let words = CAPACITY * WIDTH;
    let kc = s.model.alloc_state(&device, words).unwrap();
    let vc = s.model.alloc_state(&device, words).unwrap();
    let x = vals(ROWS * WIDTH, 6);
    let update = StateUpdate {
        rows: [s.k, s.v],
        into: [&kc, &vc],
    };
    let feeds = [Feed::Copy(&x), Feed::State(&kc), Feed::State(&vc)];
    let err = s
        .model
        .run_updating(&device, &feeds, &[s.seen], &[update], CAPACITY - 1)
        .unwrap_err();
    assert!(format!("{err:#}").contains("past the end"), "{err:#}");
    assert!(read(&kc).iter().all(|&w| w == 0.0), "nothing was written");
}

/// A model holds no buffer for its state inputs, and allocating state stops at the limit.
#[test]
fn test_state_counts_against_the_devices_memory_limit() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let s = step(&device, &target, Placement::Off, MemoryLimits::default()).unwrap();
    let words = CAPACITY * WIDTH;
    assert_eq!(s.model.memory_bytes(), (ROWS * WIDTH * 4) as u64);
    let domain = s.model.memory_domain().to_string();
    drop(s);

    // Other tests of this process hold memory in the same domain, so the limit only has to
    // be one that a huge state exceeds.
    let limits = MemoryLimits::parse(&format!("{domain}:4GiB")).unwrap();
    let s = step(&device, &target, Placement::Off, limits).unwrap();
    s.model.alloc_state(&device, words).unwrap();
    let err = s.model.alloc_state(&device, 1 << 30).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("state") && msg.contains("4.00 GiB"), "{msg}");
}

/// One schedule serves several states in turn, as a layer run several times a token with a
/// cache each does: every replay reads the state it is fed, not the one before.
#[test]
fn test_one_schedule_reads_whichever_state_it_is_fed() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let limits = MemoryLimits::default();
    let mut s = step(&device, &target, Placement::Sequential, limits).unwrap();
    let words = CAPACITY * WIDTH;
    let mut states = Vec::new();
    for _ in 0..3 {
        let alloc = || s.model.alloc_state(&device, words).unwrap();
        states.push(([alloc(), alloc()], vec![0.0f32; words]));
    }
    for row in [0, ROWS] {
        for (i, ([kc, vc], want)) in states.iter_mut().enumerate() {
            let x = vals(ROWS * WIDTH, 10 * row + i);
            let update = StateUpdate {
                rows: [s.k, s.v],
                into: [&*kc, &*vc],
            };
            let feeds = [Feed::Copy(&x), Feed::State(kc), Feed::State(vc)];
            let got = s
                .model
                .run_updating(&device, &feeds, &[s.seen], &[update], row)
                .unwrap();
            assert!(got[0] == *want, "state {i}, row {row}");
            for (j, x) in x.iter().enumerate() {
                want[row * WIDTH + j] = x.max(0.0) + (x + x);
            }
        }
    }
}
