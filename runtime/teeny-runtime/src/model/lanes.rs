/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! A schedule on several units at once (teenygrad#372).
//!
//! A schedule holding nodes pinned to different units ([`super::Pins`]) is split into one
//! step list per unit, a *lane*. Each lane runs on a thread of its own (the first on the
//! caller's), launching its nodes on its unit, so the units work at the same time. Where a
//! node reads the output of a node on another unit, the producer's lane signals an event
//! once its steps are done and the consumer's lane waits for it first.
//!
//! Each event is a counter that starts at 0. A replay takes the next epoch, starting at 1;
//! a signal raises its counter to the epoch, and a wait lasts until the counter reaches
//! it. A launch that fails, or a lane that panics, raises a failure flag: every other lane
//! stops at its next step, a waiting one included, and the replay returns the first
//! failure.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use teeny_core::device::Device as _;
use teeny_core::device::topology::UnitId;

use super::{Device, PackedArgs, PackedKernel, Step};
use teeny_core::device::backend::Backend;
use teeny_core::device::program::Program as _;

/// When a launch ran on its unit, measured on the thread that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitTiming {
    /// The unit it ran on.
    pub unit: UnitId,
    /// Its node.
    pub node: usize,
    /// When the launch was issued.
    pub start: Instant,
    /// When it had finished.
    pub end: Instant,
}

/// One unit's steps.
pub(super) struct Lane<'a, B: Backend> {
    pub(super) unit: UnitId,
    pub(super) steps: Vec<Step<'a, B>>,
}

/// A schedule split by unit, and the events between its lanes.
pub(super) struct Lanes<'a, B: Backend> {
    pub(super) lanes: Vec<Lane<'a, B>>,
    counters: Vec<AtomicU64>,
    epoch: AtomicU64,
    timings: Mutex<Vec<UnitTiming>>,
}

/// Hands a lane's thread what it reads. Safety: it is only read while the lanes run, and
/// the raw pointers in the steps are the schedule's own buffers, which outlive the scope
/// the threads run in. The CPU devices launch from several threads at once, each unit on
/// its own group's workers.
struct Shared<T>(T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

/// What every lane of one replay reads.
struct Replay<'r, 'a: 'r, B: Backend> {
    device: &'r Device<'a, B>,
    repacked: &'r HashMap<(usize, usize), PackedArgs>,
    failed: &'r AtomicBool,
    names: &'r HashMap<usize, String>,
    epoch: u64,
}

/// How a lane ended.
enum End {
    Done(Vec<UnitTiming>),
    /// Another lane failed first.
    Stopped,
    Failed(anyhow::Error),
}

impl<'a, B: Backend> Lanes<'a, B> {
    /// Splits `nodes`, each node's steps in a topological order with the unit it runs on,
    /// into lanes, unit 0's first: a signal after each node that another unit reads, and a
    /// wait before a lane's first reader of it. `parents` are every node's inputs.
    pub(super) fn partition(
        nodes: Vec<(usize, UnitId, Vec<Step<'a, B>>)>,
        parents: &[Vec<usize>],
    ) -> Self {
        let unit_of: HashMap<usize, UnitId> = nodes.iter().map(|(n, u, _)| (*n, *u)).collect();
        let mut event_of: BTreeMap<usize, usize> = BTreeMap::new();
        for (node, unit, _) in &nodes {
            for parent in &parents[*node] {
                if unit_of.get(parent).is_some_and(|u| u != unit) {
                    let next = event_of.len();
                    event_of.entry(*parent).or_insert(next);
                }
            }
        }
        let mut units: Vec<UnitId> = unit_of.values().copied().collect();
        units.sort_unstable();
        units.dedup();
        let lane_of: HashMap<UnitId, usize> =
            units.iter().enumerate().map(|(i, u)| (*u, i)).collect();
        let mut lanes: Vec<Lane<'a, B>> = units
            .iter()
            .map(|&unit| Lane {
                unit,
                steps: Vec::new(),
            })
            .collect();
        let mut waited: Vec<HashSet<usize>> = vec![HashSet::new(); lanes.len()];
        for (node, unit, steps) in nodes {
            let lane = lane_of[&unit];
            for parent in &parents[node] {
                if unit_of.get(parent).is_some_and(|u| *u != unit) {
                    let event = event_of[parent];
                    if waited[lane].insert(event) {
                        lanes[lane].steps.push(Step::Wait { event });
                    }
                }
            }
            lanes[lane].steps.extend(steps);
            if let Some(&event) = event_of.get(&node) {
                lanes[lane].steps.push(Step::Signal { event });
            }
        }
        // Every wait has a signal in another lane, or the lane would wait forever.
        #[cfg(debug_assertions)]
        for (l, lane) in lanes.iter().enumerate() {
            for step in &lane.steps {
                if let Step::Wait { event } = step {
                    let signalled = lanes.iter().enumerate().any(|(k, other)| {
                        k != l
                            && other
                                .steps
                                .iter()
                                .any(|s| matches!(s, Step::Signal { event: e } if e == event))
                    });
                    assert!(
                        signalled,
                        "lane {l} waits for event {event}, which no lane signals"
                    );
                }
            }
        }
        Self {
            lanes,
            counters: (0..event_of.len()).map(|_| AtomicU64::new(0)).collect(),
            epoch: AtomicU64::new(0),
            timings: Mutex::new(Vec::new()),
        }
    }

    /// The events between lanes.
    pub(super) fn events(&self) -> usize {
        self.counters.len()
    }

    /// When each launch of the last replay ran, lane by lane.
    pub(super) fn timings(&self) -> Vec<UnitTiming> {
        self.timings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Runs every lane at once, and waits for them all. `repacked` holds, by lane and step,
    /// the arguments of the launches whose per-step arguments were packed again for this
    /// replay. `names` names a node for an error.
    pub(super) fn run(
        &self,
        device: &Device<'a, B>,
        repacked: &HashMap<(usize, usize), PackedArgs>,
        names: &HashMap<usize, String>,
    ) -> Result<()> {
        let failed = AtomicBool::new(false);
        let replay = Replay {
            device,
            repacked,
            failed: &failed,
            names,
            epoch: self.epoch.fetch_add(1, Ordering::SeqCst) + 1,
        };
        // The closures take these whole: a closure captures only the fields it names.
        let shared = Shared(&replay);
        let shared = &shared;
        let this = Shared(self);
        let this = &this;
        let ends: Vec<End> = std::thread::scope(|scope| {
            let handles: Vec<_> = (1..self.lanes.len())
                .map(|index| {
                    scope.spawn(move || {
                        let (this, replay) = (this, shared);
                        this.0.lane(index, replay.0)
                    })
                })
                .collect();
            let mut ends = vec![self.lane(0, &replay)];
            ends.extend(handles.into_iter().map(|h| {
                h.join()
                    .unwrap_or_else(|_| End::Failed(anyhow!("a unit's thread panicked")))
            }));
            ends
        });
        let mut timings = Vec::new();
        let mut failure = None;
        for end in ends {
            match end {
                End::Done(t) => timings.extend(t),
                End::Stopped => {}
                End::Failed(e) => {
                    failure.get_or_insert(e);
                }
            }
        }
        if let Some(e) = failure {
            return Err(e);
        }
        *self
            .timings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = timings;
        Ok(())
    }

    /// Runs lane `index`, catching a panic, and raising the failure flag if it fails.
    fn lane(&self, index: usize, replay: &Replay<'_, 'a, B>) -> End {
        let lane = &self.lanes[index];
        let end = match catch_unwind(AssertUnwindSafe(|| self.walk(index, replay))) {
            Ok(Ok(Some(timings))) => End::Done(timings),
            Ok(Ok(None)) => End::Stopped,
            Ok(Err(e)) => End::Failed(e),
            Err(_) => End::Failed(anyhow!("the thread running {} panicked", lane.unit)),
        };
        if matches!(end, End::Failed(_)) {
            replay.failed.store(true, Ordering::SeqCst);
        }
        end
    }

    /// Issues lane `index`'s steps in order: `None` if it stopped because another failed.
    fn walk(&self, index: usize, replay: &Replay<'_, 'a, B>) -> Result<Option<Vec<UnitTiming>>> {
        let lane = &self.lanes[index];
        let device = replay.device;
        let mut timings = Vec::new();
        for (i, step) in lane.steps.iter().enumerate() {
            if replay.failed.load(Ordering::Relaxed) {
                return Ok(None);
            }
            match step {
                Step::Zero { dst, bytes } => {
                    // Safety: `dst` is `bytes` of the schedule's own host memory.
                    unsafe { std::ptr::write_bytes(dst.cast::<u8>(), 0, *bytes) }
                }
                Step::Copy2d {
                    src,
                    src_pitch,
                    dst,
                    dst_pitch,
                    width,
                    height,
                } => {
                    for row in 0..*height {
                        // Safety: both are the schedule's host buffers, `height` rows of
                        // their pitches, and distinct.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.cast::<u8>().add(row * src_pitch),
                                dst.cast::<u8>().add(row * dst_pitch),
                                *width,
                            )
                        }
                    }
                }
                Step::Launch {
                    what,
                    node,
                    program,
                    launch,
                    scratch,
                    ..
                } => {
                    let name = replay.names.get(node).map_or("unnamed", String::as_str);
                    if !scratch.is_null() {
                        bail!(
                            "node {node} ({name}) needs kernel scratch, which a schedule on \
                             several units doesn't give yet"
                        );
                    }
                    let args = replay
                        .repacked
                        .get(&(index, i))
                        .cloned()
                        .unwrap_or_else(|| launch.args.clone());
                    let cfg = program.launch_config(launch.grid);
                    let start = Instant::now();
                    let launched = if lane.unit == UnitId::WHOLE_DEVICE {
                        device.launch::<PackedKernel>(program, &cfg, args)
                    } else {
                        device
                            .launch_on::<PackedKernel>(lane.unit, program, &cfg, args, &[])
                            .and_then(|event| device.synchronize(&event))
                    };
                    launched.map_err(|e| {
                        anyhow!(
                            "{what} launch {} failed at node {node} ({name}, grid={:?}) on {}: \
                             {e:#}",
                            launch.index,
                            launch.grid,
                            lane.unit
                        )
                    })?;
                    timings.push(UnitTiming {
                        unit: lane.unit,
                        node: *node,
                        start,
                        end: Instant::now(),
                    });
                }
                Step::Wait { event } => {
                    let counter = &self.counters[*event];
                    let mut spins = 0u32;
                    while counter.load(Ordering::Acquire) < replay.epoch {
                        if replay.failed.load(Ordering::Relaxed) {
                            return Ok(None);
                        }
                        spins = spins.saturating_add(1);
                        if spins < 64 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                }
                Step::Signal { event } => {
                    self.counters[*event].fetch_max(replay.epoch, Ordering::Release);
                }
                #[cfg(feature = "training")]
                Step::Add { .. } => bail!("a forward schedule holds a gradient Add"),
            }
        }
        Ok(Some(timings))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero(bytes: usize) -> Step<'static, crate::Backend> {
        Step::Zero {
            dst: core::ptr::null_mut(),
            bytes,
        }
    }

    /// A diamond and a second reader: `x -> a (unit 1), b (unit 2) -> d (unit 0)`, then
    /// `e (unit 0)` reading `d` and `a`.
    #[test]
    fn test_partition_signals_each_cross_unit_edge_once() {
        let (a, b, d) = (UnitId(1), UnitId(2), UnitId::WHOLE_DEVICE);
        let parents = vec![vec![], vec![0], vec![0], vec![1, 2], vec![3, 1]];
        let lanes = Lanes::partition(
            vec![
                (1, a, vec![zero(1)]),
                (2, b, vec![zero(2)]),
                (3, d, vec![zero(3)]),
                (4, d, vec![zero(4)]),
            ],
            &parents,
        );
        assert_eq!(lanes.events(), 2);
        let units: Vec<UnitId> = lanes.lanes.iter().map(|l| l.unit).collect();
        assert_eq!(units, [d, a, b]);
        let shape = |lane: &Lane<'_, crate::Backend>| -> Vec<String> {
            lane.steps
                .iter()
                .map(|s| match s {
                    Step::Zero { bytes, .. } => format!("z{bytes}"),
                    Step::Wait { event } => format!("w{event}"),
                    Step::Signal { event } => format!("s{event}"),
                    _ => "?".to_string(),
                })
                .collect()
        };
        // Node 4 reads node 1 again: its lane already waited for it.
        assert_eq!(shape(&lanes.lanes[0]), ["w0", "w1", "z3", "z4"]);
        assert_eq!(shape(&lanes.lanes[1]), ["z1", "s0"]);
        assert_eq!(shape(&lanes.lanes[2]), ["z2", "s1"]);
    }
}

#[cfg(all(test, feature = "training", not(feature = "cuda")))]
mod failure_tests {
    use super::*;

    /// Lane 1 fails before it signals the event lane 0 waits for: lane 0 must stop rather
    /// than wait forever, and the replay return lane 1's error. The next replay fails the
    /// same way, its own epoch unaffected by the last.
    #[test]
    fn test_failed_lead_wakes_the_other() {
        let device = crate::open().expect("opening the device");
        let null = core::ptr::null_mut();
        let lanes = Lanes::<'_, crate::Backend> {
            lanes: vec![
                Lane {
                    unit: UnitId::WHOLE_DEVICE,
                    steps: vec![Step::Wait { event: 0 }],
                },
                Lane {
                    unit: UnitId(1),
                    steps: vec![
                        Step::Add {
                            dst: null,
                            src: null,
                            words: 0,
                        },
                        Step::Signal { event: 0 },
                    ],
                },
            ],
            counters: vec![AtomicU64::new(0)],
            epoch: AtomicU64::new(0),
            timings: Mutex::new(Vec::new()),
        };
        for _ in 0..2 {
            let err = lanes
                .run(&device, &HashMap::new(), &HashMap::new())
                .expect_err("lane 1 fails")
                .to_string();
            assert!(err.contains("gradient Add"), "{err}");
        }
        assert_eq!(lanes.counters[0].load(Ordering::SeqCst), 0);
    }
}
