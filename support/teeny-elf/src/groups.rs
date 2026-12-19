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

//! Core groups: sets of cores that each run kernels on their own pool of threads.
//!
//! A machine's cores can differ: the SpacemiT K3 has X100 cores with 256-bit vectors and A100
//! cores with 1024-bit vectors, and a kernel compiled for one gives wrong results on the other.
//! A [`CoreGroup`] names one such set and the capability its kernels are compiled for. Each
//! group runs its jobs on a pool of dedicated workers, and has one lead thread, which is not a
//! worker, that hands jobs to them: a thread driving several groups, or one that must stay off
//! a group's cores, waits for the lead rather than taking a share of the job.
//!
//! [`groups`] is the process's registry, configured once from the environment:
//!
//! - `<prefix>_GROUPS=name:workers[:capability],...` picks the groups and their worker counts,
//!   where `<prefix>` is [`CpuArch::ENV_PREFIX`]. Which names are valid is up to the
//!   architecture ([`CpuArch::group`]). A group without a capability runs kernels compiled for
//!   the process's target. Unset, the groups are [`CpuArch::core_groups`]: by default one group
//!   of every core.
//! - `<prefix>_GROUP_DELAY_US=name:micros,...` makes every job on a group take at least that
//!   much longer: a deterministic slowdown for testing what chooses between groups.
//! - `<prefix>_SPIN_US` is how long an idle thread spins before sleeping, as for the launcher.
//!
//! A group's threads start on its first use, so a process that never asks for a group starts
//! none. Kernel launches that name no group still run on the launcher's own pool, where the
//! launching thread takes a share, exactly as before groups existed.

use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::CpuArch;
use crate::spin_pool::SpinPool;

/// A set of cores whose threads run kernels compiled for one capability.
#[derive(Debug, Clone)]
pub struct CoreGroup {
    /// The group's name in configuration and messages, such as `x100`.
    pub name: String,
    /// The capability the group's kernels are compiled for, as the architecture's
    /// [`CpuArch::Capability`] spells it; `None` for the process's target.
    pub capability: Option<String>,
    /// How many worker threads the group runs its jobs on. Its lead thread is one more.
    pub workers: usize,
    /// How each of the group's threads gets onto its cores. Every worker and the lead enter
    /// once, first; an error stops the group from starting.
    pub placement: Placement,
}

impl CoreGroup {
    /// One group, `all`, of every core this process may use, running kernels compiled for the
    /// process's target: [`CpuArch::core_groups`]'s default.
    pub fn all_cores() -> Self {
        Self {
            name: "all".to_string(),
            capability: None,
            workers: std::thread::available_parallelism().map_or(1, Into::into),
            placement: Placement::Anywhere,
        }
    }
}

/// How a core group's threads get onto its cores.
#[derive(Clone)]
pub enum Placement {
    /// They stay wherever the thread that started the group may run.
    Anywhere,
    /// They are limited to these CPUs with `sched_setaffinity`.
    Affinity(Vec<usize>),
    /// A mechanism of the chip's own, such as SpacemiT's `/proc/set_ai_thread`, run on the
    /// thread to be moved.
    Custom(Arc<dyn Fn() -> Result<(), String> + Send + Sync>),
}

impl Placement {
    /// Moves the calling thread as this placement says.
    pub fn enter(&self) -> Result<(), String> {
        match self {
            Self::Anywhere => Ok(()),
            Self::Affinity(cpus) => crate::affinity::set(cpus),
            Self::Custom(enter) => enter(),
        }
    }
}

impl std::fmt::Debug for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Anywhere => f.write_str("Anywhere"),
            Self::Affinity(cpus) => f.debug_tuple("Affinity").field(cpus).finish(),
            Self::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

/// One entry of `<prefix>_GROUPS`: `name:workers[:capability]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupSpec {
    /// The group's name.
    pub name: String,
    /// Its worker count, at least one.
    pub workers: usize,
    /// The capability its kernels are compiled for, if not the process's target.
    pub capability: Option<String>,
}

/// Parses `var`'s value `value`, a comma-separated list of `name:workers[:capability]`.
pub fn parse_group_specs(var: &str, value: &str) -> Result<Vec<GroupSpec>, String> {
    let mut specs: Vec<GroupSpec> = Vec::new();
    for entry in value.split(',').map(str::trim) {
        let bad = |why: &str| {
            format!(
                "{var}={value}: `{entry}` {why}; each group is `name:workers` or \
                 `name:workers:capability`, as in `a:2,b:2:x86-64-v3`"
            )
        };
        let mut parts = entry.split(':').map(str::trim);
        let name = parts.next().unwrap_or_default();
        if name.is_empty() {
            return Err(bad("has no group name"));
        }
        let Some(workers) = parts.next() else {
            return Err(bad("has no worker count"));
        };
        let workers: usize = workers.parse().map_err(|_| {
            bad(&format!(
                "has `{workers}` for its worker count, not a number"
            ))
        })?;
        if workers == 0 {
            return Err(bad("has no workers; a group needs at least one"));
        }
        let capability = match parts.next() {
            Some("") => return Err(bad("has an empty capability")),
            Some(c) => Some(c.to_string()),
            None => None,
        };
        if parts.next().is_some() {
            return Err(bad("has more than three fields"));
        }
        if specs.iter().any(|s| s.name == name) {
            return Err(bad("names a group already listed"));
        }
        specs.push(GroupSpec {
            name: name.to_string(),
            workers,
            capability,
        });
    }
    Ok(specs)
}

/// The groups `groups` (a `<prefix>_GROUPS` value, or `None` for [`CpuArch::core_groups`]) and
/// the per-group delays `delays` (a `<prefix>_GROUP_DELAY_US` value) configure for `A`.
///
/// Every capability is checked by parsing it as `A`'s [`CpuArch::Capability`].
pub fn configure<A: CpuArch>(
    groups: Option<&str>,
    delays: Option<&str>,
) -> Result<Vec<(CoreGroup, Duration)>, String> {
    let groups_var = format!("{}_GROUPS", A::ENV_PREFIX);
    let configured = match groups {
        None => A::core_groups(),
        Some(value) => parse_group_specs(&groups_var, value)?
            .into_iter()
            .map(|spec| {
                let mut group = A::group(&spec.name).map_err(|e| format!("{groups_var}: {e}"))?;
                group.workers = spec.workers;
                if spec.capability.is_some() {
                    group.capability = spec.capability;
                }
                Ok(group)
            })
            .collect::<Result<Vec<_>, String>>()?,
    };
    for group in &configured {
        if let Some(capability) = &group.capability {
            capability.parse::<A::Capability>().map_err(|e| {
                format!(
                    "{groups_var}: group `{}` names capability `{capability}`, which {} \
                     does not know: {e}",
                    group.name,
                    A::NAME
                )
            })?;
        }
    }

    let delay_var = format!("{}_GROUP_DELAY_US", A::ENV_PREFIX);
    let mut delay = vec![Duration::ZERO; configured.len()];
    for entry in delays.into_iter().flat_map(|v| v.split(',')).map(str::trim) {
        let bad = |why: String| {
            format!(
                "{delay_var}={}: `{entry}` {why}; each entry is `group:microseconds`",
                delays.unwrap_or_default()
            )
        };
        let Some((name, micros)) = entry.split_once(':') else {
            return Err(bad("has no `:`".to_string()));
        };
        let micros: u64 = micros
            .trim()
            .parse()
            .map_err(|_| bad(format!("has `{micros}` microseconds, not a number")))?;
        let Some(i) = configured.iter().position(|g| g.name == name.trim()) else {
            let names: Vec<&str> = configured.iter().map(|g| g.name.as_str()).collect();
            return Err(bad(format!(
                "names no configured group; the groups are {}",
                names.join(", ")
            )));
        };
        delay[i] = Duration::from_micros(micros);
    }
    Ok(configured.into_iter().zip(delay).collect())
}

/// The process's core groups for `A`, configured from the environment on first use (see the
/// module docs). Their threads start when each group is first asked for.
///
/// There is one registry per process. Only the host's own architecture runs kernels natively,
/// so it is only ever created for one `A`.
pub fn groups<A: CpuArch>() -> Result<&'static Groups, String> {
    static GROUPS: OnceLock<Result<Groups, String>> = OnceLock::new();
    GROUPS
        .get_or_init(|| {
            let var = |name: &str| std::env::var(format!("{}_{name}", A::ENV_PREFIX)).ok();
            let configured =
                configure::<A>(var("GROUPS").as_deref(), var("GROUP_DELAY_US").as_deref())?;
            let spin = var("SPIN_US")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(200);
            Ok(Groups::new(
                A::THREAD_NAME,
                configured,
                Duration::from_micros(spin),
                A::on_group_thread_start,
            ))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// What runs on each group thread once it is placed: [`CpuArch::on_group_thread_start`].
pub type Prepare = fn(&CoreGroup) -> Result<(), String>;

/// Core groups, each started on its first use. See the module docs.
pub struct Groups {
    thread_name: &'static str,
    spin: Duration,
    prepare: Prepare,
    slots: Vec<Slot>,
}

struct Slot {
    config: CoreGroup,
    delay: Duration,
    group: OnceLock<Result<Group, String>>,
}

impl Groups {
    /// Groups configured as `configured` (see [`configure`]), not yet started. Their threads
    /// are named `<thread_name>-<group>-<index>`, and `<thread_name>-<group>-lead`, spin for
    /// `spin` when idle before sleeping, and run `prepare` once they are on the group's cores
    /// ([`CpuArch::on_group_thread_start`]).
    pub fn new(
        thread_name: &'static str,
        configured: Vec<(CoreGroup, Duration)>,
        spin: Duration,
        prepare: Prepare,
    ) -> Self {
        Self {
            thread_name,
            spin,
            prepare,
            slots: configured
                .into_iter()
                .map(|(config, delay)| Slot {
                    config,
                    delay,
                    group: OnceLock::new(),
                })
                .collect(),
        }
    }

    /// The groups, in configuration order, started or not.
    pub fn configured(&self) -> impl Iterator<Item = &CoreGroup> {
        self.slots.iter().map(|s| &s.config)
    }

    /// The group `name`, starting its threads if this is its first use.
    pub fn get(&self, name: &str) -> Result<&Group, String> {
        let Some(slot) = self.slots.iter().find(|s| s.config.name == name) else {
            let names: Vec<&str> = self.slots.iter().map(|s| s.config.name.as_str()).collect();
            return Err(format!(
                "there is no core group `{name}`; the groups are {}",
                names.join(", ")
            ));
        };
        slot.group
            .get_or_init(|| {
                Group::start(
                    self.thread_name,
                    &slot.config,
                    slot.delay,
                    self.spin,
                    self.prepare,
                )
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// A job for a group's lead: its result goes back over the channel it closes over.
type LeadJob = Box<dyn FnOnce(&Workers<'_>) + Send>;

/// A started core group: its workers and its lead thread.
pub struct Group {
    name: String,
    capability: Option<String>,
    pool: Arc<SpinPool>,
    delay: Duration,
    lead: Option<Mutex<Sender<LeadJob>>>,
    lead_thread: Option<JoinHandle<()>>,
}

impl Group {
    fn start(
        thread_name: &str,
        config: &CoreGroup,
        delay: Duration,
        spin: Duration,
        prepare: Prepare,
    ) -> Result<Self, String> {
        let name = &config.name;
        // Every worker and the lead report whether they entered the group.
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<(String, Result<(), String>)>();
        let group = config.clone();
        let enter = move || {
            group.placement.enter()?;
            prepare(&group)
        };
        let lead_enter = enter.clone();
        let worker_tx = Mutex::new(entered_tx.clone());
        let pool = Arc::new(SpinPool::with_workers(
            &format!("{thread_name}-{name}"),
            config.workers,
            spin,
            move |i| {
                let entered = enter();
                let _ = worker_tx
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .send((format!("worker {i}"), entered));
            },
        ));

        let (lead_tx, lead_rx) = std::sync::mpsc::channel::<LeadJob>();
        let lead_pool = Arc::clone(&pool);
        let lead_thread = std::thread::Builder::new()
            .name(format!("{thread_name}-{name}-lead"))
            .spawn(move || {
                let entered = lead_enter();
                let ok = entered.is_ok();
                let _ = entered_tx.send(("lead".to_string(), entered));
                if ok {
                    lead(&lead_pool, delay, &lead_rx);
                }
            })
            .map_err(|e| format!("core group `{name}`: starting its lead thread failed: {e}"))?;

        let mut group = Self {
            name: name.clone(),
            capability: config.capability.clone(),
            pool,
            delay,
            lead: Some(Mutex::new(lead_tx)),
            lead_thread: Some(lead_thread),
        };
        let mut failed = Vec::new();
        for _ in 0..=config.workers {
            match entered_rx.recv() {
                Ok((_, Ok(()))) => {}
                Ok((thread, Err(e))) => failed.push(format!("{thread}: {e}")),
                Err(_) => {
                    failed.push("a thread exited before entering the group".to_string());
                    break;
                }
            }
        }
        if !failed.is_empty() {
            group.stop();
            return Err(format!(
                "core group `{name}` could not start: {}",
                failed.join("; ")
            ));
        }
        Ok(group)
    }

    /// The group's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The capability the group's kernels are compiled for; `None` for the process's target.
    pub fn capability(&self) -> Option<&str> {
        self.capability.as_deref()
    }

    /// How many workers run the group's jobs. The lead is not one of them.
    pub fn workers(&self) -> usize {
        self.pool.workers()
    }

    /// The configured per-job slowdown (`<prefix>_GROUP_DELAY_US`).
    pub fn delay(&self) -> Duration {
        self.delay
    }

    /// Runs `job` on the group's lead thread, and returns its result once it has finished.
    /// `job` hands work to the group's workers through the [`Workers`] it is given.
    ///
    /// Jobs from several threads run on the lead one at a time. A job that panics is an
    /// error here; the lead survives it.
    pub fn on_lead<R: Send + 'static>(
        &self,
        job: impl FnOnce(&Workers<'_>) -> R + Send + 'static,
    ) -> Result<R, String> {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let boxed: LeadJob = Box::new(move |workers| {
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(workers)));
            let _ = done_tx.send(ran);
        });
        let sent = self.lead.as_ref().map(|lead| {
            lead.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .send(boxed)
        });
        if !matches!(sent, Some(Ok(()))) {
            return Err(format!(
                "core group `{}`: its lead thread has stopped",
                self.name
            ));
        }
        match done_rx.recv() {
            Ok(Ok(result)) => Ok(result),
            Ok(Err(panic)) => Err(format!(
                "core group `{}`: a job panicked on its lead: {}",
                self.name,
                panic_message(&*panic)
            )),
            Err(_) => Err(format!(
                "core group `{}`: its lead thread stopped during a job",
                self.name
            )),
        }
    }

    /// Stops the lead (the workers stop when the pool is dropped).
    fn stop(&mut self) {
        // Closing the channel ends the lead's loop.
        self.lead = None;
        if let Some(thread) = self.lead_thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The lead's loop: run each job it is sent until the group is dropped.
fn lead(pool: &SpinPool, delay: Duration, jobs: &Receiver<LeadJob>) {
    let workers = Workers { pool, delay };
    while let Ok(job) = jobs.recv() {
        job(&workers);
    }
}

/// A group's workers, as its lead's jobs see them.
pub struct Workers<'a> {
    pool: &'a SpinPool,
    delay: Duration,
}

impl Workers<'_> {
    /// How many workers there are.
    pub fn count(&self) -> usize {
        self.pool.workers()
    }

    /// Runs `job` once on every worker, not on the calling lead, and returns when all have
    /// finished it.
    ///
    /// # Panics
    /// After the job is done everywhere, if it panicked on a worker.
    pub fn run(&self, job: &(dyn Fn() + Sync)) {
        if self.delay.is_zero() {
            self.pool.run_on_workers(job);
        } else {
            self.pool.run_on_workers(&|| {
                std::thread::sleep(self.delay);
                job();
            });
        }
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "a non-string panic payload".to_string()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fmt;
    use std::str::FromStr;
    use std::thread::ThreadId;
    use std::time::Instant;

    /// A capability any name starting `ok` parses as.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct TestCapability(String);

    impl fmt::Display for TestCapability {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl FromStr for TestCapability {
        type Err = String;
        fn from_str(s: &str) -> Result<Self, String> {
            if s.starts_with("ok") {
                Ok(Self(s.to_string()))
            } else {
                Err(format!("`{s}` is not a test capability"))
            }
        }
    }

    /// An architecture with the default groups.
    pub(crate) struct DefaultArch;

    impl CpuArch for DefaultArch {
        const NAME: &'static str = "test";
        const TARGET_TRIPLE: &'static str = "test-unknown-none";
        const ENV_PREFIX: &'static str = "TEENY_TEST_DEFAULT";
        const THREAD_NAME: &'static str = "teeny-test";
        const EXAMPLE_CAPABILITY: &'static str = "ok";
        type Capability = TestCapability;
        fn target_features(_: &TestCapability) -> Vec<&'static str> {
            Vec::new()
        }
    }

    /// An architecture whose groups are any name, as x86's fake groups are.
    struct AnyNameArch;

    impl CpuArch for AnyNameArch {
        const NAME: &'static str = "test";
        const TARGET_TRIPLE: &'static str = "test-unknown-none";
        const ENV_PREFIX: &'static str = "TEENY_TEST_ANY";
        const THREAD_NAME: &'static str = "teeny-test";
        const EXAMPLE_CAPABILITY: &'static str = "ok";
        type Capability = TestCapability;
        fn target_features(_: &TestCapability) -> Vec<&'static str> {
            Vec::new()
        }
        fn group(name: &str) -> Result<CoreGroup, String> {
            Ok(CoreGroup {
                name: name.to_string(),
                ..CoreGroup::all_cores()
            })
        }
    }

    fn started(groups: &str, delays: Option<&str>) -> Groups {
        let configured = configure::<AnyNameArch>(Some(groups), delays).unwrap();
        Groups::new("teeny-test", configured, Duration::from_micros(50), |_| {
            Ok(())
        })
    }

    /// The lead's thread id and the ids of the threads one job ran on.
    fn lead_and_workers(group: &Group) -> (ThreadId, Vec<ThreadId>) {
        group
            .on_lead(|workers| {
                let ids = Mutex::new(Vec::new());
                workers.run(&|| ids.lock().unwrap().push(std::thread::current().id()));
                (std::thread::current().id(), ids.into_inner().unwrap())
            })
            .unwrap()
    }

    #[test]
    fn test_default_core_groups_is_one_group() {
        let groups = DefaultArch::core_groups();
        assert_eq!(groups.len(), 1);
        let all = &groups[0];
        assert_eq!(all.name, "all");
        assert_eq!(all.capability, None);
        assert_eq!(
            all.workers,
            std::thread::available_parallelism().map_or(1, Into::into)
        );
        let configured = configure::<DefaultArch>(None, None).unwrap();
        assert_eq!(configured.len(), 1);
        assert_eq!(configured[0].0.name, "all");
        assert_eq!(configured[0].1, Duration::ZERO);
    }

    #[test]
    fn test_default_arch_refuses_a_group_it_does_not_have() {
        let err = configure::<DefaultArch>(Some("x100:2"), None).unwrap_err();
        assert!(err.contains("TEENY_TEST_DEFAULT_GROUPS"), "{err}");
        assert!(err.contains("`x100`") && err.contains("all"), "{err}");
    }

    #[test]
    fn test_group_specs_parse_names_counts_and_capabilities() {
        let specs = parse_group_specs("V", "a:2, b:3:ok-v3").unwrap();
        assert_eq!(
            specs,
            vec![
                GroupSpec {
                    name: "a".into(),
                    workers: 2,
                    capability: None
                },
                GroupSpec {
                    name: "b".into(),
                    workers: 3,
                    capability: Some("ok-v3".into())
                },
            ]
        );
    }

    #[test]
    fn test_group_specs_refuse_malformed_entries() {
        for (value, why) in [
            ("a", "no worker count"),
            ("a:0", "no workers"),
            ("a:two", "not a number"),
            (":2", "no group name"),
            ("a:2:", "empty capability"),
            ("a:2:ok:x", "more than three fields"),
            ("a:2,a:3", "already listed"),
        ] {
            let err = parse_group_specs("V", value).unwrap_err();
            assert!(err.contains(why), "{value}: {err}");
        }
    }

    #[test]
    fn test_group_with_an_unknown_capability_is_refused() {
        let err = configure::<AnyNameArch>(Some("a:2:avx9"), None).unwrap_err();
        assert!(err.contains("`a`") && err.contains("`avx9`"), "{err}");
    }

    #[test]
    fn test_group_delay_naming_no_group_is_refused() {
        let err = configure::<AnyNameArch>(Some("a:1"), Some("b:50")).unwrap_err();
        assert!(err.contains("TEENY_TEST_ANY_GROUP_DELAY_US"), "{err}");
        assert!(err.contains("the groups are a"), "{err}");
    }

    #[test]
    fn test_group_lead_is_not_a_worker() {
        let groups = started("a:2,b:3", None);
        let caller = std::thread::current().id();
        let (lead_a, workers_a) = lead_and_workers(groups.get("a").unwrap());
        let (lead_b, workers_b) = lead_and_workers(groups.get("b").unwrap());
        for (lead, workers, n) in [(lead_a, &workers_a, 2), (lead_b, &workers_b, 3)] {
            assert_ne!(lead, caller);
            assert_eq!(workers.len(), n);
            assert!(!workers.contains(&lead), "the lead ran a share of the job");
            assert!(
                !workers.contains(&caller),
                "the caller ran a share of the job"
            );
            let distinct: HashSet<_> = workers.iter().collect();
            assert_eq!(distinct.len(), n);
        }
        assert!(workers_a.iter().all(|id| !workers_b.contains(id)));
        assert_ne!(lead_a, lead_b);
    }

    #[test]
    fn test_group_starts_on_first_use_only() {
        let groups = started("a:1,b:1", None);
        assert_eq!(groups.configured().count(), 2);
        assert!(groups.slots.iter().all(|s| s.group.get().is_none()));
        groups.get("b").unwrap();
        assert!(groups.slots[0].group.get().is_none());
        assert!(groups.slots[1].group.get().is_some());
        let err = groups.get("c").err().unwrap();
        assert!(err.contains("`c`") && err.contains("a, b"), "{err}");
    }

    #[test]
    fn test_group_delay_slows_every_job() {
        let groups = started("fast:1,slow:1", Some("slow:20000"));
        let time = |name: &str| {
            let group = groups.get(name).unwrap();
            let begun = Instant::now();
            group.on_lead(|w| w.run(&|| {})).unwrap();
            begun.elapsed()
        };
        assert!(time("slow") >= Duration::from_millis(20));
        assert_eq!(groups.get("fast").unwrap().delay(), Duration::ZERO);
    }

    #[test]
    fn test_lead_job_panic_is_an_error_and_the_lead_survives() {
        let groups = started("a:2", None);
        let group = groups.get("a").unwrap();
        let err = group.on_lead(|_| panic!("the lead's job")).err().unwrap();
        assert!(err.contains("the lead's job"), "{err}");
        let err = group
            .on_lead(|w| w.run(&|| panic!("a worker's share")))
            .err()
            .unwrap();
        assert!(err.contains("panicked"), "{err}");
        assert_eq!(group.on_lead(|w| w.count()).unwrap(), 2);
    }

    #[test]
    fn test_group_whose_threads_cannot_enter_does_not_start() {
        let config = CoreGroup {
            name: "a".to_string(),
            capability: None,
            workers: 2,
            placement: Placement::Custom(Arc::new(
                || Err("not allowed on these cores".to_string()),
            )),
        };
        let groups = Groups::new(
            "teeny-test",
            vec![(config, Duration::ZERO)],
            Duration::from_micros(50),
            |_| Ok(()),
        );
        let err = groups.get("a").err().unwrap();
        assert!(err.contains("core group `a` could not start"), "{err}");
        assert!(err.contains("not allowed on these cores"), "{err}");
    }

    #[test]
    fn test_affinity_placement_limits_every_group_thread() {
        let here = crate::affinity::get().unwrap();
        let first = here[0];
        let config = CoreGroup {
            name: "one".to_string(),
            capability: None,
            workers: 2,
            placement: Placement::Affinity(vec![first]),
        };
        let groups = Groups::new(
            "teeny-test",
            vec![(config, Duration::ZERO)],
            Duration::from_micros(50),
            |_| Ok(()),
        );
        let (lead, workers) = groups
            .get("one")
            .unwrap()
            .on_lead(|w| {
                let masks = Mutex::new(Vec::new());
                w.run(&|| masks.lock().unwrap().push(crate::affinity::get().unwrap()));
                (crate::affinity::get().unwrap(), masks.into_inner().unwrap())
            })
            .unwrap();
        for mask in workers.iter().chain([&lead]) {
            assert_eq!(mask, &vec![first]);
        }
        assert_eq!(
            crate::affinity::get().unwrap(),
            here,
            "the caller was moved"
        );
    }

    #[test]
    fn test_group_threads_are_prepared_after_entering() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static PREPARED: AtomicUsize = AtomicUsize::new(0);
        let configured = configure::<AnyNameArch>(Some("p:3"), None).unwrap();
        let groups = Groups::new("teeny-test", configured, Duration::from_micros(50), |_| {
            PREPARED.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        groups.get("p").unwrap();
        assert_eq!(PREPARED.load(Ordering::SeqCst), 4, "3 workers and the lead");
    }
}
