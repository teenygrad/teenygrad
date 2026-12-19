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

//! Placing a graph's nodes on a device's units (teenygrad#378): HEFT over the DAG with
//! the Tune DB's costs, the graph hash a plan is filed under, and the plan file.
//!
//! A node is placed whole: its cost on a unit is the sum of its launches' medians. Units
//! are named (`x100`, `a100`) in everything written down; ids exist only in a process.
//!
//! A dependency between two units of one memory domain costs a wake-up; between domains
//! (a discrete GPU and the CPU) it costs a copy, by the bytes it moves over the [`Link`],
//! made once per destination domain whatever reads it there (teenygrad#472). After HEFT, a
//! refinement pass moves each node to a neighbour's unit when the step finishes sooner,
//! which keeps chains of ops on one device when copies cost more than splitting saves.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail, ensure};

use std::time::Duration;

use crate::tune::{KernelKey, PLAN_FORMAT, Timing, TuneDb, fnv1a};

/// Where a node may run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constraint {
    /// Wherever it's cheapest.
    Free,
    /// On this unit, by name: a pin (`TEENY_PLACE`).
    Pinned(String),
    /// On the unit that owns the buffers: a copy or a zeroing, or a node without a kernel.
    Owner,
}

/// One node of the graph to place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Task {
    /// The node's name, for messages.
    pub name: String,
    /// Its launches' keys; empty for a node without a kernel.
    pub keys: Vec<KernelKey>,
    /// The tasks it reads, by index; each comes before it.
    pub preds: Vec<usize>,
    /// Where it may run.
    pub constraint: Constraint,
    /// The bytes of its output: what a copy of it to another memory domain moves.
    pub out_bytes: u64,
    /// The bytes of its weights, held in the memory domain of the unit it runs on.
    pub param_bytes: u64,
}

/// What a copy between two memory domains costs: a fixed latency plus its bytes over the
/// link's bandwidth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    /// Each copy's fixed cost, in ns.
    pub latency_ns: f64,
    /// Bytes moved per ns (GB/s).
    pub bytes_per_ns: f64,
}

impl Link {
    /// A copy of `bytes` bytes, in ns.
    pub fn copy_ns(&self, bytes: u64) -> f64 {
        self.latency_ns + bytes as f64 / self.bytes_per_ns.max(f64::MIN_POSITIVE)
    }
}

impl Default for Link {
    /// PCIe 4.0 x16 as host copies see it: 10 µs per copy and 10 GB/s. Measure the
    /// machine's own where it matters.
    fn default() -> Self {
        Self {
            latency_ns: 10_000.0,
            bytes_per_ns: 10.0,
        }
    }
}

/// A graph to place, on these units: unit 0, the owner of the buffers, first.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    /// The units, by name.
    pub units: Vec<String>,
    /// The nodes, in an order where every task follows its predecessors.
    pub tasks: Vec<Task>,
    /// What a dependency between two units of one memory domain costs, in ns: the
    /// consumer waking on the producer's signal. Memory is shared, so no bytes move.
    pub cross_unit_ns: f64,
    /// Each unit's memory domain, as a number; empty when every unit shares one.
    pub domains: Vec<usize>,
    /// What a copy between two domains costs, unless `links` names the pair.
    pub link: Link,
    /// What a copy between particular domains costs, for pairs whose link differs from
    /// `link`: two GPUs, say, with NVLink or PCIe peer to peer between them rather than a
    /// copy each way through host memory (teenygrad#491). Either order names the pair.
    pub links: Vec<(usize, usize, Link)>,
    /// The most weight bytes each domain may hold, by domain number; a domain past the end,
    /// or `None`, is unlimited (teenygrad#475).
    pub domain_limits: Vec<Option<u64>>,
}

impl Problem {
    /// Unit `u`'s memory domain.
    fn domain(&self, u: usize) -> usize {
        self.domains.get(u).copied().unwrap_or(0)
    }

    /// Domain `d`'s weight limit, `None` for unlimited.
    fn limit(&self, d: usize) -> Option<u64> {
        self.domain_limits.get(d).copied().flatten()
    }

    /// Whether `unit` (each task's unit, `usize::MAX` for one not placed yet) keeps every
    /// domain's weights within its limit.
    fn fits(&self, unit: &[usize]) -> bool {
        let mut held: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
        for (t, &u) in unit.iter().enumerate() {
            if u != usize::MAX {
                *held.entry(self.domain(u)).or_default() += self.tasks[t].param_bytes;
            }
        }
        held.iter()
            .all(|(&d, &bytes)| self.limit(d).is_none_or(|limit| bytes <= limit))
    }

    /// What a copy from domain `a` to domain `b` costs.
    fn link(&self, a: usize, b: usize) -> Link {
        self.links
            .iter()
            .find(|&&(x, y, _)| (x, y) == (a, b) || (x, y) == (b, a))
            .map_or(self.link, |&(_, _, link)| link)
    }

    /// Whether the units span more than one memory domain.
    fn spans_domains(&self) -> bool {
        self.domains.windows(2).any(|w| w[0] != w[1])
    }

    /// What reading task `t`'s output costs a task on unit `to`, when `t` ran on unit
    /// `from`: nothing on the same unit, a wake-up in the same domain, a copy across.
    fn edge_ns(&self, t: usize, from: usize, to: usize) -> f64 {
        if from == to {
            0.0
        } else if self.domain(from) == self.domain(to) {
            self.cross_unit_ns
        } else {
            self.link(self.domain(from), self.domain(to))
                .copy_ns(self.tasks[t].out_bytes)
        }
    }
}

/// How many copies between memory domains `unit` (each task's unit) makes: one per task and
/// other domain that reads it.
pub fn copies(problem: &Problem, unit: &[usize]) -> usize {
    let mut made = BTreeSet::new();
    for (t, task) in problem.tasks.iter().enumerate() {
        for &p in &task.preds {
            let to = problem.domain(unit[t]);
            if problem.domain(unit[p]) != to {
                made.insert((p, to));
            }
        }
    }
    made.len()
}

/// Each task's start and finish when every task runs on its unit in `unit`, scheduled in
/// `order`: each starts once its unit is free and its inputs have arrived, a copy into a
/// domain made once, when its first reader there needs it.
fn simulate(
    problem: &Problem,
    cost: &[Vec<(usize, f64)>],
    unit: &[usize],
    order: &[usize],
) -> (Vec<f64>, Vec<f64>) {
    let n = problem.tasks.len();
    let mut unit_free = vec![0.0f64; problem.units.len()];
    let mut start = vec![0.0f64; n];
    let mut finish = vec![0.0f64; n];
    let mut arrived: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::new();
    for &t in order {
        let u = unit[t];
        let ready = problem.tasks[t]
            .preds
            .iter()
            .map(|&p| arrival(problem, &mut arrived, &finish, unit, p, u, true))
            .fold(0.0, f64::max);
        let c = cost[t]
            .iter()
            .find(|(v, _)| *v == u)
            .map_or(0.0, |&(_, c)| c);
        start[t] = ready.max(unit_free[u]);
        finish[t] = start[t] + c;
        unit_free[u] = finish[t];
    }
    (start, finish)
}

/// When task `p`'s output is ready for a task on unit `u`. A copy into `u`'s domain that an
/// earlier reader made is reused; `record` makes this read's copy the one later readers
/// reuse.
fn arrival(
    problem: &Problem,
    arrived: &mut std::collections::HashMap<(usize, usize), f64>,
    finish: &[f64],
    unit: &[usize],
    p: usize,
    u: usize,
    record: bool,
) -> f64 {
    let from = unit[p];
    let to = problem.domain(u);
    if from == u || problem.domain(from) == to {
        return finish[p] + problem.edge_ns(p, from, u);
    }
    if let Some(&at) = arrived.get(&(p, to)) {
        return at;
    }
    let at = finish[p] + problem.edge_ns(p, from, u);
    if record {
        arrived.insert((p, to), at);
    }
    at
}

/// Moves tasks, one at a time, to the unit of a task they read or that reads them, while
/// that shortens the step; at most `passes` sweeps. A chain split across domains to save
/// less than its copies cost comes back together.
fn refine(
    problem: &Problem,
    allowed: &[Vec<(usize, f64)>],
    succs: &[Vec<usize>],
    unit: &mut [usize],
    order: &[usize],
    passes: usize,
) {
    let makespan = |unit: &[usize]| {
        simulate(problem, allowed, unit, order)
            .1
            .into_iter()
            .fold(0.0, f64::max)
    };
    let mut best = makespan(unit);
    for _ in 0..passes {
        let mut improved = false;
        for &t in order {
            if allowed[t].len() < 2 {
                continue;
            }
            let neighbours: BTreeSet<usize> = problem.tasks[t]
                .preds
                .iter()
                .chain(&succs[t])
                .map(|&v| unit[v])
                .filter(|&v| v != unit[t] && allowed[t].iter().any(|&(a, _)| a == v))
                .collect();
            for v in neighbours {
                let was = unit[t];
                unit[t] = v;
                if !problem.fits(unit) {
                    unit[t] = was;
                    continue;
                }
                let m = makespan(unit);
                // A move must win by more than rounding.
                if m < best * (1.0 - 1e-9) {
                    best = m;
                    improved = true;
                } else {
                    unit[t] = was;
                }
            }
        }
        if !improved {
            break;
        }
    }
}

/// Where HEFT put each task, and when it expects it to run.
#[derive(Debug, Clone, PartialEq)]
pub struct Placed {
    /// Each task's unit, as an index into [`Problem::units`].
    pub unit: Vec<usize>,
    /// Each task's expected start and finish, in ns from the step's start.
    pub start: Vec<f64>,
    pub finish: Vec<f64>,
    /// The order the tasks were scheduled in: by decreasing upward rank.
    pub order: Vec<usize>,
}

impl Placed {
    /// The expected step time: the last finish.
    pub fn makespan(&self) -> f64 {
        self.finish.iter().copied().fold(0.0, f64::max)
    }
}

/// A node's cost on a unit: the sum of its launches' medians in `db`, in ns. `None` when
/// a launch wasn't measured there or its variant is invalid there. A node without
/// launches costs 0 anywhere.
pub fn node_cost(db: &TuneDb, unit: &str, keys: &[KernelKey]) -> Option<f64> {
    keys.iter().try_fold(0.0, |sum, key| {
        let record = db.get(unit, key)?;
        match (record.invalid.as_ref(), record.median_ns) {
            (None, Some(ns)) => Some(sum + ns as f64),
            _ => None,
        }
    })
}

/// HEFT: ranks the tasks by upward rank (each task's mean cost over the units where it
/// is finite, plus its costliest path to the end), then puts each, in that order, on the
/// unit where it would finish first. `cost(task, unit)` is `None` where it can't run.
///
/// A pinned task goes to its unit, a buffer owner's task to unit 0, and a task with one
/// finite cost to that unit. Fails naming the task when it can run nowhere, or its pin
/// names no unit.
pub fn heft(problem: &Problem, cost: impl Fn(usize, usize) -> Option<f64>) -> Result<Placed> {
    let n = problem.tasks.len();
    let units = problem.units.len();
    ensure!(units > 0, "there are no units to place {n} nodes on");
    // Where each task may go, and its cost there.
    let mut allowed: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    for (t, task) in problem.tasks.iter().enumerate() {
        let finite: Vec<(usize, f64)> = (0..units)
            .filter_map(|u| cost(t, u).filter(|c| c.is_finite()).map(|c| (u, c)))
            .collect();
        let here: Vec<(usize, f64)> = match &task.constraint {
            Constraint::Free => finite,
            Constraint::Owner => vec![(0, cost(t, 0).filter(|c| c.is_finite()).unwrap_or(0.0))],
            Constraint::Pinned(name) => {
                let Some(u) = problem.units.iter().position(|unit| unit == name) else {
                    bail!(
                        "{} is pinned to `{name}`, which isn't a unit here ({})",
                        task.name,
                        problem.units.join(", ")
                    );
                };
                match finite.iter().find(|(v, _)| *v == u) {
                    Some(&found) => vec![found],
                    None => bail!(
                        "{} is pinned to `{name}`, where it has no measured, valid variant",
                        task.name
                    ),
                }
            }
        };
        ensure!(
            !here.is_empty(),
            "{} has no measured, valid variant on any unit ({})",
            task.name,
            problem.units.join(", ")
        );
        allowed.push(here);
    }

    // Successors, for the upward rank.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (t, task) in problem.tasks.iter().enumerate() {
        for &p in &task.preds {
            ensure!(
                p < t,
                "{} reads task {p}, which doesn't come before it",
                task.name
            );
            succs[p].push(t);
        }
    }
    // The mean over the units where the task may run, so an infinite cost elsewhere
    // doesn't make the rank infinite.
    let mean: Vec<f64> = allowed
        .iter()
        .map(|a| a.iter().map(|(_, c)| c).sum::<f64>() / a.len() as f64)
        .collect();
    // An edge's cost in the rank: a copy where the units span domains, else a wake-up. The
    // rank is an estimate made before any unit is chosen, so it prices a copy over the
    // default link; placing each task then charges the link between the domains it uses.
    let comm = |t: usize| {
        if units < 2 {
            0.0
        } else if problem.spans_domains() {
            problem.link.copy_ns(problem.tasks[t].out_bytes)
        } else {
            problem.cross_unit_ns
        }
    };
    let mut rank = vec![0.0f64; n];
    for t in (0..n).rev() {
        let tail = succs[t]
            .iter()
            .map(|&s| comm(t) + rank[s])
            .fold(0.0, f64::max);
        rank[t] = mean[t] + tail;
    }
    let mut order: Vec<usize> = (0..n).collect();
    // Decreasing rank; ties in graph order. A predecessor's rank is at least its
    // successor's plus a non-negative cost, so this keeps every task after its inputs
    // except on exact ties, which the index order then settles.
    order.sort_by(|&a, &b| rank[b].total_cmp(&rank[a]).then(a.cmp(&b)));

    let mut unit_free = vec![0.0f64; units];
    let mut unit = vec![usize::MAX; n];
    let mut finish = vec![0.0f64; n];
    let mut arrived: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::new();
    // The weight bytes each domain holds so far.
    let mut held: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
    for &t in &order {
        let mut best: Option<(f64, usize)> = None;
        let bytes = problem.tasks[t].param_bytes;
        for &(u, c) in &allowed[t] {
            let d = problem.domain(u);
            if problem
                .limit(d)
                .is_some_and(|limit| held.get(&d).copied().unwrap_or(0) + bytes > limit)
            {
                continue;
            }
            let ready = problem.tasks[t]
                .preds
                .iter()
                .map(|&p| arrival(problem, &mut arrived, &finish, &unit, p, u, false))
                .fold(0.0, f64::max);
            let f = ready.max(unit_free[u]) + c;
            if best.is_none_or(|(bf, _)| f < bf) {
                best = Some((f, u));
            }
        }
        let Some((f, u)) = best else {
            let room: Vec<String> = allowed[t]
                .iter()
                .map(|&(u, _)| {
                    let d = problem.domain(u);
                    format!(
                        "{} holds {} of {}",
                        problem.units[u],
                        crate::memory::gib(held.get(&d).copied().unwrap_or(0)),
                        problem
                            .limit(d)
                            .map_or("no limit".to_string(), crate::memory::gib)
                    )
                })
                .collect();
            bail!(
                "{} has {} of weights, and no unit it can run on has room for them under the \
                 memory limit (TEENY_MEMORY): {}",
                problem.tasks[t].name,
                crate::memory::gib(bytes),
                room.join("; ")
            );
        };
        *held.entry(problem.domain(u)).or_default() += bytes;
        unit[t] = u;
        for &p in &problem.tasks[t].preds {
            arrival(problem, &mut arrived, &finish, &unit, p, u, true);
        }
        finish[t] = f;
        unit_free[u] = f;
    }
    if units > 1 {
        refine(problem, &allowed, &succs, &mut unit, &order, 4);
    }
    let (start, finish) = simulate(problem, &allowed, &unit, &order);
    Ok(Placed {
        unit,
        start,
        finish,
        order,
    })
}

/// What a plan is filed under: the lowered DAG's structure, every node's kernel id and
/// shapes, the units by name, the pins, and the variant policy. A plan made with pins never
/// loads for an unpinned run, nor one for other units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphIdentity {
    /// Each node's kernel id (empty without one), its shapes and its inputs.
    pub nodes: Vec<(String, Vec<Vec<usize>>, Vec<usize>)>,
    /// The units, by name.
    pub units: Vec<String>,
    /// `TEENY_PLACE`'s pins, as given.
    pub pins: Vec<(String, String)>,
    /// The variant policy's name.
    pub policy: String,
    /// The memory limits placement ran under, as `(domain, bytes)`: a plan made under one
    /// limit isn't reused under another. Empty without limits, which hashes as before.
    pub memory: Vec<(String, u64)>,
}

impl GraphIdentity {
    /// A stable hash of everything, as hex.
    pub fn hash(&self) -> String {
        let mut text = format!("v{PLAN_FORMAT}|{}|{}|", self.policy, self.units.join(","));
        for (pattern, unit) in &self.pins {
            text.push_str(&format!("pin {pattern}={unit}|"));
        }
        for (domain, bytes) in &self.memory {
            text.push_str(&format!("memory {domain}={bytes}|"));
        }
        for (kernel, shapes, preds) in &self.nodes {
            text.push_str(&format!("{kernel}:{shapes:?}:{preds:?}|"));
        }
        format!("{:016x}", fnv1a(text.as_bytes()))
    }
}

/// One node's place in a plan.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PlacedNode {
    /// The node, in the lowered DAG.
    pub node: usize,
    /// Its unit, by name.
    pub unit: String,
    /// The binary it runs there: the kernel cache file, by its path under the cache root
    /// (`x86/x86-64-v3/<kernel>_<hash>.so`); on CUDA, the kernel id and backend.
    pub binary: String,
}

/// What a plan says to do.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanBody {
    /// Run sequentially on unit 0: tuning found nothing that beats it.
    Sequential,
    /// Run each node on its unit.
    Placed {
        /// Every kernel node.
        nodes: Vec<PlacedNode>,
        /// The step time HEFT expected, in ns.
        expected_ns: u64,
    },
}

/// A placement, as `plans/<graph-hash>-<bucket>.json` holds it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Plan {
    /// [`PLAN_FORMAT`].
    pub format: u32,
    /// [`GraphIdentity::hash`].
    pub graph: String,
    /// The shape bucket: `rows=16`, or inkling2's `layer=3,tokens=1,messages=false`.
    pub bucket: String,
    /// The units, by name, as the graph hash has them.
    pub units: Vec<String>,
    /// What to do.
    pub body: PlanBody,
}

impl Plan {
    /// Its file under `cache`.
    pub fn path(cache: &Path, graph: &str, bucket: &str) -> PathBuf {
        let bucket: String = bucket
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '=' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        cache.join("plans").join(format!("{graph}-{bucket}.json"))
    }

    /// Writes it under `cache`, under the file's lock, atomically (a temporary file
    /// renamed into place).
    pub fn write(&self, cache: &Path) -> Result<PathBuf> {
        let path = Self::path(cache, &self.graph, &self.bucket);
        let dir = path.parent().expect("a plan's path has a directory");
        std::fs::create_dir_all(dir)
            .map_err(|e| anyhow::anyhow!("creating {}: {e}", dir.display()))?;
        let lock_path = path.with_extension("json.lock");
        let mut lock = fd_lock::RwLock::new(std::fs::File::create(&lock_path)?);
        let _guard = lock.write()?;
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(path)
    }

    /// The plan for `graph` and `bucket` under `cache`, if one was written.
    pub fn read(cache: &Path, graph: &str, bucket: &str) -> Result<Option<Self>> {
        let path = Self::path(cache, graph, bucket);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => bail!("reading the plan {}: {e}", path.display()),
        };
        let plan: Self = serde_json::from_str(&text)
            .map_err(|e| anyhow::anyhow!("the plan {} doesn't parse: {e}", path.display()))?;
        ensure!(
            plan.format == PLAN_FORMAT && plan.graph == graph,
            "the plan {} is for format {} and graph {}, not {PLAN_FORMAT} and {graph}",
            path.display(),
            plan.format,
            plan.graph
        );
        Ok(Some(plan))
    }

    /// Fails, naming the first, when a placed node's binary isn't in the kernel cache:
    /// such a plan is refused, and the run goes the `off` way.
    pub fn check_binaries(&self, present: impl Fn(&str) -> bool) -> Result<()> {
        if let PlanBody::Placed { nodes, .. } = &self.body {
            let missing: BTreeSet<&str> = nodes
                .iter()
                .map(|n| n.binary.as_str())
                .filter(|b| !present(b))
                .collect();
            if let Some(first) = missing.first() {
                bail!(
                    "the plan for graph {} ({}) needs {} binaries the kernel cache doesn't have, \
                     {first} first; it's refused",
                    self.graph,
                    self.bucket,
                    missing.len()
                );
            }
        }
        Ok(())
    }
}

/// The binaries the plans under `dir` place (`dir/plans/*.json`, or `dir/*.json` when
/// `dir` is the plans folder): what a package built from a board's tune keeps of the units
/// other than the reference. A `sequential` plan places none.
pub fn placed_binaries(dir: &Path) -> Result<BTreeSet<String>> {
    let plans = if dir.join("plans").is_dir() {
        dir.join("plans")
    } else {
        dir.to_path_buf()
    };
    let mut placed = BTreeSet::new();
    let entries = std::fs::read_dir(&plans)
        .map_err(|e| anyhow::anyhow!("reading the plans in {}: {e}", plans.display()))?;
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let text = std::fs::read_to_string(&path)?;
        let plan: Plan = serde_json::from_str(&text)
            .map_err(|e| anyhow::anyhow!("the plan {} doesn't parse: {e}", path.display()))?;
        if let PlanBody::Placed { nodes, .. } = plan.body {
            placed.extend(nodes.into_iter().map(|n| n.binary));
        }
    }
    Ok(placed)
}

/// How [`keep_gate`] decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeepOptions {
    /// HEFT rounds, each after correcting the last for contention: two or three.
    pub rounds: usize,
    /// The time the measurements may take; running out writes no plan.
    pub budget: Duration,
}

impl Default for KeepOptions {
    fn default() -> Self {
        Self {
            rounds: 3,
            budget: Duration::from_secs(60),
        }
    }
}

/// What [`keep_gate`] decided.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    /// Keep round `round`'s placement: its measured step didn't lose to sequential.
    Placed {
        round: usize,
        placed: Placed,
        step: Timing,
        sequential: Timing,
    },
    /// The best placement lost to running sequentially on unit 0 by more than the noise of
    /// the two: write a plan that says so, so the next load doesn't tune again.
    Sequential { best: Timing, sequential: Timing },
    /// Write no plan: the budget ran out, or a key has no measurement. The Tune DB keeps
    /// what was measured.
    NoPlan(String),
}

impl Decision {
    /// The plan to write for it, if any: `nodes` names the placed nodes of a placement.
    pub fn plan(
        &self,
        graph: &str,
        bucket: &str,
        units: &[String],
        nodes: impl Fn(&Placed) -> Vec<PlacedNode>,
    ) -> Option<Plan> {
        let body = match self {
            Decision::Placed { placed, step, .. } => PlanBody::Placed {
                nodes: nodes(placed),
                expected_ns: step.median.as_nanos() as u64,
            },
            Decision::Sequential { .. } => PlanBody::Sequential,
            Decision::NoPlan(_) => return None,
        };
        Some(Plan {
            format: PLAN_FORMAT,
            graph: graph.to_string(),
            bucket: bucket.to_string(),
            units: units.to_vec(),
            body,
        })
    }
}

/// Places `problem` with HEFT, then corrects for contention: runs the placed step
/// (`measure(Some(placed))`), and when it took longer than HEFT expected, scales the cost
/// of each task whose expected run overlapped a task on another unit by how much longer,
/// and places again; `options.rounds` rounds in all. Keeps the round with the fastest
/// measured step, and compares it with the sequential step on unit 0 (`measure(None)`):
/// slower by more than the noise of the two (the wider p10..p90 spread) is
/// [`Decision::Sequential`].
///
/// `costs[task][unit]` is `None` where the task can't run. `elapsed` is the time spent so
/// far; past `options.budget` before a measurement, the decision is
/// [`Decision::NoPlan`].
pub fn keep_gate(
    problem: &Problem,
    costs: &[Vec<Option<f64>>],
    options: &KeepOptions,
    elapsed: &dyn Fn() -> Duration,
    measure: &mut dyn FnMut(Option<&Placed>) -> Result<Timing>,
) -> Result<Decision> {
    let out_of_budget = |what: &str| {
        Decision::NoPlan(format!(
            "the tuning budget of {:?} ran out before {what}",
            options.budget
        ))
    };
    if elapsed() >= options.budget {
        return Ok(out_of_budget("the sequential step was measured"));
    }
    let sequential = measure(None)?;
    let mut costs: Vec<Vec<Option<f64>>> = costs.to_vec();
    let mut best: Option<(usize, Placed, Timing)> = None;
    for round in 0..options.rounds.max(1) {
        let placed = heft(problem, |t, u| costs[t][u])?;
        if elapsed() >= options.budget {
            return Ok(out_of_budget(&format!("round {} was measured", round + 1)));
        }
        let step = measure(Some(&placed))?;
        let expected = placed.makespan();
        let took = step.median.as_nanos() as f64;
        if expected > 0.0 && took > expected {
            let factor = took / expected;
            let n = placed.unit.len();
            for t in 0..n {
                let overlapped = (0..n).any(|o| {
                    placed.unit[o] != placed.unit[t]
                        && placed.start[o] < placed.finish[t]
                        && placed.start[t] < placed.finish[o]
                });
                if overlapped && let Some(c) = costs[t][placed.unit[t]].as_mut() {
                    *c *= factor;
                }
            }
        }
        if best.as_ref().is_none_or(|(_, _, b)| step.median < b.median) {
            best = Some((round, placed, step));
        }
    }
    let (round, placed, step) = best.expect("at least one round ran");
    let spread = |t: &Timing| t.p90.saturating_sub(t.p10);
    let noise = spread(&step).max(spread(&sequential));
    if step.median > sequential.median + noise {
        return Ok(Decision::Sequential {
            best: step,
            sequential,
        });
    }
    Ok(Decision::Placed {
        round,
        placed,
        step,
        sequential,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(name: &str, preds: &[usize]) -> Task {
        Task {
            name: name.into(),
            keys: Vec::new(),
            preds: preds.to_vec(),
            constraint: Constraint::Free,
            out_bytes: 0,
            param_bytes: 0,
        }
    }

    fn problem(tasks: Vec<Task>) -> Problem {
        Problem {
            units: vec!["x100".into(), "a100".into()],
            tasks,
            cross_unit_ns: 10.0,
            domains: Vec::new(),
            link: Link::default(),
            links: Vec::new(),
            domain_limits: Vec::new(),
        }
    }

    /// A GPU and the CPU, each its own memory domain: `units` in order, `domains` matching.
    fn split_problem(units: &[(&str, usize)], tasks: Vec<Task>, link: Link) -> Problem {
        Problem {
            units: units.iter().map(|(u, _)| u.to_string()).collect(),
            tasks,
            cross_unit_ns: 10.0,
            domains: units.iter().map(|&(_, d)| d).collect(),
            link,
            links: Vec::new(),
            domain_limits: Vec::new(),
        }
    }

    fn sized(name: &str, preds: &[usize], out_bytes: u64) -> Task {
        Task {
            out_bytes,
            ..task(name, preds)
        }
    }

    fn owner(name: &str, out_bytes: u64) -> Task {
        Task {
            constraint: Constraint::Owner,
            ..sized(name, &[], out_bytes)
        }
    }

    #[test]
    fn test_chain_stays_on_the_cpu_when_copies_cost_more_than_the_gpu_saves() {
        // The GPU runs each op in half the time, but a megabyte each way over the link costs
        // far more than the 150 ns it would save.
        let tasks = vec![
            owner("in", 1 << 20),
            sized("a", &[0], 1 << 20),
            sized("b", &[1], 1 << 20),
            sized("c", &[2], 1 << 20),
        ];
        let costs = [[0.0, 0.0], [100.0, 50.0], [100.0, 50.0], [100.0, 50.0]];
        let cost = |t: usize, u: usize| Some(costs[t][u]);
        let p = split_problem(&[("cpu", 0), ("cuda", 1)], tasks.clone(), Link::default());
        let placed = heft(&p, cost).unwrap();
        assert_eq!(placed.unit, vec![0, 0, 0, 0]);
        assert_eq!(copies(&p, &placed.unit), 0);

        // With shared memory, the same chain goes to the faster unit.
        let shared = problem(tasks);
        assert_eq!(heft(&shared, cost).unwrap().unit[1..], [1, 1, 1]);
    }

    #[test]
    fn test_one_cpu_only_op_keeps_the_gpu_ops_around_it_on_the_gpu() {
        // `mid` runs only on the CPU; the GPU ops before and after it stay on the GPU, so
        // exactly two copies: to the CPU and back.
        let tasks = vec![
            owner("in", 4096),
            sized("a", &[0], 4096),
            sized("b", &[1], 4096),
            sized("mid", &[2], 4096),
            sized("c", &[3], 4096),
            sized("d", &[4], 4096),
        ];
        let inf = f64::INFINITY;
        // The GPU ops take 100 µs on the CPU, far more than a 10 µs copy.
        let costs = [
            [0.0, 0.0],
            [10.0, 100_000.0],
            [10.0, 100_000.0],
            [inf, 10.0],
            [10.0, 100_000.0],
            [10.0, 100_000.0],
        ];
        let p = split_problem(&[("cuda", 1), ("cpu", 0)], tasks, Link::default());
        let placed = heft(&p, |t, u| Some(costs[t][u])).unwrap();
        assert_eq!(placed.unit, vec![0, 0, 0, 1, 0, 0]);
        assert_eq!(copies(&p, &placed.unit), 2);
    }

    #[test]
    fn test_two_gpus_share_a_step_only_over_a_link_fast_enough() {
        // Two independent 1 µs branches and a join, on two GPUs. Over the default link, a
        // copy each way costs far more than running the branches side by side saves; over a
        // fast peer link between the GPUs' domains, the second branch goes to the second GPU.
        let tasks = vec![
            owner("in", 4096),
            sized("a", &[0], 4096),
            sized("b", &[0], 4096),
            sized("join", &[1, 2], 4096),
        ];
        let costs = [[0.0, 0.0], [1000.0, 1000.0], [1000.0, 1000.0], [10.0, 10.0]];
        let cost = |t: usize, u: usize| Some(costs[t][u]);
        let gpus = [("cuda:0", 1), ("cuda:1", 2)];
        let mut p = split_problem(&gpus, tasks, Link::default());
        let placed = heft(&p, cost).unwrap();
        assert_eq!(placed.unit, vec![0, 0, 0, 0]);
        assert_eq!(placed.makespan(), 2010.0);

        p.links = vec![(
            2,
            1,
            Link {
                latency_ns: 100.0,
                bytes_per_ns: 100.0,
            },
        )];
        let placed = heft(&p, cost).unwrap();
        assert_ne!(placed.unit[1], placed.unit[2], "{:?}", placed.unit);
        assert_eq!(copies(&p, &placed.unit), 2);
        assert!(placed.makespan() < 2010.0, "{}", placed.makespan());
    }

    #[test]
    fn test_a_copy_into_a_domain_is_charged_once_for_all_its_readers() {
        // Two CPU-only readers of a GPU value: one copy, so the step is the copy then the two.
        let tasks = vec![
            owner("in", 10_000),
            sized("a", &[0], 0),
            sized("b", &[0], 0),
        ];
        let inf = f64::INFINITY;
        let costs = [[0.0, 0.0], [inf, 10.0], [inf, 10.0]];
        let link = Link {
            latency_ns: 1000.0,
            bytes_per_ns: 1.0,
        };
        let p = split_problem(&[("cuda", 1), ("cpu", 0)], tasks, link);
        let placed = heft(&p, |t, u| Some(costs[t][u])).unwrap();
        assert_eq!(placed.unit, vec![0, 1, 1]);
        assert_eq!(copies(&p, &placed.unit), 1);
        assert_eq!(placed.makespan(), 11_000.0 + 20.0);
    }

    #[test]
    fn test_refinement_brings_back_an_op_greedy_placement_split_off() {
        // `a` finishes first on the GPU, so HEFT's greedy step puts it there, not seeing that
        // `b`, CPU-only, must then wait for a 1000-byte copy back. Moving `a` back to the CPU
        // finishes the step at 101 ns rather than 1002.
        let tasks = vec![owner("in", 0), sized("a", &[0], 1000), sized("b", &[1], 0)];
        let inf = f64::INFINITY;
        let costs = [[0.0, 0.0], [100.0, 1.0], [1.0, inf]];
        let link = Link {
            latency_ns: 0.0,
            bytes_per_ns: 1.0,
        };
        let p = split_problem(&[("cpu", 0), ("cuda", 1)], tasks, link);
        let placed = heft(&p, |t, u| Some(costs[t][u])).unwrap();
        assert_eq!(placed.unit, vec![0, 0, 0]);
        assert_eq!(placed.makespan(), 101.0);
    }

    #[test]
    fn test_the_gpu_limit_puts_the_weights_that_dont_fit_on_the_cpu() {
        // Four independent layers, each faster on the GPU, with 3 GiB of weights each; the
        // GPU's 8 GiB holds two of them, so the other two run on the CPU.
        let layer = |name: &str| Task {
            param_bytes: 3 << 30,
            ..sized(name, &[0], 0)
        };
        let tasks = vec![
            owner("in", 0),
            layer("a"),
            layer("b"),
            layer("c"),
            layer("d"),
        ];
        let costs = [
            [0.0, 0.0],
            [10.0, 100.0],
            [10.0, 100.0],
            [10.0, 100.0],
            [10.0, 100.0],
        ];
        let cost = |t: usize, u: usize| Some(costs[t][u]);
        let mut p = split_problem(&[("cuda", 1), ("cpu", 0)], tasks, Link::default());
        let unlimited = heft(&p, cost).unwrap();
        assert_eq!(
            unlimited.unit,
            vec![0, 0, 0, 0, 0],
            "no limit: all on the GPU"
        );

        p.domain_limits = vec![None, Some(8 << 30)];
        let placed = heft(&p, cost).unwrap();
        let on_gpu = placed.unit[1..].iter().filter(|&&u| u == 0).count();
        assert_eq!(on_gpu, 2, "{:?}", placed.unit);
        assert!(p.fits(&placed.unit));

        // No room anywhere: the error names the task and each domain's room.
        p.domain_limits = vec![Some(1 << 30), Some(1 << 30)];
        let err = heft(&p, cost).unwrap_err().to_string();
        assert!(
            err.contains("has 3.00 GiB of weights") && err.contains("TEENY_MEMORY"),
            "{err}"
        );
    }

    #[test]
    fn test_two_units_in_one_domain_share_its_limit() {
        // The K3's groups share DRAM: 5 GiB of weights don't fit its 4 GiB on either.
        let layer = |name: &str| Task {
            param_bytes: 2 << 30,
            ..sized(name, &[0], 0)
        };
        let tasks = vec![owner("in", 0), layer("a"), layer("b"), layer("c")];
        let costs = [[0.0, 0.0], [10.0, 10.0], [10.0, 10.0], [10.0, 10.0]];
        let mut p = problem(tasks);
        p.domain_limits = vec![Some(4 << 30)];
        let err = heft(&p, |t, u| Some(costs[t][u])).unwrap_err().to_string();
        assert!(err.contains("c has 2.00 GiB"), "{err}");
    }

    #[test]
    fn test_single_variant_node_stays_on_that_unit() {
        // b runs only on a100: the other cost is infinite, and the rank stays finite.
        let p = problem(vec![task("a", &[]), task("b", &[0]), task("c", &[1])]);
        let costs = [[100.0, 300.0], [f64::INFINITY, 900.0], [100.0, 300.0]];
        let placed = heft(&p, |t, u| Some(costs[t][u])).unwrap();
        assert_eq!(placed.unit[1], 1);
        assert!(placed.makespan().is_finite(), "{placed:?}");
    }

    #[test]
    fn test_independent_nodes_spread_over_units() {
        let p = problem(vec![task("a", &[]), task("b", &[]), task("c", &[0, 1])]);
        let placed = heft(&p, |_, _| Some(100.0)).unwrap();
        assert_ne!(placed.unit[0], placed.unit[1], "{placed:?}");
        assert!(placed.makespan() < 300.0, "{placed:?}");
    }

    #[test]
    fn test_pins_and_owners_win() {
        let mut tasks = vec![task("a", &[]), task("copy", &[0]), task("b", &[1])];
        tasks[0].constraint = Constraint::Pinned("a100".into());
        tasks[1].constraint = Constraint::Owner;
        let p = problem(tasks);
        // a100 is ten times slower, yet the pin holds; the copy stays on unit 0.
        let placed = heft(&p, |_, u| Some(if u == 1 { 1000.0 } else { 100.0 })).unwrap();
        assert_eq!(&placed.unit[..2], &[1, 0]);
        let mut bad = p.clone();
        bad.tasks[0].constraint = Constraint::Pinned("v3".into());
        let err = heft(&bad, |_, _| Some(1.0)).unwrap_err().to_string();
        assert!(err.contains("`v3`") && err.contains("x100, a100"), "{err}");
    }

    #[test]
    fn test_node_with_no_variant_anywhere_fails() {
        let p = problem(vec![task("lm_head", &[])]);
        let err = heft(&p, |_, _| None).unwrap_err().to_string();
        assert!(err.contains("lm_head"), "{err}");
    }

    fn key(kernel: &str, launch: usize) -> KernelKey {
        KernelKey {
            kernel: kernel.into(),
            launch,
            shapes: vec![vec![1, 8]],
            grid: [1, 1, 1],
        }
    }

    #[test]
    fn test_node_cost_sums_its_launches() {
        use crate::tune::{Fingerprint, Record};
        let dir = std::env::temp_dir().join(format!("teeny-place-cost-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let fingerprint = Fingerprint {
            chip: "test".into(),
            units: vec![("x100".into(), None, 1)],
            compiler: "test".into(),
        };
        let mut db = TuneDb::open(&dir, &fingerprint).unwrap();
        let record = |k: &KernelKey, ns: Option<u64>, invalid: Option<&str>| Record {
            unit: "x100".into(),
            key: k.clone(),
            median_ns: ns,
            p10_ns: ns,
            p90_ns: ns,
            runs: 1,
            invalid: invalid.map(Into::into),
        };
        let (k0, k1, k2) = (key("split", 0), key("split", 1), key("bad", 0));
        db.append(&[
            record(&k0, Some(300), None),
            record(&k1, Some(200), None),
            record(&k2, None, Some("disagrees")),
        ])
        .unwrap();
        assert_eq!(
            node_cost(&db, "x100", &[k0.clone(), k1.clone()]),
            Some(500.0)
        );
        assert_eq!(node_cost(&db, "x100", &[k0.clone(), k2]), None);
        assert_eq!(node_cost(&db, "a100", &[k0]), None);
        assert_eq!(node_cost(&db, "a100", &[]), Some(0.0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn identity() -> GraphIdentity {
        GraphIdentity {
            nodes: vec![
                (String::new(), vec![vec![1, 8]], vec![]),
                ("abc".into(), vec![vec![1, 8], vec![1, 8]], vec![0]),
            ],
            units: vec!["x100".into(), "a100".into()],
            pins: Vec::new(),
            policy: "all".into(),
            memory: Vec::new(),
        }
    }

    #[test]
    fn test_a_memory_limit_changes_the_graph_hash() {
        let base = identity();
        let mut limited = identity();
        limited.memory = vec![("host".into(), 8 << 30)];
        let mut tighter = identity();
        tighter.memory = vec![("host".into(), 4 << 30)];
        assert_ne!(base.hash(), limited.hash());
        assert_ne!(limited.hash(), tighter.hash());
    }

    #[test]
    fn test_pins_change_the_graph_hash() {
        let mut pinned = identity();
        pinned.pins.push(("*linear*".into(), "a100".into()));
        assert_ne!(pinned.hash(), identity().hash());
        let mut units = identity();
        units.units.reverse();
        assert_ne!(units.hash(), identity().hash());
        let mut shapes = identity();
        shapes.nodes[1].1[0][0] = 16;
        assert_ne!(shapes.hash(), identity().hash());
        assert_eq!(identity().hash(), identity().hash());
    }

    #[test]
    fn test_plan_names_units() {
        let dir = std::env::temp_dir().join(format!("teeny-place-plan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let graph = identity().hash();
        let plan = Plan {
            format: PLAN_FORMAT,
            graph: graph.clone(),
            bucket: "rows=16".into(),
            units: identity().units,
            body: PlanBody::Placed {
                nodes: vec![PlacedNode {
                    node: 1,
                    unit: "a100".into(),
                    binary: "abc_spacemit-k3-a100_0123".into(),
                }],
                expected_ns: 1500,
            },
        };
        let path = plan.write(&dir).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"unit\": \"a100\""), "{text}");
        assert_eq!(
            Plan::read(&dir, &graph, "rows=16").unwrap(),
            Some(plan.clone())
        );
        assert_eq!(Plan::read(&dir, &graph, "rows=1").unwrap(), None);
        // Its binary isn't in the cache: refused.
        let err = plan.check_binaries(|_| false).unwrap_err().to_string();
        assert!(err.contains("abc_spacemit-k3-a100_0123"), "{err}");
        plan.check_binaries(|_| true).unwrap();
        // A sequential plan needs no binaries.
        let sequential = Plan {
            body: PlanBody::Sequential,
            ..plan
        };
        sequential.check_binaries(|_| false).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn timing(ns: u64) -> Timing {
        let d = Duration::from_nanos(ns);
        Timing {
            median: d,
            p10: d,
            p90: d,
            runs: 5,
        }
    }

    fn two_independent() -> (Problem, Vec<Vec<Option<f64>>>) {
        let p = problem(vec![task("a", &[]), task("b", &[]), task("c", &[0, 1])]);
        let costs = vec![vec![Some(100.0), Some(100.0)]; 3];
        (p, costs)
    }

    #[test]
    fn test_losing_plan_is_stored_as_sequential() {
        let (p, costs) = two_independent();
        let decision = keep_gate(
            &p,
            &costs,
            &KeepOptions::default(),
            &|| Duration::ZERO,
            &mut |placed| Ok(timing(if placed.is_some() { 500 } else { 100 })),
        )
        .unwrap();
        assert!(
            matches!(decision, Decision::Sequential { .. }),
            "{decision:?}"
        );
        let plan = decision
            .plan("g", "rows=1", &p.units, |_| unreachable!())
            .unwrap();
        let dir = std::env::temp_dir().join(format!("teeny-keep-seq-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        plan.write(&dir).unwrap();
        let read = Plan::read(&dir, "g", "rows=1").unwrap().unwrap();
        assert_eq!(read.body, PlanBody::Sequential);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_plan_within_noise_of_sequential_is_kept() {
        let (p, costs) = two_independent();
        let decision = keep_gate(
            &p,
            &costs,
            &KeepOptions::default(),
            &|| Duration::ZERO,
            &mut |placed| {
                Ok(match placed {
                    Some(_) => Timing {
                        p10: Duration::from_nanos(90),
                        p90: Duration::from_nanos(130),
                        ..timing(110)
                    },
                    None => timing(100),
                })
            },
        )
        .unwrap();
        assert!(matches!(decision, Decision::Placed { .. }), "{decision:?}");
    }

    #[test]
    fn test_budget_miss_writes_no_plan() {
        let (p, costs) = two_independent();
        let clock = std::cell::Cell::new(Duration::ZERO);
        let options = KeepOptions {
            rounds: 3,
            budget: Duration::from_millis(25),
        };
        let mut measured = 0;
        let decision = keep_gate(&p, &costs, &options, &|| clock.get(), &mut |_| {
            measured += 1;
            clock.set(clock.get() + Duration::from_millis(10));
            Ok(timing(100))
        })
        .unwrap();
        // Sequential at 10 ms, round 1 at 20 ms; round 2 would start past the budget.
        assert_eq!(measured, 3);
        let Decision::NoPlan(why) = &decision else {
            panic!("{decision:?}");
        };
        assert!(why.contains("budget") && why.contains("round 3"), "{why}");
        assert!(decision.plan("g", "b", &p.units, |_| Vec::new()).is_none());
    }

    #[test]
    fn test_third_round_keeps_the_fastest_measured_step() {
        let (p, costs) = two_independent();
        // A fake clock that advances a millisecond a measurement; the second round is the
        // fastest, so it's the one kept though a third ran after it.
        let clock = std::cell::Cell::new(Duration::ZERO);
        let steps = [400u64, 300, 150, 250];
        let mut i = 0;
        let decision = keep_gate(
            &p,
            &costs,
            &KeepOptions::default(),
            &|| clock.get(),
            &mut |_| {
                clock.set(clock.get() + Duration::from_millis(1));
                i += 1;
                Ok(timing(steps[i - 1]))
            },
        )
        .unwrap();
        assert_eq!(i, 4, "sequential and three rounds");
        match decision {
            Decision::Placed { round, step, .. } => {
                assert_eq!(round, 1);
                assert_eq!(step.median, Duration::from_nanos(150));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn test_contention_raises_overlapping_costs() {
        // Round 1 puts a and b on different units, overlapping; the measured step is about
        // three times what HEFT expected, so round 2 sees each dearer on the unit it shared
        // the step with, and tries another placement.
        let (p, costs) = two_independent();
        let mut placements = Vec::new();
        keep_gate(
            &p,
            &costs,
            &KeepOptions {
                rounds: 2,
                ..Default::default()
            },
            &|| Duration::ZERO,
            &mut |placed| {
                if let Some(placed) = placed {
                    placements.push(placed.unit.clone());
                }
                Ok(timing(if placed.is_some() { 600 } else { 1000 }))
            },
        )
        .unwrap();
        assert_ne!(placements[0][0], placements[0][1], "{placements:?}");
        assert_ne!(placements[1], placements[0], "{placements:?}");
    }

    #[test]
    fn test_placed_binaries_reads_every_plan() {
        let dir = std::env::temp_dir().join(format!("teeny-placed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let placed = |bucket: &str, binary: &str| Plan {
            format: PLAN_FORMAT,
            graph: "g".into(),
            bucket: bucket.into(),
            units: vec!["x100".into(), "a100".into()],
            body: PlanBody::Placed {
                nodes: vec![PlacedNode {
                    node: 1,
                    unit: "a100".into(),
                    binary: binary.into(),
                }],
                expected_ns: 1,
            },
        };
        placed("rows=16", "a.so").write(&dir).unwrap();
        placed("rows=1", "b.so").write(&dir).unwrap();
        Plan {
            body: PlanBody::Sequential,
            ..placed("rows=4", "c.so")
        }
        .write(&dir)
        .unwrap();
        let got = placed_binaries(&dir).unwrap();
        assert_eq!(got.into_iter().collect::<Vec<_>>(), vec!["a.so", "b.so"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
