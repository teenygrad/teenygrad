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

//! Placing a model's ops on a GPU and the host CPU under a GPU memory budget
//! (teenygrad#497): what to run on the CPU when the weights don't fit on the GPU.
//!
//! A [`crate::split::SplitModel`] runs its segments one after another, so a placement's
//! cost is its total time, not a makespan: every op's time on its side, times how often it
//! runs, plus a copy over the [`Link`] for each value read on the other side from where it
//! was computed, once per value and side. Feeds and the values returned come from and go
//! to host memory.
//!
//! The model may be several graphs (one per layer, run in turn), so the budget covers them
//! all, and an op's time counts as often as its graph runs: a layer run three times a token
//! is worth three times as much GPU per byte.
//!
//! [`place`] starts with every op on the GPU, then, while the GPU's weights are over the
//! budget, moves to the CPU the op that adds the least time per byte of weights it frees.
//! Then it moves single ops either way, weights or not, while that lowers the total and
//! stays within the budget: the glue around an op that moved follows it when the copies
//! cost more than running it on the other side.
//!
//! State a model keeps from run to run, such as a KV cache, stays in the memory of the side
//! whose ops use it ([`crate::state`]). Those ops are a [`Group`]: [`place_with_state`]
//! moves them together, charges no copy for the state, and counts its bytes against the
//! budget while it is on the GPU.

use std::collections::BTreeSet;

use anyhow::{Result, bail, ensure};

use crate::place::Link;

/// Which side an op runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// The GPU, whose memory has the budget.
    Gpu,
    /// The host CPU, in host memory with the feeds and outputs.
    Host,
}

impl Side {
    fn index(self) -> usize {
        match self {
            Side::Gpu => 0,
            Side::Host => 1,
        }
    }

    fn other(self) -> Self {
        match self {
            Side::Gpu => Side::Host,
            Side::Host => Side::Gpu,
        }
    }
}

/// One op, or one feed, of the model to place.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// What it is, for messages.
    pub name: String,
    /// The nodes it reads, by index; each comes before it.
    pub preds: Vec<usize>,
    /// Its time in ns on the GPU and on the CPU, per run; `None` where it can't run. A feed
    /// is `[None, Some(0.0)]`: it is in host memory.
    pub ns: [Option<f64>; 2],
    /// How many times it runs for each time the model's cost is counted: a layer's runs per
    /// token.
    pub runs: f64,
    /// The bytes of its weights, held on whichever side it runs.
    pub param_bytes: u64,
    /// The bytes of its output: what a copy to the other side moves.
    pub out_bytes: u64,
    /// Whether its value is returned to the host.
    pub output: bool,
}

impl Node {
    /// A feed of `out_bytes` bytes: a value in host memory, read `runs` times.
    pub fn feed(name: &str, out_bytes: u64, runs: f64) -> Self {
        Self {
            name: name.to_string(),
            preds: Vec::new(),
            ns: [None, Some(0.0)],
            runs,
            param_bytes: 0,
            out_bytes,
            output: false,
        }
    }
}

/// Ops that must run on one side because they share state, such as a layer's KV cache:
/// those that read it and those that compute its new rows
/// ([`crate::state::state_groups`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Group {
    /// The ops, by index. The inputs holding the state are not among them, nor among their
    /// [`Node::preds`]: reading state costs no copy.
    pub nodes: Vec<usize>,
    /// The bytes of the state, held on the side the ops run on: every copy of it the model
    /// keeps, such as one per run of a layer that runs several times a token.
    pub state_bytes: u64,
}

/// A placement: each node's side, and what it costs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Placement {
    /// Each node's side, in the nodes' order.
    pub side: Vec<Side>,
    /// The total time, in ns, ops and copies.
    pub total_ns: f64,
    /// The bytes of weights and state on the GPU.
    pub gpu_bytes: u64,
    /// How many ops moved to the CPU to fit the budget, before refining.
    pub evicted: usize,
}

/// The placement [`place`] works on: sides, readers, and the running totals.
struct State<'n> {
    nodes: &'n [Node],
    link: Link,
    readers: Vec<Vec<usize>>,
    /// What moves as one: each group's ops, and every other node alone.
    units: Vec<Group>,
    side: Vec<Side>,
    gpu_bytes: u64,
}

impl State<'_> {
    /// Node `n`'s own time on side `s`, counted `runs` times.
    fn op_ns(&self, n: usize, s: Side) -> f64 {
        let node = &self.nodes[n];
        node.ns[s.index()].map_or(f64::INFINITY, |ns| ns * node.runs)
    }

    /// What value `v` costs to copy: once to each side other than its own that reads it,
    /// the host counting as a reader of a value returned.
    fn value_ns(&self, v: usize) -> f64 {
        let node = &self.nodes[v];
        let own = self.side[v];
        let mut to = [false; 2];
        for &r in &self.readers[v] {
            to[self.side[r].index()] = true;
        }
        if node.output {
            to[Side::Host.index()] = true;
        }
        let copies = (0..2).filter(|&s| to[s] && s != own.index()).count();
        copies as f64 * self.link.copy_ns(node.out_bytes) * node.runs
    }

    /// The side unit `u` is on.
    fn unit_side(&self, u: usize) -> Side {
        self.side[self.units[u].nodes[0]]
    }

    /// Whether every op of unit `u` can run on side `s`.
    fn can_run(&self, u: usize, s: Side) -> bool {
        let runs = |&n: &usize| self.nodes[n].ns[s.index()].is_some();
        self.units[u].nodes.iter().all(runs)
    }

    /// The bytes unit `u` holds on its side: weights and state.
    fn unit_bytes(&self, u: usize) -> u64 {
        let unit = &self.units[u];
        let weights: u64 = unit.nodes.iter().map(|&n| self.nodes[n].param_bytes).sum();
        weights + unit.state_bytes
    }

    /// The values whose copies depend on unit `u`'s side: its ops' own and their inputs'.
    fn touched(&self, u: usize) -> BTreeSet<usize> {
        let ops = self.units[u].nodes.iter();
        ops.flat_map(|&n| std::iter::once(n).chain(self.nodes[n].preds.iter().copied()))
            .collect()
    }

    fn set_side(&mut self, u: usize, side: Side) {
        for &n in &self.units[u].nodes {
            self.side[n] = side;
        }
    }

    /// How much the total changes if unit `u` moves to the other side.
    fn delta(&mut self, u: usize) -> f64 {
        let from = self.unit_side(u);
        let to = from.other();
        let touched = self.touched(u);
        let copies = |state: &Self| -> f64 { touched.iter().map(|&v| state.value_ns(v)).sum() };
        let before = copies(self);
        self.set_side(u, to);
        let after = copies(self);
        self.set_side(u, from);
        let ops = self.units[u].nodes.iter();
        let run: f64 = ops.map(|&n| self.op_ns(n, to) - self.op_ns(n, from)).sum();
        run + after - before
    }

    fn flip(&mut self, u: usize) {
        let bytes = self.unit_bytes(u);
        let from = self.unit_side(u);
        match from {
            Side::Gpu => self.gpu_bytes -= bytes,
            Side::Host => self.gpu_bytes += bytes,
        }
        self.set_side(u, from.other());
    }

    fn total(&self) -> f64 {
        (0..self.nodes.len())
            .map(|n| self.op_ns(n, self.side[n]) + self.value_ns(n))
            .sum()
    }
}

/// Places `nodes` on the GPU and the host so the GPU holds at most `budget` bytes of
/// weights, copying over `link`. See the module docs.
///
/// Fails naming an op that runs on neither side, and when the ops that can only run on the
/// GPU hold more than the budget.
pub fn place(nodes: &[Node], budget: u64, link: Link) -> Result<Placement> {
    place_with_state(nodes, &[], budget, link)
}

/// [`place`], keeping the ops of each of `groups` on one side with the state they share,
/// whose bytes count against the budget too.
///
/// Fails, too, for a group whose ops can't all run on one side, and for groups with an op in
/// common.
pub fn place_with_state(
    nodes: &[Node],
    groups: &[Group],
    budget: u64,
    link: Link,
) -> Result<Placement> {
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (n, node) in nodes.iter().enumerate() {
        ensure!(
            node.ns.iter().any(Option::is_some),
            "{} runs on neither the GPU nor the CPU",
            node.name
        );
        for &p in &node.preds {
            ensure!(
                p < n,
                "{} reads node {p}, which doesn't come before it",
                node.name
            );
            readers[p].push(n);
        }
    }
    let mut grouped = vec![false; nodes.len()];
    let mut units: Vec<Group> = Vec::with_capacity(nodes.len());
    for group in groups.iter().filter(|g| !g.nodes.is_empty()) {
        for &n in &group.nodes {
            ensure!(
                n < nodes.len() && !grouped[n],
                "node {n} is in two groups that share state, or isn't one of the {} nodes",
                nodes.len()
            );
            grouped[n] = true;
        }
        units.push(group.clone());
    }
    units.extend((0..nodes.len()).filter(|&n| !grouped[n]).map(|n| Group {
        nodes: vec![n],
        state_bytes: 0,
    }));
    // In the nodes' order, so the passes below visit ops as they run.
    units.sort_by_key(|unit| unit.nodes.iter().copied().min());

    let mut state = State {
        nodes,
        link,
        readers,
        units,
        side: vec![Side::Host; nodes.len()],
        gpu_bytes: 0,
    };
    for u in 0..state.units.len() {
        if state.can_run(u, Side::Gpu) {
            state.flip(u);
        } else {
            ensure!(
                state.can_run(u, Side::Host),
                "the ops that share the state of {} can't all run on the GPU, nor all on the CPU",
                nodes[state.units[u].nodes[0]].name
            );
        }
    }

    // Fit the budget: what adds the least time per byte freed goes first.
    let mut evicted = 0;
    while state.gpu_bytes > budget {
        let mut best: Option<(f64, usize)> = None;
        for u in 0..state.units.len() {
            let bytes = state.unit_bytes(u);
            if state.unit_side(u) != Side::Gpu || bytes == 0 || !state.can_run(u, Side::Host) {
                continue;
            }
            let per_byte = state.delta(u) / bytes as f64;
            if best.is_none_or(|(b, _)| per_byte < b) {
                best = Some((per_byte, u));
            }
        }
        let Some((_, u)) = best else {
            bail!(
                "the ops that can only run on the GPU hold {} of weights and state, over its \
                 budget of {}",
                crate::memory::gib(state.gpu_bytes),
                crate::memory::gib(budget)
            );
        };
        state.flip(u);
        evicted += state.units[u].nodes.len();
    }

    // Refine: moves that lower the total and keep to the budget.
    for _ in 0..16 {
        let mut moved = false;
        for u in 0..state.units.len() {
            let to = state.unit_side(u).other();
            if !state.can_run(u, to) {
                continue;
            }
            if to == Side::Gpu && state.gpu_bytes + state.unit_bytes(u) > budget {
                continue;
            }
            if state.delta(u) < -1e-9 {
                state.flip(u);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }

    Ok(Placement {
        total_ns: state.total(),
        gpu_bytes: state.gpu_bytes,
        side: state.side,
        evicted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    /// A link where a copy costs 1 µs.
    fn cheap() -> Link {
        Link {
            latency_ns: 1_000.0,
            bytes_per_ns: 1e12,
        }
    }

    fn op(name: &str, preds: &[usize], gpu: f64, cpu: f64, runs: f64, mb: u64) -> Node {
        Node {
            name: name.to_string(),
            preds: preds.to_vec(),
            ns: [Some(gpu), Some(cpu)],
            runs,
            param_bytes: mb * MB,
            out_bytes: 4,
            output: false,
        }
    }

    #[test]
    fn test_everything_stays_on_the_gpu_when_it_fits() {
        let nodes = [
            Node::feed("x", 4, 1.0),
            op("a", &[0], 1.0, 10.0, 1.0, 100),
            op("b", &[1], 1.0, 10.0, 1.0, 100),
        ];
        let placed = place(&nodes, 200 * MB, cheap()).unwrap();
        assert_eq!(placed.side, [Side::Host, Side::Gpu, Side::Gpu]);
        assert_eq!(placed.evicted, 0);
    }

    #[test]
    fn test_the_op_costing_least_time_per_byte_moves_first() {
        // Two independent experts of 100 MB each, one of which loses 1 µs on the CPU and
        // the other 50 µs; a budget for one of them.
        let nodes = [
            Node::feed("x", 4, 1.0),
            op("cheap_on_cpu", &[0], 1_000.0, 2_000.0, 1.0, 100),
            op("dear_on_cpu", &[0], 1_000.0, 51_000.0, 1.0, 100),
        ];
        let placed = place(&nodes, 100 * MB, cheap()).unwrap();
        assert_eq!(placed.side[1], Side::Host);
        assert_eq!(placed.side[2], Side::Gpu);
        assert!(placed.gpu_bytes <= 100 * MB);
    }

    #[test]
    fn test_an_op_run_three_times_is_worth_three_times_the_gpu() {
        // The same op in a layer run once and in one run three times: the first moves.
        let nodes = [
            Node::feed("x", 4, 1.0),
            op("once", &[0], 1_000.0, 5_000.0, 1.0, 100),
            op("thrice", &[0], 1_000.0, 5_000.0, 3.0, 100),
        ];
        let placed = place(&nodes, 100 * MB, cheap()).unwrap();
        assert_eq!(placed.side[1], Side::Host);
        assert_eq!(placed.side[2], Side::Gpu);
    }

    #[test]
    fn test_more_bytes_freed_for_the_same_time_moves_first() {
        // Equal losses on the CPU; the one freeing 300 MB goes, not the one freeing 100.
        let nodes = [
            Node::feed("x", 4, 1.0),
            op("small", &[0], 1_000.0, 3_000.0, 1.0, 100),
            op("big", &[0], 1_000.0, 3_000.0, 1.0, 300),
        ];
        let placed = place(&nodes, 150 * MB, cheap()).unwrap();
        assert_eq!(placed.side[2], Side::Host);
        assert_eq!(placed.side[1], Side::Gpu);
    }

    #[test]
    fn test_weightless_glue_follows_its_neighbours_to_the_cpu() {
        // gate -> act -> down, the weights in gate and down. With both on the CPU, the
        // activation between them is cheaper there than copying twice for it.
        let link = Link {
            latency_ns: 10_000.0,
            bytes_per_ns: 10.0,
        };
        let nodes = [
            Node::feed("x", 4, 1.0),
            op("gate", &[0], 1_000.0, 2_000.0, 1.0, 100),
            op("act", &[1], 100.0, 500.0, 1.0, 0),
            op("down", &[2], 1_000.0, 2_000.0, 1.0, 100),
        ];
        let placed = place(&nodes, 0, link).unwrap();
        assert_eq!(placed.side[1..], [Side::Host; 3]);
    }

    #[test]
    fn test_an_op_only_the_gpu_runs_over_the_budget_fails() {
        let mut gpu_only = op("gpu_only", &[0], 1.0, 1.0, 1.0, 100);
        gpu_only.ns[1] = None;
        let nodes = [Node::feed("x", 4, 1.0), gpu_only];
        let err = place(&nodes, 50 * MB, cheap()).unwrap_err().to_string();
        assert!(err.contains("over its budget"), "{err}");
    }

    fn group(nodes: &[usize], mb: u64) -> Group {
        Group {
            nodes: nodes.to_vec(),
            state_bytes: mb * MB,
        }
    }

    #[test]
    fn test_ops_that_share_state_move_together() {
        // Alone, only `k` would move: the CPU runs it as fast, and it holds the weights.
        let nodes = [
            Node::feed("x", 4, 1.0),
            op("k", &[0], 1_000.0, 1_000.0, 1.0, 100),
            op("attention", &[1], 1_000.0, 20_000.0, 1.0, 0),
            op("mlp", &[2], 1_000.0, 90_000.0, 1.0, 100),
        ];
        let alone = place(&nodes, 100 * MB, cheap()).unwrap();
        assert_eq!(alone.side[1..], [Side::Host, Side::Gpu, Side::Gpu]);
        let groups = [group(&[1, 2], 0)];
        let placed = place_with_state(&nodes, &groups, 100 * MB, cheap()).unwrap();
        assert_eq!(placed.side[1..], [Side::Host, Side::Host, Side::Gpu]);
        assert_eq!(placed.evicted, 2);
    }

    #[test]
    fn test_state_counts_against_the_budget_and_leaves_with_its_ops() {
        // The weights fit; the weights and the cache don't. The attention holds no
        // weights, so only its cache makes it worth moving.
        let nodes = [
            Node::feed("x", 4, 1.0),
            op("attention", &[0], 1_000.0, 2_000.0, 1.0, 0),
            op("mlp", &[1], 1_000.0, 90_000.0, 1.0, 100),
        ];
        let groups = [group(&[1], 50)];
        let fits = place_with_state(&nodes, &groups, 150 * MB, cheap()).unwrap();
        assert_eq!(fits.side[1], Side::Gpu);
        assert_eq!(fits.gpu_bytes, 150 * MB);
        let over = place_with_state(&nodes, &groups, 149 * MB, cheap()).unwrap();
        assert_eq!(over.side[1..], [Side::Host, Side::Gpu]);
        assert_eq!(over.gpu_bytes, 100 * MB);
    }

    #[test]
    fn test_an_op_stays_on_the_gpu_when_its_state_is_no_feed() {
        // Uploading a 100 MB cache each run costs more than running on the CPU; kept on the
        // GPU as state, it costs nothing.
        let link = Link {
            latency_ns: 1_000.0,
            bytes_per_ns: 10.0,
        };
        let mut attention = op("attention", &[0, 1], 1_000.0, 1_000_000.0, 1.0, 0);
        let nodes = [
            Node::feed("x", 4, 1.0),
            Node::feed("cache", 100 * MB, 1.0),
            attention.clone(),
        ];
        let fed = place(&nodes, 200 * MB, link).unwrap();
        assert_eq!(fed.side[2], Side::Host);
        attention.preds = vec![0];
        let nodes = [nodes[0].clone(), attention];
        let kept = place_with_state(&nodes, &[group(&[1], 100)], 200 * MB, link).unwrap();
        assert_eq!(kept.side[1], Side::Gpu);
    }

    #[test]
    fn test_a_group_that_no_side_can_run_whole_fails() {
        let (mut a, mut b) = (
            op("a", &[0], 1.0, 1.0, 1.0, 1),
            op("b", &[0], 1.0, 1.0, 1.0, 1),
        );
        a.ns[0] = None;
        b.ns[1] = None;
        let nodes = [Node::feed("x", 4, 1.0), a, b];
        assert!(place(&nodes, 10 * MB, cheap()).is_ok());
        let err = place_with_state(&nodes, &[group(&[1, 2], 1)], 10 * MB, cheap());
        assert!(err.unwrap_err().to_string().contains("share the state"));
        let twice = [group(&[1], 1), group(&[1], 1)];
        assert!(place_with_state(&nodes, &twice, 10 * MB, cheap()).is_err());
    }
}
