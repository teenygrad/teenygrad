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

/// A placement: each node's side, and what it costs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Placement {
    /// Each node's side, in the nodes' order.
    pub side: Vec<Side>,
    /// The total time, in ns, ops and copies.
    pub total_ns: f64,
    /// The bytes of weights on the GPU.
    pub gpu_bytes: u64,
    /// How many ops moved to the CPU to fit the budget, before refining.
    pub evicted: usize,
}

/// The placement [`place`] works on: sides, readers, and the running totals.
struct State<'n> {
    nodes: &'n [Node],
    link: Link,
    readers: Vec<Vec<usize>>,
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

    /// The values whose copies depend on node `n`'s side: its own and its inputs'.
    fn touched(&self, n: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(n).chain(self.nodes[n].preds.iter().copied())
    }

    /// How much the total changes if node `n` moves to the other side.
    fn delta(&mut self, n: usize) -> f64 {
        let from = self.side[n];
        let to = from.other();
        let before: f64 = self.touched(n).map(|v| self.value_ns(v)).sum();
        self.side[n] = to;
        let after: f64 = self.touched(n).map(|v| self.value_ns(v)).sum();
        self.side[n] = from;
        self.op_ns(n, to) - self.op_ns(n, from) + after - before
    }

    fn flip(&mut self, n: usize) {
        let bytes = self.nodes[n].param_bytes;
        match self.side[n] {
            Side::Gpu => self.gpu_bytes -= bytes,
            Side::Host => self.gpu_bytes += bytes,
        }
        self.side[n] = self.side[n].other();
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
    let side: Vec<Side> = nodes
        .iter()
        .map(|node| {
            if node.ns[0].is_some() {
                Side::Gpu
            } else {
                Side::Host
            }
        })
        .collect();
    let gpu_bytes = nodes
        .iter()
        .zip(&side)
        .filter(|(_, s)| **s == Side::Gpu)
        .map(|(node, _)| node.param_bytes)
        .sum();
    let mut state = State {
        nodes,
        link,
        readers,
        side,
        gpu_bytes,
    };

    // Fit the budget: the op that adds the least time per byte freed goes first.
    let mut evicted = 0;
    while state.gpu_bytes > budget {
        let mut best: Option<(f64, usize)> = None;
        for n in 0..nodes.len() {
            let node = &nodes[n];
            if state.side[n] != Side::Gpu || node.param_bytes == 0 || node.ns[1].is_none() {
                continue;
            }
            let per_byte = state.delta(n) / node.param_bytes as f64;
            if best.is_none_or(|(b, _)| per_byte < b) {
                best = Some((per_byte, n));
            }
        }
        let Some((_, n)) = best else {
            bail!(
                "the ops that can only run on the GPU hold {} of weights, over its budget of {}",
                crate::memory::gib(state.gpu_bytes),
                crate::memory::gib(budget)
            );
        };
        state.flip(n);
        evicted += 1;
    }

    // Refine: single moves that lower the total and keep to the budget.
    for _ in 0..16 {
        let mut moved = false;
        for n in 0..nodes.len() {
            let to = state.side[n].other();
            if nodes[n].ns[to.index()].is_none() {
                continue;
            }
            if to == Side::Gpu && state.gpu_bytes + nodes[n].param_bytes > budget {
                continue;
            }
            if state.delta(n) < -1e-9 {
                state.flip(n);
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
}
