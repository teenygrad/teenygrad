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

//! Static memory plans: where in one arena each buffer of a schedule lives.
//!
//! A schedule on one unit runs its steps in a fixed order, so each buffer it needs is live
//! over a known range of steps: an activation from the step that writes it to the last step
//! that reads it, a kernel's scratch for its own step. Two buffers may share bytes when
//! their ranges don't meet. [`plan`] places them, biggest first, each at the lowest offset
//! clear of every placed buffer whose range meets its own.
//!
//! A schedule on several units ([`HappensBefore`]) runs its lanes at once, so a step's
//! position says nothing about another lane's. There two buffers share bytes only when every
//! node using the first (its writer and readers) happens before the second's writer, or the
//! other way round: [`plan_with`] places them with that test. The planner adds no waits to
//! make an order, so it never makes a cycle of them: two buffers it can't order keep bytes
//! of their own.

/// A buffer a schedule needs: `words` 32-bit words, live from step `first` to step `last`,
/// both included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Request {
    pub(crate) words: usize,
    pub(crate) first: usize,
    pub(crate) last: usize,
}

impl Request {
    /// Whether this buffer and `other` are live at some step together.
    fn meets(&self, other: &Request) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

/// Where each buffer lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Each request's offset into the arena, in words, in the order they were given.
    pub(crate) offsets: Vec<usize>,
    /// The arena's size in words: the most any step has live, plus what fragmentation
    /// costs.
    pub(crate) words: usize,
}

/// Places `requests` in one arena, each at a multiple of `align` words, so that no two
/// live at the same step overlap.
pub(crate) fn plan(requests: &[Request], align: usize) -> Plan {
    let words: Vec<usize> = requests.iter().map(|r| r.words).collect();
    let firsts: Vec<usize> = requests.iter().map(|r| r.first).collect();
    plan_with(&words, &firsts, align, |i, j| {
        requests[i].meets(&requests[j])
    })
}

/// Places buffers of `words` words in one arena, each at a multiple of `align` words, so
/// that no two that `conflict` overlap. `order` breaks ties between equal sizes, so the
/// layout is the same every time.
pub(crate) fn plan_with(
    words: &[usize],
    order: &[usize],
    align: usize,
    conflict: impl Fn(usize, usize) -> bool,
) -> Plan {
    let align = align.max(1);
    let round = |n: usize| n.div_ceil(align) * align;
    let sizes: Vec<usize> = words.iter().map(|&w| round(w.max(1))).collect();
    let mut by_size: Vec<usize> = (0..words.len()).collect();
    // Biggest first, earliest first among equals.
    by_size.sort_by_key(|&i| (std::cmp::Reverse(words[i]), order[i], i));

    let mut offsets = vec![0usize; words.len()];
    let mut placed: Vec<usize> = Vec::with_capacity(words.len());
    let mut total = 0;
    for i in by_size {
        let size = sizes[i];
        // The ranges taken by buffers that conflict with this one, sorted by offset.
        let mut taken: Vec<(usize, usize)> = placed
            .iter()
            .filter(|&&j| conflict(i, j))
            .map(|&j| (offsets[j], offsets[j] + sizes[j]))
            .collect();
        taken.sort_unstable();
        let mut at = 0;
        for (start, end) in taken {
            if at + size <= start {
                break;
            }
            at = at.max(end);
        }
        offsets[i] = at;
        total = total.max(at + size);
        placed.push(i);
    }
    Plan {
        offsets,
        words: total,
    }
}

/// Which nodes of a schedule on several units finish before which others start: a node
/// happens before the nodes after it in its lane, and before the first reader of its output
/// in each other lane, which waits for it; and so on along those edges.
pub(crate) struct HappensBefore {
    /// Each node's index in `before`.
    index: std::collections::HashMap<usize, usize>,
    /// For each node, a bit per node it happens before.
    before: Vec<Vec<u64>>,
}

impl HappensBefore {
    /// From `lanes`, each lane's nodes in the order it runs them, and the edges between
    /// lanes, producer to the consumer that waits for it.
    pub(crate) fn new(lanes: &[Vec<usize>], waits: &[(usize, usize)]) -> Self {
        let nodes: Vec<usize> = lanes.iter().flatten().copied().collect();
        let index: std::collections::HashMap<usize, usize> =
            nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect();
        let n = nodes.len();
        let mut next: Vec<Vec<usize>> = vec![Vec::new(); n];
        for lane in lanes {
            for pair in lane.windows(2) {
                next[index[&pair[0]]].push(index[&pair[1]]);
            }
        }
        for (from, to) in waits {
            next[index[from]].push(index[to]);
        }
        // Reachability, each node's set the union of its successors' and theirs; a node's
        // successors are finished first in a post-order walk, the graph having no cycles.
        let blocks = n.div_ceil(64);
        let mut before = vec![vec![0u64; blocks]; n];
        let mut done = vec![false; n];
        for start in 0..n {
            let mut stack = vec![(start, 0usize)];
            while let Some((v, k)) = stack.pop() {
                if done[v] {
                    continue;
                }
                if let Some(&w) = next[v].get(k) {
                    stack.push((v, k + 1));
                    if !done[w] {
                        stack.push((w, 0));
                    }
                    continue;
                }
                let mut set = vec![0u64; blocks];
                for &w in &next[v] {
                    set[w / 64] |= 1 << (w % 64);
                    for (a, b) in set.iter_mut().zip(&before[w]) {
                        *a |= b;
                    }
                }
                before[v] = set;
                done[v] = true;
            }
        }
        Self { index, before }
    }

    /// Whether node `a` finishes before node `b` starts. `None` stands for the end of the
    /// replay, which every node happens before.
    pub(crate) fn before(&self, a: usize, b: Option<usize>) -> bool {
        let Some(b) = b else {
            return true;
        };
        let (Some(&a), Some(&b)) = (self.index.get(&a), self.index.get(&b)) else {
            return false;
        };
        self.before[a][b / 64] & (1 << (b % 64)) != 0
    }

    /// Whether a buffer written by `writer_a` and used by `users_a` (`None` for the end of
    /// the replay, an output read back) may share bytes with one written by `writer_b` and
    /// used by `users_b`: every use of one finishes before the other is written.
    pub(crate) fn disjoint(
        &self,
        (writer_a, users_a): (usize, &[Option<usize>]),
        (writer_b, users_b): (usize, &[Option<usize>]),
    ) -> bool {
        let all_before = |users: &[Option<usize>], writer: usize| {
            users.iter().all(|u| match u {
                Some(u) => self.before(*u, Some(writer)),
                None => false,
            })
        };
        all_before(users_a, writer_b) || all_before(users_b, writer_a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(words: usize, first: usize, last: usize) -> Request {
        Request { words, first, last }
    }

    /// Whether any two requests live at the same step share a word.
    fn aliases(requests: &[Request], plan: &Plan) -> bool {
        (0..requests.len()).any(|i| {
            (0..i).any(|j| {
                requests[i].meets(&requests[j])
                    && plan.offsets[i] < plan.offsets[j] + requests[j].words
                    && plan.offsets[j] < plan.offsets[i] + requests[i].words
            })
        })
    }

    #[test]
    fn test_chain_reuses_storage() {
        // a -> b -> c -> d: each read only by the next, so two buffers' worth suffice.
        let requests = [
            request(100, 0, 1),
            request(100, 1, 2),
            request(100, 2, 3),
            request(100, 3, 3),
        ];
        let plan = plan(&requests, 1);
        assert!(!aliases(&requests, &plan));
        assert_eq!(plan.words, 200);
    }

    #[test]
    fn test_diamond_does_not_alias_live_branches() {
        // x feeds b and c, both read by d: x, b and c are live together at step 2.
        let requests = [
            request(64, 0, 2),
            request(32, 1, 3),
            request(32, 2, 3),
            request(16, 3, 3),
        ];
        let plan = plan(&requests, 1);
        assert!(!aliases(&requests, &plan));
        assert!(plan.words >= 128, "{plan:?}");
    }

    #[test]
    fn test_offsets_are_aligned_and_sizes_rounded() {
        let requests = [request(3, 0, 0), request(5, 0, 0), request(1, 1, 1)];
        let plan = plan(&requests, 64);
        assert!(plan.offsets.iter().all(|o| o % 64 == 0), "{plan:?}");
        assert!(!aliases(&requests, &plan));
        assert_eq!(plan.words, 128);
    }

    /// Plans buffers `(words, writer, users)` on `lanes` with `waits`, and returns their
    /// offsets and the arena's size.
    fn plan_lanes(
        lanes: &[Vec<usize>],
        waits: &[(usize, usize)],
        buffers: &[(usize, usize, Vec<Option<usize>>)],
    ) -> Plan {
        let hb = HappensBefore::new(lanes, waits);
        let words: Vec<usize> = buffers.iter().map(|b| b.0).collect();
        let order: Vec<usize> = buffers.iter().map(|b| b.1).collect();
        plan_with(&words, &order, 1, |i, j| {
            let (a, b) = (&buffers[i], &buffers[j]);
            !hb.disjoint((a.1, &a.2), (b.1, &b.2))
        })
    }

    #[test]
    fn test_chain_across_two_lanes_reuses_storage() {
        // 1 (lane 0) -> 2 (lane 1) -> 3 (lane 0) -> 4 (lane 1), each read by the next:
        // node 1's output is read by 2, which happens before 3 writes, and so on.
        let lanes = [vec![1, 3], vec![2, 4]];
        let waits = [(1, 2), (2, 3), (3, 4)];
        let buffers = [
            (100, 1, vec![Some(1), Some(2)]),
            (100, 2, vec![Some(2), Some(3)]),
            (100, 3, vec![Some(3), Some(4)]),
            (100, 4, vec![Some(4), None]),
        ];
        let plan = plan_lanes(&lanes, &waits, &buffers);
        assert_eq!(plan.words, 200, "{plan:?}");
        assert_eq!(plan.offsets[0], plan.offsets[2]);
    }

    #[test]
    fn test_diamond_on_two_lanes_does_not_alias_live_branches() {
        // 1 (lane 0) feeds 2 (lane 1) and 3 (lane 0), both read by 4 (lane 0): 2 and 3 run
        // at the same time, so their outputs can't share, nor share with 1's until both
        // have read it.
        let lanes = [vec![1, 3, 4], vec![2]];
        let waits = [(1, 2), (2, 4)];
        let buffers = [
            (64, 1, vec![Some(1), Some(2), Some(3)]),
            (32, 2, vec![Some(2), Some(4)]),
            (32, 3, vec![Some(3), Some(4)]),
            (16, 4, vec![Some(4), None]),
        ];
        let plan = plan_lanes(&lanes, &waits, &buffers);
        let overlap = |i: usize, j: usize| {
            plan.offsets[i] < plan.offsets[j] + buffers[j].0
                && plan.offsets[j] < plan.offsets[i] + buffers[i].0
        };
        assert!(
            !overlap(1, 2) && !overlap(0, 1) && !overlap(0, 2),
            "{plan:?}"
        );
        // Node 4's output may take node 1's bytes: both readers of 1 happen before 4.
        assert!(plan.words <= 128, "{plan:?}");
    }

    #[test]
    fn test_cycle_keeps_two_buffers() {
        // Two lanes with no edge between them: neither's buffer can be ordered after the
        // other's, and adding a wait each way would make a cycle, so they keep two.
        let lanes = [vec![1, 3], vec![2, 4]];
        let buffers = [
            (50, 1, vec![Some(1), Some(3)]),
            (50, 2, vec![Some(2), Some(4)]),
        ];
        let plan = plan_lanes(&lanes, &[], &buffers);
        assert_eq!(plan.words, 100, "{plan:?}");
    }

    #[test]
    fn test_happens_before_follows_lanes_and_waits() {
        let hb = HappensBefore::new(&[vec![1, 3], vec![2, 4]], &[(1, 4)]);
        assert!(hb.before(1, Some(3)) && hb.before(1, Some(4)) && hb.before(2, Some(4)));
        assert!(!hb.before(2, Some(3)) && !hb.before(3, Some(4)) && !hb.before(4, Some(1)));
        assert!(!hb.before(1, Some(1)));
        assert!(hb.before(4, None));
    }

    #[test]
    fn test_an_empty_request_still_gets_its_own_word() {
        let requests = [request(0, 0, 0), request(0, 0, 0)];
        let plan = plan(&requests, 1);
        assert_ne!(plan.offsets[0], plan.offsets[1]);
    }
}
