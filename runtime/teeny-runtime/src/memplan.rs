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
//! A schedule's steps run in a fixed order, so each buffer it needs is live over a known
//! range of steps: an activation from the step that writes it to the last step that reads
//! it, a kernel's scratch for its own step. Two buffers may share bytes when their ranges
//! don't meet. [`plan`] places them, biggest first, each at the lowest offset clear of
//! every placed buffer whose range meets its own.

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
    let align = align.max(1);
    let round = |n: usize| n.div_ceil(align) * align;
    let mut order: Vec<usize> = (0..requests.len()).collect();
    // Biggest first, earliest first among equals, so the layout is the same every time.
    order.sort_by_key(|&i| (std::cmp::Reverse(requests[i].words), requests[i].first, i));

    let mut offsets = vec![0usize; requests.len()];
    let mut placed: Vec<usize> = Vec::with_capacity(requests.len());
    let mut words = 0;
    for i in order {
        let request = requests[i];
        let size = round(request.words.max(1));
        // The ranges taken, while `request` is live, sorted by offset.
        let mut taken: Vec<(usize, usize)> = placed
            .iter()
            .filter(|&&j| requests[j].meets(&request))
            .map(|&j| (offsets[j], offsets[j] + round(requests[j].words.max(1))))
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
        words = words.max(at + size);
        placed.push(i);
    }
    Plan { offsets, words }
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

    #[test]
    fn test_an_empty_request_still_gets_its_own_word() {
        let requests = [request(0, 0, 0), request(0, 0, 0)];
        let plan = plan(&requests, 1);
        assert_ne!(plan.offsets[0], plan.offsets[1]);
    }
}
