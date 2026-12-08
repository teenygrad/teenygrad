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

//! Kernel tuning (teenygrad#356): timing each of a model's kernels on each unit, for
//! placement to choose between them.
//!
//! A model launches far fewer distinct kernels than it makes launches, since its layers
//! repeat: [`KernelKey`] names one, and [`KernelKeys`] collects a model's.

use std::collections::BTreeSet;

/// One kernel launch as the tuner times it: the kernel, which of its node's launches it is,
/// the shapes of its inputs and output, and its grid. What changes from step to step (a
/// past length, say) isn't part of it, so one key times every step.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KernelKey {
    /// The kernel's id: a hash of its source, the same on every unit.
    pub kernel: String,
    /// Which of its node's launches this is.
    pub launch: usize,
    /// The node's input shapes, then its output's.
    pub shapes: Vec<Vec<usize>>,
    /// The launch's grid.
    pub grid: [u32; 3],
}

/// A model's kernel launches, by node ([`crate::model::RuntimeModel::kernel_keys`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelKeys {
    /// Each node with a kernel, in the order a run launches them, and its launches' keys.
    /// A node with several launches costs the sum of its keys.
    pub nodes: Vec<(usize, Vec<KernelKey>)>,
}

impl KernelKeys {
    /// Every key once, in order.
    pub fn distinct(&self) -> BTreeSet<&KernelKey> {
        self.nodes.iter().flat_map(|(_, keys)| keys).collect()
    }

    /// Every launch, counting repeats.
    pub fn launches(&self) -> usize {
        self.nodes.iter().map(|(_, keys)| keys.len()).sum()
    }
}

use anyhow::{Result, bail};
use teeny_core::model::{IndexWords, InputDist, RuntimeOp};

/// A small, seeded generator: bench inputs are random but the same every run.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// A generator started from `seed`.
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    /// The next 64 random bits (splitmix64).
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A float in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A draw from N(0, 1), by Box-Muller.
    pub fn normal(&mut self) -> f32 {
        let u = self.unit().max(f32::MIN_POSITIVE);
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }

    /// A whole number in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
}

/// `words` 32-bit words of values drawn from `dist`.
pub fn bench_values(dist: InputDist, words: usize, rng: &mut Rng) -> Vec<f32> {
    match dist {
        InputDist::Uniform => (0..words).map(|_| rng.normal()).collect(),
        InputDist::Scaled { std } => (0..words).map(|_| rng.normal() * std).collect(),
        InputDist::Bounded { max, words: how } => match how {
            IndexWords::F32 => (0..words).map(|_| rng.below(max) as f32).collect(),
            IndexWords::I32 => (0..words)
                .map(|_| f32::from_bits(rng.below(max) as u32))
                .collect(),
            IndexWords::I64 => (0..words)
                .map(|w| {
                    // Low word an index, high word zero.
                    let low = rng.below(max) as u32;
                    f32::from_bits(if w % 2 == 0 { low } else { 0 })
                })
                .collect(),
        },
        InputDist::Routing { experts, top_k } => {
            let row = 2 * top_k.max(1);
            let mut out = Vec::with_capacity(words);
            while out.len() < words {
                let weights: Vec<f32> = (0..top_k).map(|_| 0.05 + rng.unit()).collect();
                let sum: f32 = weights.iter().sum();
                out.extend(weights.iter().map(|w| w / sum));
                // Distinct ids, as a top-k choice gives.
                let mut ids: Vec<usize> = Vec::with_capacity(top_k);
                while ids.len() < top_k.min(experts) {
                    let id = rng.below(experts);
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                ids.resize(top_k, 0);
                out.extend(ids.iter().map(|&id| id as f32));
            }
            out.truncate(words);
            debug_assert!(words.is_multiple_of(row) || words < row);
            out
        }
        InputDist::Bytes => (0..words)
            .map(|_| f32::from_bits(rng.next_u64() as u32))
            .collect(),
        InputDist::ScalesE8M0 => (0..words)
            .map(|_| {
                // E8M0: a biased exponent, 124..=130 for 2^-3..2^3.
                let byte = |r: &mut Rng| (124 + r.below(7)) as u32;
                let word = byte(rng) | byte(rng) << 8 | byte(rng) << 16 | byte(rng) << 24;
                f32::from_bits(word)
            })
            .collect(),
        InputDist::ScalesE4M3 => (0..words)
            .map(|_| {
                // E4M3: sign 0, exponent 5..=9 around the bias of 7, any mantissa: finite,
                // normal, within 2^-2..2^3.
                let byte = |r: &mut Rng| ((5 + r.below(5)) << 3 | r.below(8)) as u32;
                let word = byte(rng) | byte(rng) << 8 | byte(rng) << 16 | byte(rng) << 24;
                f32::from_bits(word)
            })
            .collect(),
    }
}

/// Random inputs for one op, a vector per slot of `slot_words` words, activation inputs
/// first and then parameters, drawn from what [`RuntimeOp::bench_input`] asks for. Fails,
/// naming the op (`name`), when an index slot ([`RuntimeOp::index_slots`]) keeps a float
/// distribution: random floats would index out of bounds.
pub fn bench_slots(
    op: &dyn RuntimeOp,
    name: &str,
    slot_words: &[usize],
    rng: &mut Rng,
) -> Result<Vec<Vec<f32>>> {
    for &slot in op.index_slots() {
        if matches!(
            op.bench_input(slot),
            InputDist::Uniform | InputDist::Scaled { .. }
        ) {
            bail!(
                "{name} reads indices from input slot {slot} but gives it a float \
                 distribution: override RuntimeOp::bench_input for that slot, so a tune \
                 doesn't index out of bounds"
            );
        }
    }
    Ok(slot_words
        .iter()
        .enumerate()
        .map(|(slot, &words)| bench_values(op.bench_input(slot), words, rng))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bounded_f32_ids_are_whole_and_in_range() {
        let mut rng = Rng::new(1);
        let ids = bench_values(
            InputDist::Bounded {
                max: 50,
                words: IndexWords::F32,
            },
            1000,
            &mut rng,
        );
        assert!(
            ids.iter()
                .all(|&v| (0.0..50.0).contains(&v) && v.fract() == 0.0)
        );
        assert!(
            ids.iter().any(|&v| v > 40.0),
            "the whole range is drawn from"
        );
    }

    #[test]
    fn test_routing_rows_hold_weights_then_distinct_ids() {
        let mut rng = Rng::new(2);
        let rows = bench_values(
            InputDist::Routing {
                experts: 8,
                top_k: 3,
            },
            60,
            &mut rng,
        );
        for row in rows.chunks(6) {
            let (weights, ids) = row.split_at(3);
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{row:?}");
            let mut ids: Vec<usize> = ids.iter().map(|&v| v as usize).collect();
            assert!(ids.iter().all(|&id| id < 8));
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), 3, "{row:?}");
        }
    }

    #[test]
    fn test_e4m3_scales_are_finite_and_normal() {
        let mut rng = Rng::new(3);
        for word in bench_values(InputDist::ScalesE4M3, 256, &mut rng) {
            for byte in word.to_bits().to_le_bytes() {
                let exponent = byte >> 3 & 0xf;
                assert!(
                    byte & 0x80 == 0 && (1..15).contains(&exponent),
                    "{byte:#04x}"
                );
            }
        }
    }

    /// An op that reads indices from slot 0 and keeps the float default, registered only
    /// here.
    struct ForgetfulGather;

    impl RuntimeOp for ForgetfulGather {
        fn n_activation_inputs(&self) -> usize {
            1
        }
        fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
            Vec::new()
        }
        fn pack_args(
            &self,
            _: &[(teeny_core::model::RawPtr, &[usize])],
            _: &[teeny_core::model::RawPtr],
            _: teeny_core::model::RawPtr,
            _: &[usize],
            _: i32,
            _: &mut dyn teeny_core::device::program::ArgVisitor,
        ) {
        }
        fn grid(&self, _: &[usize]) -> [u32; 3] {
            [1, 1, 1]
        }
        fn index_slots(&self) -> &'static [usize] {
            &[0]
        }
    }

    #[test]
    fn test_index_op_without_bench_input_fails_the_tune() {
        let err = bench_slots(&ForgetfulGather, "node 3 (gather)", &[8], &mut Rng::new(5))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("node 3 (gather)") && err.contains("slot 0"),
            "{err}"
        );
    }

    #[test]
    fn test_i64_indices_have_a_zero_high_word() {
        let mut rng = Rng::new(4);
        let words = bench_values(
            InputDist::Bounded {
                max: 7,
                words: IndexWords::I64,
            },
            20,
            &mut rng,
        );
        for pair in words.chunks(2) {
            assert!(pair[0].to_bits() < 7 && pair[1].to_bits() == 0);
        }
    }
}
