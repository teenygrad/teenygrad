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
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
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

use std::time::Duration;

use anyhow::{Result, bail};
use teeny_core::device::topology::UnitId;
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

/// One argument of a kernel's entry point: its name and, for a pointer, the type it points
/// to (`f32`, `i32`, ...) and the type the kernel declares it with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelArg {
    /// The argument's name.
    pub name: String,
    /// What a pointer argument points to in this instance; `None` for a scalar.
    pub pointee: Option<String>,
    /// What the kernel's signature says it points to, `i32` in `InPtr<T::Pointer<i32>>`
    /// or `D` in `InPtr<T::Pointer<D>>`; `None` for a scalar, or one not found.
    pub declared: Option<String>,
}

impl KernelArg {
    /// Whether the kernel declares the argument a pointer to integers, whatever the op's
    /// dtype: indices, offsets or shape metadata, which random floats would turn into
    /// out-of-bounds reads. A pointer generic over the dtype (`Pointer<D>`) is data, even
    /// where this instance makes it `i64`.
    pub fn reads_integers(&self) -> bool {
        matches!(
            self.declared.as_deref(),
            Some("i8" | "i16" | "i32" | "i64" | "u16" | "u32" | "u64" | "isize" | "usize")
        )
    }
}

/// The arguments of the C-ABI function `entry` that `source` declares, as the `#[kernel]`
/// macro writes it (`pub extern "C" fn entry(x_ptr: *mut f32, n: i32)`), in order, each
/// pointer with the type the kernel declares it with (`x_ptr: InPtr<T::Pointer<D>>`)
/// earlier in `source`. Empty when `source` doesn't declare `entry`.
pub fn entry_args(source: &str, entry: &str) -> Vec<KernelArg> {
    let needle = format!("fn {entry}(");
    let Some(at) = source.find(&needle) else {
        return Vec::new();
    };
    let start = at + needle.len();
    let Some(len) = source[start..].find(')') else {
        return Vec::new();
    };
    let kernel = &source[..at];
    source[start..start + len]
        .split(',')
        .filter_map(|param| {
            let (name, ty) = param.split_once(':')?;
            let (name, ty) = (name.trim(), ty.trim());
            let pointee = ty
                .strip_prefix("*mut ")
                .or_else(|| ty.strip_prefix("*const "))
                .map(|p| p.trim().to_string());
            let declared = pointee
                .as_ref()
                .and_then(|_| declared_pointee(kernel, name));
            Some(KernelArg {
                name: name.to_string(),
                pointee,
                declared,
            })
        })
        .collect()
}

/// What the kernel in `source` declares pointer parameter `name` to point to: `X` in
/// `name: InPtr<T::Pointer<X>>`. Spacing is ignored: the macro writes the kernel from its
/// tokens (`name : InPtr < T :: Pointer < X > >`).
fn declared_pointee(source: &str, name: &str) -> Option<String> {
    let compact: String = source.chars().filter(|c| !c.is_whitespace()).collect();
    let needle = format!("{name}:");
    compact.match_indices(&needle).find_map(|(at, _)| {
        // A whole parameter name, not the tail of a longer one.
        let before = compact[..at].chars().next_back();
        if before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }
        let ty = &compact[at + needle.len()..];
        let ty = &ty[..ty.find([',', ')']).unwrap_or(ty.len())];
        let inner = &ty[ty.find("Pointer<")? + "Pointer<".len()..];
        let end = inner.find('>')?;
        Some(inner[..end].to_string())
    })
}

/// An input slot that feeds a kernel argument pointing to integers
/// ([`KernelArg::reads_integers`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexArg {
    /// The input slot: activation inputs first, then parameters.
    pub slot: usize,
    /// The kernel argument, by name.
    pub arg: String,
    /// What it points to.
    pub pointee: String,
}

/// Inputs for one op to time its kernel on, a vector per slot of at least `slot_words`
/// words, activation inputs (`n_inputs` of them) first and then parameters. A parameter
/// slot with [`RuntimeOp::param_init_data`] (a Gather's indices, a pad's shape metadata)
/// holds that data, as the model loads it; every other slot is drawn from what
/// [`RuntimeOp::bench_input`] asks for.
///
/// Fails, naming the op (`name`), when a slot that must hold indices would get floats: one
/// listed in [`RuntimeOp::index_slots`], or one feeding a kernel argument that points to
/// integers (`index_args`), that has neither init data nor a non-float distribution.
pub fn bench_slots(
    op: &dyn RuntimeOp,
    name: &str,
    n_inputs: usize,
    slot_words: &[usize],
    index_args: &[IndexArg],
    rng: &mut Rng,
) -> Result<Vec<Vec<f32>>> {
    let mut slots = Vec::with_capacity(slot_words.len());
    for (slot, &words) in slot_words.iter().enumerate() {
        let init = slot
            .checked_sub(n_inputs)
            .and_then(|param| op.param_init_data(param));
        if let Some(bytes) = init {
            let mut values: Vec<f32> = bytes
                .chunks(4)
                .map(|c| {
                    let mut w = [0u8; 4];
                    w[..c.len()].copy_from_slice(c);
                    f32::from_ne_bytes(w)
                })
                .collect();
            if values.len() < words {
                values.resize(words, 0.0);
            }
            slots.push(values);
            continue;
        }
        let dist = op.bench_input(slot);
        if matches!(dist, InputDist::Uniform | InputDist::Scaled { .. }) {
            if let Some(index) = index_args.iter().find(|a| a.slot == slot) {
                bail!(
                    "{name} reads indices from input slot {slot} (kernel argument `{}`, \
                     *mut {}), which has no init data and gets a float distribution: \
                     override RuntimeOp::bench_input for that slot, so a tune doesn't index \
                     out of bounds",
                    index.arg,
                    index.pointee
                );
            }
            if op.index_slots().contains(&slot) {
                bail!(
                    "{name} reads indices from input slot {slot} but gives it a float \
                     distribution: override RuntimeOp::bench_input for that slot, so a tune \
                     doesn't index out of bounds"
                );
            }
        }
        slots.push(bench_values(dist, words, rng));
    }
    Ok(slots)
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
        let err = bench_slots(
            &ForgetfulGather,
            "node 3 (gather)",
            1,
            &[8],
            &[],
            &mut Rng::new(5),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("node 3 (gather)") && err.contains("slot 0"),
            "{err}"
        );
    }

    #[test]
    fn test_entry_args_reads_the_macros_entry_point() {
        // A Gather of i64 data: `x_ptr` points to i64s here, but the kernel declares it
        // generic, so it's data; `i_ptr` is declared i32, so it's indices.
        let source = "pub fn gather_forward<T, D: Num>(\n    x_ptr: InPtr<T::Pointer<D>>,\n    \
            i_ptr : T :: Pointer < i32 >,\n    y_ptr: OutPtr<T::Pointer<D>>,\n    \
            n_elements: i32,\n) {}\n\n#[no_mangle]\n\
            pub extern \"C\" fn gather_forward_entry(x_ptr: *mut i64, i_ptr: *mut i32, \
            y_ptr: *mut i64, n_elements: i32) {\n    gather_forward(x_ptr);\n}";
        let args = entry_args(source, "gather_forward_entry");
        let got: Vec<(&str, Option<&str>, Option<&str>)> = args
            .iter()
            .map(|a| (a.name.as_str(), a.pointee.as_deref(), a.declared.as_deref()))
            .collect();
        assert_eq!(
            got,
            [
                ("x_ptr", Some("i64"), Some("D")),
                ("i_ptr", Some("i32"), Some("i32")),
                ("y_ptr", Some("i64"), Some("D")),
                ("n_elements", None, None),
            ]
        );
        assert!(args[1].reads_integers() && !args[0].reads_integers());
        assert!(entry_args(source, "missing").is_empty());
    }

    /// An op with one float input and an `i32` index parameter, as a Gather of constant
    /// indices: `INDICES` when `init`, else nothing declared.
    struct ConstantGather {
        init: bool,
    }

    const INDICES: [i32; 4] = [3, 0, 2, 1];

    impl RuntimeOp for ConstantGather {
        fn n_activation_inputs(&self) -> usize {
            1
        }
        fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
            vec![vec![4]]
        }
        fn param_init_data(&self, param_idx: usize) -> Option<Vec<u8>> {
            (self.init && param_idx == 0)
                .then(|| INDICES.iter().flat_map(|i| i.to_le_bytes()).collect())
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
    }

    fn index_param() -> IndexArg {
        IndexArg {
            slot: 1,
            arg: "i_ptr".into(),
            pointee: "i32".into(),
        }
    }

    #[test]
    fn test_a_parameter_slot_holds_its_init_data() {
        let slots = bench_slots(
            &ConstantGather { init: true },
            "node 1 (gather)",
            1,
            &[16, 4],
            &[index_param()],
            &mut Rng::new(6),
        )
        .expect("the indices come from the init data");
        let indices: Vec<i32> = slots[1].iter().map(|w| w.to_bits() as i32).collect();
        assert_eq!(indices, INDICES);
        assert_eq!(slots[0].len(), 16);
    }

    #[test]
    fn test_an_integer_pointer_without_init_data_or_a_distribution_fails_the_tune() {
        let err = bench_slots(
            &ConstantGather { init: false },
            "node 1 (gather)",
            1,
            &[16, 4],
            &[index_param()],
            &mut Rng::new(7),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("node 1 (gather)")
                && err.contains("slot 1")
                && err.contains("`i_ptr`")
                && err.contains("*mut i32"),
            "{err}"
        );
    }

    fn scratch_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("teeny-tune-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn fingerprint() -> Fingerprint {
        Fingerprint {
            chip: "spacemit-k3".into(),
            units: vec![
                ("x100".into(), Some("spacemit-k3".into()), 8),
                ("a100".into(), Some("spacemit-k3-a100".into()), 8),
            ],
            compiler: "teenyc test".into(),
        }
    }

    #[test]
    fn test_tune_db_round_trips_one_key() {
        let dir = scratch_dir("round-trip");
        let key = KernelKey {
            kernel: "abc123".into(),
            launch: 0,
            shapes: vec![vec![1, 64], vec![1, 128]],
            grid: [4, 1, 1],
        };
        let record = Record {
            unit: "a100".into(),
            key: key.clone(),
            median_ns: Some(1500),
            p10_ns: Some(1400),
            p90_ns: Some(1700),
            runs: 9,
            invalid: None,
        };
        TuneDb::open(&dir, &fingerprint())
            .unwrap()
            .append(std::slice::from_ref(&record))
            .unwrap();
        // A write cut short is skipped, not an error.
        let path = TuneDb::open(&dir, &fingerprint())
            .unwrap()
            .path()
            .to_owned();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .and_then(|mut f| std::io::Write::write_all(&mut f, b"{\"unit\":\"x1"))
            .unwrap();
        let db = TuneDb::open(&dir, &fingerprint()).unwrap();
        assert_eq!(db.get("a100", &key), Some(&record));
        assert_eq!(db.get("x100", &key), None);
        assert_eq!(db.records().count(), 1);
        // Another fingerprint is another DB.
        let mut other = fingerprint();
        other.units[1].2 = 4;
        assert_ne!(other.hash(), fingerprint().hash());
        assert_eq!(TuneDb::open(&dir, &other).unwrap().records().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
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

/// How [`crate::model::RuntimeModel::tune_node`] times and checks a kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneOptions {
    /// Untimed runs first.
    pub warmup: usize,
    /// Timed runs at least, before the median may settle.
    pub min_runs: usize,
    /// Timed runs at most.
    pub max_runs: usize,
    /// How long one launch's timing may take, after the warm-up.
    pub budget: Duration,
    /// The unit whose variant the others are checked against: `x100` on the K3. `None`, or
    /// a unit the node has no variant for, means the node's first variant (unit 0's).
    pub reference: Option<UnitId>,
    /// A test double: adds 1 to the first output of this unit's variant before it's checked.
    #[doc(hidden)]
    pub corrupt: Option<UnitId>,
}

impl Default for TuneOptions {
    fn default() -> Self {
        Self {
            warmup: 2,
            min_runs: 7,
            max_runs: 101,
            budget: Duration::from_secs(2),
            reference: None,
            corrupt: None,
        }
    }
}

/// One launch's times on one unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timing {
    /// The median.
    pub median: Duration,
    /// The 10th percentile.
    pub p10: Duration,
    /// The 90th percentile.
    pub p90: Duration,
    /// Timed runs.
    pub runs: usize,
}

/// Whether a unit's variant gave the reference's output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// It did, within the tolerance.
    Valid,
    /// It didn't, or failed to run: it's never placed. Says which kernel, unit and how far.
    Invalid(String),
}

/// One launch of one node's kernel on one unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measured {
    /// The node.
    pub node: usize,
    /// The unit it ran on.
    pub unit: UnitId,
    /// The launch.
    pub key: KernelKey,
    /// Its times; `None` for an invalid variant.
    pub timing: Option<Timing>,
    /// Whether the variant is valid on this unit.
    pub verdict: Verdict,
}

/// Times `run` after `options.warmup` untimed calls, until the median of the last runs
/// stops moving (within 2% across five runs) after `min_runs`, or `max_runs` or the
/// budget is reached.
pub fn time_runs(
    options: &TuneOptions,
    mut run: impl FnMut() -> Result<Duration>,
) -> Result<Timing> {
    for _ in 0..options.warmup {
        run()?;
    }
    let started = std::time::Instant::now();
    let mut times: Vec<Duration> = Vec::new();
    let mut medians: Vec<Duration> = Vec::new();
    loop {
        times.push(run()?);
        let mut sorted = times.clone();
        sorted.sort_unstable();
        medians.push(sorted[sorted.len() / 2]);
        let settled = medians.len() >= options.min_runs.max(5) && {
            let last = &medians[medians.len() - 5..];
            let (lo, hi) = (last.iter().min().unwrap(), last.iter().max().unwrap());
            hi.as_secs_f64() - lo.as_secs_f64() <= 0.02 * hi.as_secs_f64()
        };
        if settled || times.len() >= options.max_runs || started.elapsed() >= options.budget {
            break;
        }
    }
    times.sort_unstable();
    let at = |q: f64| times[((times.len() - 1) as f64 * q).round() as usize];
    Ok(Timing {
        median: at(0.5),
        p10: at(0.1),
        p90: at(0.9),
        runs: times.len(),
    })
}

/// Checks `got` against the reference's `want`: bit for bit when `exact` (an integer
/// output), else each element within 1e-3 of the reference's, relative to its magnitude
/// (at least 1), since a wider vector reorders a reduction. On a mismatch, says where and
/// by how much the worst element is off.
pub fn compare(got: &[f32], want: &[f32], exact: bool) -> std::result::Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{} outputs, the reference {}",
            got.len(),
            want.len()
        ));
    }
    let mut worst: Option<(usize, f32)> = None;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let off = if exact {
            if g.to_bits() == w.to_bits() {
                0.0
            } else {
                f32::INFINITY
            }
        } else if g.is_nan() != w.is_nan() {
            f32::INFINITY
        } else if g.is_nan() {
            0.0
        } else {
            (g - w).abs() / w.abs().max(1.0)
        };
        if off > if exact { 0.0 } else { 1e-3 } && worst.is_none_or(|(_, o)| off > o) {
            worst = Some((i, off));
        }
    }
    match worst {
        None => Ok(()),
        Some((i, off)) => Err(format!(
            "worst at output {i}: {} against {} (relative error {off:.3e})",
            got[i], want[i]
        )),
    }
}

/// How many bytes [`flush_caches`] streams through: enough to evict every cache level a
/// tuned kernel's weights could sit in. A guess until the per-cluster cache sizes are
/// measured (plan question Q10).
pub const fn flush_bytes() -> usize {
    64 << 20
}

/// Evicts the CPU's caches by writing [`flush_bytes`] of other memory, so the next launch
/// reads its weights from memory, as a decode step does. The buffer is allocated once.
pub fn flush_caches() {
    use std::sync::Mutex;
    static FLUSH: Mutex<Vec<u8>> = Mutex::new(Vec::new());
    let mut buffer = FLUSH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if buffer.is_empty() {
        buffer.resize(flush_bytes(), 0);
    }
    for (i, chunk) in buffer.chunks_mut(64).enumerate() {
        chunk[0] = chunk[0].wrapping_add(i as u8);
    }
    std::hint::black_box(&*buffer);
}

static BENCH_WORDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Counts words a tune allocated for inputs ([`bench_words`]).
pub(crate) fn count_bench_words(words: usize) {
    BENCH_WORDS.fetch_add(words, std::sync::atomic::Ordering::Relaxed);
}

/// Words the tunes in this process have allocated for inputs, so a test can see a
/// weight-sized operand allocated once, whatever the number of units.
pub fn bench_words() -> usize {
    BENCH_WORDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The version of the Tune DB's and plans' formats, part of every [`Fingerprint`]: a change
/// to either misses every file written before it.
pub const PLAN_FORMAT: u32 = 1;

/// What a device's measurements are valid for: the chip, its units by name (capability and
/// workers), the compiler, and [`PLAN_FORMAT`]. Measurements taken under one fingerprint
/// are never read under another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fingerprint {
    /// The chip or backend: `spacemit-k3`, `x86-64-v3`, a GPU's name.
    pub chip: String,
    /// Each unit's name, capability and workers, unit 0 first.
    pub units: Vec<(String, Option<String>, usize)>,
    /// The compiler's version, or a hash of its binary.
    pub compiler: String,
}

impl Fingerprint {
    /// `device`'s fingerprint, with the chip as the backend's name and unit 0's
    /// capability, and the compiler as `TEENYC_VERSION`, else `TEENYC_PATH`, else `teenyc`.
    pub fn of(device: &crate::Device<'_>) -> Result<Self> {
        Self::of_device::<crate::Backend>(device)
    }

    /// As [`Self::of`], for a device of backend `B`.
    pub fn of_device<B: teeny_core::device::backend::Backend>(
        device: &B::Device<'_>,
    ) -> Result<Self> {
        use teeny_core::device::Device as _;
        let units: Vec<(String, Option<String>, usize)> = device
            .units()?
            .into_iter()
            .map(|u| (u.name, u.capability, u.threads))
            .collect();
        let compiler = std::env::var("TEENYC_VERSION")
            .or_else(|_| std::env::var("TEENYC_PATH"))
            .unwrap_or_else(|_| "teenyc".into());
        let chip = format!(
            "{}:{}",
            B::NAME,
            units
                .first()
                .and_then(|(_, capability, _)| capability.as_deref())
                .unwrap_or("-")
        );
        Ok(Self {
            chip,
            units,
            compiler,
        })
    }

    /// A stable hash of every field, as hex: the Tune DB's directory name. FNV-1a, so it
    /// is the same across processes, builds and Rust versions.
    pub fn hash(&self) -> String {
        let mut text = format!("v{PLAN_FORMAT}\n{}\n{}\n", self.chip, self.compiler);
        for (name, capability, threads) in &self.units {
            text.push_str(&format!(
                "{name}:{}:{threads}\n",
                capability.as_deref().unwrap_or("-")
            ));
        }
        format!("{:016x}", fnv1a(text.as_bytes()))
    }
}

/// 64-bit FNV-1a.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The kernel cache directory: `TEENYC_CACHE_DIR`, else `/tmp/teenyc_cache`, as the
/// compiler's.
pub fn cache_dir() -> std::path::PathBuf {
    std::env::var_os("TEENYC_CACHE_DIR")
        .map(Into::into)
        .unwrap_or_else(|| "/tmp/teenyc_cache".into())
}

/// One line of `kernels.jsonl`: one launch key's times on one unit, or why it's invalid
/// there.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Record {
    /// The unit, by name (`x100`, `a100`): ids are per process.
    pub unit: String,
    /// The launch.
    #[serde(flatten)]
    pub key: KernelKey,
    /// The median, p10 and p90 in nanoseconds, and the runs; absent when invalid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p10_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p90_ns: Option<u64>,
    #[serde(default)]
    pub runs: usize,
    /// Why the variant is invalid on this unit; absent when it's valid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid: Option<String>,
}

impl Record {
    /// `measured`'s line, with its unit named.
    pub fn of(measured: &Measured, unit: &str) -> Self {
        let ns = |d: Duration| d.as_nanos() as u64;
        Self {
            unit: unit.to_string(),
            key: measured.key.clone(),
            median_ns: measured.timing.map(|t| ns(t.median)),
            p10_ns: measured.timing.map(|t| ns(t.p10)),
            p90_ns: measured.timing.map(|t| ns(t.p90)),
            runs: measured.timing.map_or(0, |t| t.runs),
            invalid: match &measured.verdict {
                Verdict::Valid => None,
                Verdict::Invalid(why) => Some(why.clone()),
            },
        }
    }
}

/// The Tune DB: `<cache>/tune/<fingerprint>/kernels.jsonl`, one [`Record`] per line, per
/// unit and launch key. Lines are appended under the per-file lock the kernel cache uses
/// (`kernels.jsonl.lock`), a node's at a time, so a tune that stops partway leaves a legal
/// DB that the next one continues. It holds measurements, not a plan.
#[derive(Debug)]
pub struct TuneDb {
    path: std::path::PathBuf,
    records: std::collections::BTreeMap<(String, KernelKey), Record>,
}

impl TuneDb {
    /// Opens (or starts) the DB for `fingerprint` under `cache`, reading what's there. A
    /// line that doesn't parse, as a write cut short leaves, is skipped; the latest line
    /// for a key wins.
    pub fn open(cache: &std::path::Path, fingerprint: &Fingerprint) -> Result<Self> {
        let dir = cache.join("tune").join(fingerprint.hash());
        std::fs::create_dir_all(&dir).map_err(|e| {
            anyhow::anyhow!("creating the Tune DB directory {}: {e}", dir.display())
        })?;
        let path = dir.join("kernels.jsonl");
        let mut db = Self {
            path,
            records: Default::default(),
        };
        db.reload()?;
        Ok(db)
    }

    /// Rereads the file, picking up lines another process appended.
    pub fn reload(&mut self) -> Result<()> {
        self.records.clear();
        let text = match std::fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => bail!("reading the Tune DB {}: {e}", self.path.display()),
        };
        for line in text.lines() {
            if let Ok(record) = serde_json::from_str::<Record>(line) {
                self.records
                    .insert((record.unit.clone(), record.key.clone()), record);
            }
        }
        Ok(())
    }

    /// The file.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// The line for `key` on `unit`, if it was measured.
    pub fn get(&self, unit: &str, key: &KernelKey) -> Option<&Record> {
        self.records.get(&(unit.to_string(), key.clone()))
    }

    /// Every line.
    pub fn records(&self) -> impl Iterator<Item = &Record> {
        self.records.values()
    }

    /// Appends `records` under the file's lock, and remembers them.
    pub fn append(&mut self, records: &[Record]) -> Result<()> {
        use std::io::Write as _;
        if records.is_empty() {
            return Ok(());
        }
        let mut text = String::new();
        for record in records {
            text.push_str(&serde_json::to_string(record)?);
            text.push('\n');
        }
        let lock_path = self.path.with_extension("jsonl.lock");
        let mut lock = fd_lock::RwLock::new(std::fs::File::create(&lock_path)?);
        let _guard = lock.write()?;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| anyhow::anyhow!("opening the Tune DB {}: {e}", self.path.display()))?;
        file.write_all(text.as_bytes())?;
        file.flush()?;
        for record in records {
            self.records
                .insert((record.unit.clone(), record.key.clone()), record.clone());
        }
        Ok(())
    }
}

/// What [`crate::model::RuntimeModel::tune_into`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuneReport {
    /// Nodes timed.
    pub tuned: usize,
    /// Nodes whose every key was already in the DB, on every unit.
    pub skipped: usize,
    /// Lines written.
    pub written: usize,
    /// Whether it stopped at its deadline with nodes left to tune.
    pub stopped: bool,
}
