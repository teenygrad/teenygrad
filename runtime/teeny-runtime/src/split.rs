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

//! One model across devices of different backends, such as a CUDA GPU and the CPU
//! (teenygrad#474).
//!
//! A [`crate::model::BackendModel`] runs on one backend. [`SplitModel`] places each op of a
//! graph on one of several devices, cuts the graph, in topological order, into **segments**:
//! maximal runs of ops on one device, and compiles each segment as an ordinary
//! `BackendModel` on its device's backend. So everything a model does on one backend, a
//! segment does: parameters (weights), ops that launch several kernels, padded outputs,
//! per-step arguments such as a KV cache's past length, and its own placement on the
//! device's units.
//!
//! A value one segment computes and a later one reads crosses devices once per run: the
//! producer's segment returns it to host memory, and the reader's segment takes it as a
//! feed, borrowed in place by a CPU and copied in by a GPU. A value read by several later
//! segments is returned once. Inputs and constants are given to every segment that reads
//! them.
//!
//! Where each op runs comes from [`Pins`] (`TEENY_PLACE`): a pin names a device (`cuda:1`,
//! `x86`, `riscv`: see [`OnDevice::new`], or the name it was given; `cuda` means `cuda:0`)
//! or a unit of one (`x100`),
//! and an op matching it runs there. An op no pin matches runs on the first device, unless
//! it has no name, in which case it runs where its first computed input did, so the
//! unnamed glue between named ops stays with them.
//!
//! State kept from run to run, such as a KV cache, stays in one device's memory
//! ([`SplitOptions::states`], teenygrad#514): every op that reads a state or computes its
//! new rows runs on one device, wherever any of them is pinned, and the state is allocated
//! there ([`SplitModel::alloc_state`]). Different layers' states may be on different
//! devices. A pin to a unit, such as a CPU's core group, only names its device here, so ops
//! on units that share memory can share state.
//!
//! The values crossing devices must survive lowering as nodes of their own, which they do
//! with a lowering that doesn't fuse ops (`TritonLowering` without an optimizer).
//!
//! [`SplitModel::capture`] records each GPU segment as a CUDA graph (teenygrad#473).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use teeny_core::device::Device as _;
use teeny_core::device::backend::Backend;
use teeny_core::device::topology::MemoryDomain;
use teeny_core::graph::{Graph, Op};
use teeny_core::model::{Lowering, LoweringMode};

use crate::memory::MemoryLimits;
use crate::model::{
    BackendModel, Capture, CompileOptions, Feed, Pins, Value, captures, glob_matches,
};
use crate::state::{StateBuffer, StateSlots, StateUpdate, state_groups};

/// A device a [`SplitModel`] can place ops on: a device of some enabled backend, and the
/// target its kernels are compiled for.
pub trait SplitDevice<'a> {
    /// The device's name, which pins use: the backend's, unless it was given another.
    fn name(&self) -> &str;

    /// The names of the device's units (`device`, or core groups such as `x100`).
    fn unit_names(&self) -> Result<Vec<String>>;

    /// Compiles `graph` on the device: [`BackendModel::compile_with`].
    #[allow(clippy::too_many_arguments)]
    fn compile<'l>(
        &self,
        graph: &Graph,
        lowering: &dyn Lowering<'l>,
        mode: LoweringMode,
        rows: usize,
        force: bool,
        options: &CompileOptions,
    ) -> Result<Box<dyn Segment<'a> + 'a>>;

    /// Times every op of `graph` on the device's first unit, at each of `rows` row
    /// counts: compiles it there on random weights, tunes the launches the device's Tune
    /// DB is missing (`$TEENYC_CACHE_DIR/tune/<fingerprint>/`), and adds up each op's
    /// launches. What a placement across devices ([`crate::offload`]) costs ops by.
    fn measure<'l>(
        &self,
        graph: &Graph,
        lowering: &dyn Lowering<'l>,
        mode: LoweringMode,
        rows: &[usize],
        tune: &crate::tune::TuneOptions,
        rng: &mut crate::tune::Rng,
    ) -> Result<Measured>;

    /// What a copy between host memory and the device's costs, measured: `None` for a
    /// device whose kernels read host memory (a CPU).
    fn measure_link(&self) -> Result<Option<crate::place::Link>>;
}

/// What [`SplitDevice::measure`] found for a graph on one device, each op by its graph
/// index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Measured {
    /// The row counts measured, in the order asked.
    pub rows: Vec<usize>,
    /// Each op's time in ns at each row count; `None` where a launch has no valid timing
    /// (no variant, or its output was wrong on the device).
    pub ns: HashMap<usize, Vec<Option<f64>>>,
    /// The bytes of each op's weights on the device.
    pub param_bytes: HashMap<usize, u64>,
    /// The bytes of each op's output at the first row count.
    pub out_bytes: HashMap<usize, u64>,
}

/// Each DAG node of a lowered graph, attributed to the graph op it came from: the graph op
/// lowered to it, or, for a node a lowering inserted, the next graph op after it in the
/// DAG's order, which is the op it was inserted for.
fn dag_owners(graph: &Graph, graph_to_dag: &[usize], dag_len: usize) -> Vec<Option<usize>> {
    let mut owner: Vec<Option<usize>> = vec![None; dag_len];
    for (g, &d) in graph_to_dag.iter().enumerate() {
        let op = !matches!(graph.nodes[g].op, Op::Input | Op::Constant { .. });
        if op && d < dag_len {
            owner[d] = Some(g);
        }
    }
    let mut next = None;
    for d in (0..dag_len).rev() {
        match owner[d] {
            Some(g) => next = Some(g),
            None => owner[d] = next,
        }
    }
    owner
}

/// A device of backend `B`, with the target its kernels are compiled for.
pub struct OnDevice<'a, B: Backend> {
    name: String,
    device: &'a B::Device<'a>,
    target: B::Target,
}

/// The device `name` names: the one of that name, or for a name without a number (`cuda`),
/// its device 0 (`cuda:0`).
fn device_named(names: &[String], name: &str) -> Option<usize> {
    names.iter().position(|n| n == name).or_else(|| {
        if name.contains(':') {
            return None;
        }
        let first = format!("{name}:0");
        names.iter().position(|n| *n == first)
    })
}

impl<'a, B: Backend> OnDevice<'a, B> {
    /// `device`, named after its backend and, for a device with its own memory, its number:
    /// `cuda:0`, `cuda:1`, but `x86` and `riscv` for a CPU. A pin to the backend's bare name
    /// (`cuda`) means its device 0.
    ///
    /// Fails where the device can't list its units.
    pub fn new(device: &'a B::Device<'a>, target: B::Target) -> Result<Self> {
        let units = teeny_core::device::Device::units(device)
            .with_context(|| format!("listing {}'s units", B::NAME))?;
        let name = match units.first().map(|unit| unit.domain) {
            Some(MemoryDomain::Device(index)) => format!("{}:{index}", B::NAME),
            _ => B::NAME.to_string(),
        };
        Ok(Self::named(&name, device, target))
    }

    /// `device`, under `name`.
    pub fn named(name: &str, device: &'a B::Device<'a>, target: B::Target) -> Self {
        Self {
            name: name.to_string(),
            device,
            target,
        }
    }
}

impl<'a, B: Backend + 'a> SplitDevice<'a> for OnDevice<'a, B> {
    fn name(&self) -> &str {
        &self.name
    }

    fn measure_link(&self) -> Result<Option<crate::place::Link>> {
        use teeny_core::device::buffer::Buffer as _;
        if B::HOST_MEMORY {
            return Ok(None);
        }
        self.device.make_current()?;
        // The median of several copies there and back, of one 4 KiB value and of one of
        // 64 MiB: the first is the fixed cost, the second's excess over it the bandwidth.
        let time = |words: usize| -> Result<f64> {
            let host = vec![0.0f32; words];
            let mut back = vec![0.0f32; words];
            let mut buffer = self.device.buffer::<f32>(words)?;
            buffer.to_device(&host)?;
            let mut ns: Vec<f64> = (0..7)
                .map(|_| {
                    let t = Instant::now();
                    buffer.to_device(&host)?;
                    buffer.to_host(&mut back)?;
                    Ok(t.elapsed().as_nanos() as f64 / 2.0)
                })
                .collect::<Result<_>>()?;
            ns.sort_by(f64::total_cmp);
            Ok(ns[ns.len() / 2])
        };
        let (small_words, large_words) = (1024, 16 << 20);
        let small = time(small_words)?;
        let large = time(large_words)?;
        let bytes = ((large_words - small_words) * 4) as f64;
        Ok(Some(crate::place::Link {
            latency_ns: small,
            bytes_per_ns: bytes / (large - small).max(1.0),
        }))
    }

    fn measure<'l>(
        &self,
        graph: &Graph,
        lowering: &dyn Lowering<'l>,
        mode: LoweringMode,
        rows: &[usize],
        tune: &crate::tune::TuneOptions,
        rng: &mut crate::tune::Rng,
    ) -> Result<Measured> {
        ensure!(!rows.is_empty(), "measuring needs at least one row count");
        let most = rows.iter().copied().max().unwrap_or(1);
        let mut model = BackendModel::<B>::compile_with(
            self.device,
            graph,
            lowering,
            mode,
            &self.target,
            most,
            false,
            &CompileOptions::default(),
        )
        .with_context(|| format!("compiling on {} to measure", self.name))?;
        let fingerprint = crate::tune::Fingerprint::of_device::<B>(self.device)?;
        let mut db = crate::tune::TuneDb::open(&crate::tune::cache_dir(), &fingerprint)?;
        let unit = teeny_core::device::Device::units(self.device)?
            .into_iter()
            .next()
            .map(|u| u.name)
            .ok_or_else(|| anyhow!("{} has no units", self.name))?;
        let graph_to_dag = model.graph_to_dag().to_vec();
        let mut found = Measured {
            rows: rows.to_vec(),
            ..Measured::default()
        };
        for (i, &r) in rows.iter().enumerate() {
            model.set_rows(r)?;
            model
                .tune_into(self.device, &mut db, rng, tune)
                .with_context(|| format!("tuning on {} at {r} rows", self.name))?;
            let keys = model.kernel_keys();
            let dag_len = model.len();
            let owner = dag_owners(graph, &graph_to_dag, dag_len);
            let mut ns: HashMap<usize, Option<f64>> = HashMap::new();
            for (d, node_keys) in keys.nodes {
                let Some(g) = owner.get(d).copied().flatten() else {
                    continue;
                };
                let cost = crate::place::node_cost(&db, &unit, &node_keys);
                let entry = ns.entry(g).or_insert(Some(0.0));
                *entry = match (*entry, cost) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
                if i == 0 {
                    *found.param_bytes.entry(g).or_default() += model.node_param_bytes(d);
                    if graph_to_dag[g] == d {
                        found.out_bytes.insert(g, model.node_out_bytes(d));
                    }
                }
            }
            for (g, cost) in ns {
                found.ns.entry(g).or_insert_with(|| vec![None; rows.len()])[i] = cost;
            }
        }
        Ok(found)
    }

    fn unit_names(&self) -> Result<Vec<String>> {
        Ok(teeny_core::device::Device::units(self.device)
            .with_context(|| format!("listing {}'s units", self.name))?
            .into_iter()
            .map(|unit| unit.name)
            .collect())
    }

    fn compile<'l>(
        &self,
        graph: &Graph,
        lowering: &dyn Lowering<'l>,
        mode: LoweringMode,
        rows: usize,
        force: bool,
        options: &CompileOptions,
    ) -> Result<Box<dyn Segment<'a> + 'a>> {
        let model = BackendModel::<B>::compile_with(
            self.device,
            graph,
            lowering,
            mode,
            &self.target,
            rows,
            force,
            options,
        )?;
        Ok(Box::new(Typed {
            device: self.device,
            model,
            captured: None,
            replayed: false,
        }))
    }
}

/// The devices a list names, opened, for a [`SplitModel`]: `cuda:0,cuda:1,x86`. A GPU is
/// `cuda:<n>`, with `cuda` short for `cuda:0`, and the CPU is `x86`. Each is named as
/// [`OnDevice::new`] names it, so pins use the same names.
#[cfg(any(feature = "cuda", feature = "x86"))]
pub struct SplitDevices<'a> {
    #[cfg(feature = "cuda")]
    gpus: Vec<<crate::backends::Cuda as Backend>::Device<'a>>,
    #[cfg(feature = "x86")]
    cpu: Option<<crate::backends::X86 as Backend>::Device<'a>>,
    /// The devices in the order the list names them: a GPU by its index in `gpus`, or the CPU.
    order: Vec<Opened>,
}

#[cfg(any(feature = "cuda", feature = "x86"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Opened {
    #[cfg(feature = "cuda")]
    Gpu(usize),
    #[cfg(feature = "x86")]
    Cpu,
}

#[cfg(any(feature = "cuda", feature = "x86"))]
impl<'a> SplitDevices<'a> {
    /// The backends a list may name in this build.
    const NAMES: &'static [&'static str] = &[
        #[cfg(feature = "cuda")]
        "cuda:<n>",
        #[cfg(feature = "x86")]
        "x86",
    ];

    /// Opens the devices `list` names, comma-separated, in its order: the first is where an
    /// op no pin matches runs.
    ///
    /// Fails for an empty list, a name this build has no backend for, a GPU number the
    /// machine doesn't have, a device named twice, and a device that won't open.
    pub fn open(list: &str) -> Result<Self> {
        let names: Vec<&str> = list
            .split(',')
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .collect();
        ensure!(
            !names.is_empty(),
            "the device list `{list}` names no devices"
        );
        let mut opened = Self {
            #[cfg(feature = "cuda")]
            gpus: Vec::new(),
            #[cfg(feature = "x86")]
            cpu: None,
            order: Vec::new(),
        };
        #[cfg(feature = "cuda")]
        let mut ordinals: Vec<i32> = Vec::new();
        for name in names {
            let (backend, number) = match name.split_once(':') {
                Some((backend, number)) => (backend, Some(number)),
                None => (name, None),
            };
            match backend {
                #[cfg(feature = "cuda")]
                "cuda" => {
                    use teeny_core::device::context::{Context as _, DeviceInfo as _};
                    let ordinal: i32 = match number {
                        None => 0,
                        Some(n) => n.parse().map_err(|_| {
                            anyhow!(
                                "`{name}` in the device list: a GPU is `cuda:<n>`, `n` a number"
                            )
                        })?,
                    };
                    ensure!(
                        !ordinals.contains(&ordinal),
                        "the device list `{list}` names cuda:{ordinal} twice"
                    );
                    let context = <crate::backends::Cuda as Backend>::context()?;
                    let found = context.list_devices()?;
                    let info = found.iter().find(|d| d.id() == ordinal).ok_or_else(|| {
                        anyhow!(
                            "the device list names cuda:{ordinal}, but this machine has {} GPU{}{}",
                            found.len(),
                            if found.len() == 1 { "" } else { "s" },
                            if found.is_empty() {
                                String::new()
                            } else {
                                format!(", cuda:0 to cuda:{}", found.len() - 1)
                            }
                        )
                    })?;
                    let gpu = context
                        .device(&info.id())
                        .with_context(|| format!("opening cuda:{ordinal}"))?;
                    ordinals.push(ordinal);
                    opened.order.push(Opened::Gpu(opened.gpus.len()));
                    opened.gpus.push(gpu);
                }
                #[cfg(feature = "x86")]
                "x86" => {
                    ensure!(
                        number.is_none(),
                        "`{name}` in the device list: the CPU is `x86`, without a number"
                    );
                    ensure!(
                        opened.cpu.is_none(),
                        "the device list `{list}` names x86 twice"
                    );
                    opened.cpu = Some(<crate::backends::X86 as Backend>::Device::new(
                        Default::default(),
                    ));
                    opened.order.push(Opened::Cpu);
                }
                _ => bail!(
                    "`{name}` in the device list `{list}` names no device this build can open \
                     (it has {})",
                    Self::NAMES.join(", ")
                ),
            }
        }
        Ok(opened)
    }

    /// The opened devices, in the list's order, for [`SplitModel::compile`], each compiling
    /// for its default target.
    pub fn sides(&self) -> Result<Vec<Box<dyn SplitDevice<'_> + '_>>> {
        let mut sides: Vec<Box<dyn SplitDevice<'_> + '_>> = Vec::new();
        for opened in &self.order {
            match *opened {
                #[cfg(feature = "cuda")]
                Opened::Gpu(i) => {
                    type Cuda = crate::backends::Cuda;
                    let gpu = &self.gpus[i];
                    sides.push(Box::new(OnDevice::<Cuda>::new(
                        gpu,
                        <Cuda as Backend>::default_target(gpu)?,
                    )?));
                }
                #[cfg(feature = "x86")]
                Opened::Cpu => {
                    type X86 = crate::backends::X86;
                    let cpu = self.cpu.as_ref().expect("the CPU is open");
                    sides.push(Box::new(OnDevice::<X86>::new(
                        cpu,
                        <X86 as Backend>::default_target(cpu)?,
                    )?));
                }
            }
        }
        Ok(sides)
    }
}

/// The shapes the producers in `parts` now write for a segment's `crossing` inputs, by the
/// segment graph's index.
fn crossing_shapes(
    parts: &[Part<'_>],
    crossing: &[(usize, usize, usize)],
) -> BTreeMap<usize, Vec<usize>> {
    crossing
        .iter()
        .map(|&(at, producer, dag)| (at, parts[producer].model.output_shape(dag)))
        .collect()
}

/// One segment's model, its backend erased: the parts of [`BackendModel`] a
/// [`SplitModel`] uses. Node indices are the segment's own DAG's.
pub trait Segment<'a> {
    /// The segment's backend.
    fn backend(&self) -> &'static str;
    /// [`BackendModel::graph_to_dag`].
    fn graph_to_dag(&self) -> &[usize];
    /// [`BackendModel::output_shape`]: DAG node `idx`'s concrete shape at the current rows.
    fn output_shape(&self, idx: usize) -> Vec<usize>;
    /// [`BackendModel::feed_nodes`].
    fn feed_nodes(&self) -> &[usize];
    /// [`BackendModel::operand_inputs`].
    fn operand_inputs(&self) -> Vec<usize>;
    /// [`BackendModel::param_info_named`].
    fn param_info_named(&self) -> Vec<(String, usize, usize)>;
    /// [`BackendModel::load_param_f32`].
    fn load_param_f32(&mut self, node: usize, param: usize, data: &[f32]) -> Result<()>;
    /// [`BackendModel::param_shape`].
    fn param_shape(&self, node: usize, param: usize) -> Option<Vec<usize>>;
    /// [`BackendModel::param_host_slice`]: the slot's buffer as host memory, where the
    /// backend keeps it there.
    fn param_host_slice(&mut self, node: usize, param: usize) -> Result<Option<&mut [f32]>>;
    /// [`BackendModel::load_operand_f32`].
    fn load_operand_f32(&mut self, input: usize, data: &[f32]) -> Result<()>;
    /// [`BackendModel::run_feeds_values`] on the segment's device: output `i` stays in
    /// device memory where `on_device[i]`.
    fn run(
        &mut self,
        feeds: &[Feed<'_>],
        outputs: &[usize],
        on_device: &[bool],
    ) -> Result<Vec<Value>>;
    /// Whether the segment's values live in device memory its kernels read, rather than the
    /// host's: a GPU's.
    fn device_memory(&self) -> bool;
    /// [`BackendModel::alloc_state`] on the segment's device.
    fn alloc_state(&self, words: usize) -> Result<StateBuffer<'a>>;
    /// [`BackendModel::memory_domain`].
    fn memory_domain(&self) -> &str;
    /// Writes `rows`, left by a segment on the same device or read back, into `into` from
    /// word `at` on.
    fn write_state(&self, into: [&StateBuffer<'_>; 2], rows: [&Value; 2], at: usize) -> Result<()>;
    /// [`BackendModel::set_rows_with`].
    fn set_rows(&mut self, rows: usize, inputs: &BTreeMap<usize, Vec<usize>>) -> Result<()>;
    /// [`BackendModel::rows`].
    fn rows(&self) -> usize;
    /// [`BackendModel::set_trace`].
    fn set_trace(&mut self, trace: bool);
    /// Whether the segment's backend records a pass for replay, as CUDA does.
    fn records(&self) -> bool;
    /// Records the pass that returns `outputs` ([`BackendModel::capture`]), which later
    /// runs for the same outputs at the same rows replay. Returns its launches.
    fn capture(&mut self, outputs: &[usize]) -> Result<usize>;
    /// Drops the capture, so runs issue each launch again.
    fn release(&mut self);
    /// Whether the last run replayed the capture.
    fn replayed(&self) -> bool;
}

/// A segment on backend `B`.
struct Typed<'a, B: Backend> {
    device: &'a B::Device<'a>,
    model: BackendModel<'a, B>,
    captured: Option<Capture<'a, B>>,
    replayed: bool,
}

impl<'a, B: Backend> Segment<'a> for Typed<'a, B> {
    fn backend(&self) -> &'static str {
        B::NAME
    }

    fn output_shape(&self, idx: usize) -> Vec<usize> {
        self.model.output_shape(idx).to_vec()
    }

    fn graph_to_dag(&self) -> &[usize] {
        self.model.graph_to_dag()
    }

    fn feed_nodes(&self) -> &[usize] {
        self.model.feed_nodes()
    }

    fn operand_inputs(&self) -> Vec<usize> {
        self.model.operand_inputs().collect()
    }

    fn param_info_named(&self) -> Vec<(String, usize, usize)> {
        self.model.param_info_named().collect()
    }

    fn load_param_f32(&mut self, node: usize, param: usize, data: &[f32]) -> Result<()> {
        self.device.make_current()?;
        self.model.load_param_f32(node, param, data)
    }

    fn param_shape(&self, node: usize, param: usize) -> Option<Vec<usize>> {
        self.model.param_shape(node, param).map(<[usize]>::to_vec)
    }

    fn param_host_slice(&mut self, node: usize, param: usize) -> Result<Option<&mut [f32]>> {
        self.model.param_host_slice(node, param)
    }

    fn load_operand_f32(&mut self, input: usize, data: &[f32]) -> Result<()> {
        self.device.make_current()?;
        self.model.load_operand_f32(input, data)
    }

    fn run(
        &mut self,
        feeds: &[Feed<'_>],
        outputs: &[usize],
        on_device: &[bool],
    ) -> Result<Vec<Value>> {
        self.replayed = false;
        if let Some(capture) = &self.captured
            && capture.outputs() == outputs
            && capture.rows() == self.model.rows()
        {
            self.replayed = true;
            return self
                .model
                .run_captured_feeds_values(self.device, capture, feeds, on_device);
        }
        self.model
            .run_feeds_values(self.device, feeds, outputs, on_device)
    }

    fn device_memory(&self) -> bool {
        !B::HOST_MEMORY
    }

    fn alloc_state(&self, words: usize) -> Result<StateBuffer<'a>> {
        self.model.alloc_state(self.device, words)
    }

    fn memory_domain(&self) -> &str {
        self.model.memory_domain()
    }

    fn write_state(&self, into: [&StateBuffer<'_>; 2], rows: [&Value; 2], at: usize) -> Result<()> {
        self.device.make_current()?;
        self.model.write_state(self.device, into, rows, at)
    }

    fn records(&self) -> bool {
        captures::<B>()
    }

    fn capture(&mut self, outputs: &[usize]) -> Result<usize> {
        let capture = self.model.capture(self.device, outputs)?;
        let launches = capture.launches();
        self.captured = Some(capture);
        Ok(launches)
    }

    fn release(&mut self) {
        // The capture's graph and buffers are freed in their own device's context.
        let _ = self.device.make_current();
        self.captured = None;
    }

    fn replayed(&self) -> bool {
        self.replayed
    }

    fn set_rows(&mut self, rows: usize, inputs: &BTreeMap<usize, Vec<usize>>) -> Result<()> {
        self.device.make_current()?;
        self.model.set_rows_with(rows, inputs)
    }

    fn rows(&self) -> usize {
        self.model.rows()
    }

    fn set_trace(&mut self, trace: bool) {
        self.model.set_trace(trace);
    }
}

impl<'a, B: Backend> Drop for Typed<'a, B> {
    /// Makes the segment's device current, so its model and capture free their buffers,
    /// kernels and graphs in the device's own context.
    fn drop(&mut self) {
        if let Err(e) = self.device.make_current() {
            eprintln!(
                "teeny-runtime: making a {} device current to free a split segment: {e:#}",
                B::NAME
            );
        }
    }
}

/// Where a segment's feed comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// Feed `i` of [`SplitModel::run_feeds`].
    Feed(usize),
    /// The value of node `i` of the graph, computed by an earlier segment.
    Value(usize),
}

/// A segment of a [`SplitModel`].
struct Part<'a> {
    /// The device it runs on, as an index into [`SplitModel::devices`].
    device: usize,
    model: Box<dyn Segment<'a> + 'a>,
    /// What each of its feeds reads, in the order its model takes them.
    sources: Vec<Source>,
    /// The graph's nodes it computes that a later segment reads.
    exports: Vec<usize>,
    /// For each export, whether it stays in device memory, copied device to device into
    /// the segments that read it: where this segment and all of them are on devices of one
    /// backend with memory of their own (GPUs), on one device or several.
    on_device: Vec<bool>,
    /// The graph's operand inputs it reads, each with its DAG index in the segment.
    operands: Vec<(usize, usize)>,
    /// How many of the graph's ops it computes.
    ops: usize,
    /// Its `Input`s that an earlier segment computes, by the segment graph's index, each
    /// with the producing segment and that segment's DAG index for it: they take the shape
    /// the producer really writes, which a custom op's graph shape need not be.
    crossing: Vec<(usize, usize, usize)>,
}

/// A parameter slot of a [`SplitModel`], as [`SplitModel::param_info_named`] lists it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamSlot {
    segment: usize,
    node: usize,
    param: usize,
}

/// Where a [`SplitModel`]'s ops run, and what it keeps between runs.
#[derive(Debug, Clone, Default)]
pub struct SplitOptions {
    /// The ops pinned to a device or a unit.
    pub pins: Pins,
    /// The device (an index into the devices given) of some of the graph's ops, by graph
    /// index, ahead of `pins`: what a placement computes, node by node, where several ops
    /// share a name a pin would match.
    pub assigned: HashMap<usize, usize>,
    /// The most memory each memory domain may hold. Empty, the default: unlimited.
    pub memory: MemoryLimits,
    /// The graph's state: each is kept on one device, with the ops that use it.
    pub states: Vec<StateSlots>,
}

/// A graph's ops placed on several devices, each run of ops on one device compiled as a
/// model on its backend; see the module docs.
pub struct SplitModel<'a> {
    /// The devices' names, in the order given.
    devices: Vec<String>,
    parts: Vec<Part<'a>>,
    /// The graph's `Input` nodes a run takes a feed for, in the order it takes them: the
    /// order a model of the whole graph on one device takes them in.
    feeds: Vec<usize>,
    /// Each feed's length in values at the compiled row count, in [`Self::feeds`] order.
    feed_lens: Vec<usize>,
    /// The graph's names.
    names: BTreeMap<usize, String>,
    /// Each op of the graph: its segment, and its DAG index there.
    computed: HashMap<usize, (usize, usize)>,
    /// The graph's state ([`SplitOptions::states`]).
    states: Vec<StateSlots>,
    /// How many segments replayed a capture in the last run.
    replayed: usize,
}

impl<'a> SplitModel<'a> {
    /// Places `graph`'s ops on `devices` by `pins` (see the module docs), and compiles each
    /// segment on its device for `rows` rows. Unit pins go to the segment of the device
    /// that has the unit.
    ///
    /// Fails for a pin naming neither a device nor a unit of one, for devices with the
    /// same name, for a graph without ops, and where a segment would load a value another
    /// device computes as a parameter. Every device's memory limit is `TEENY_MEMORY`'s
    /// ([`Self::compile_with`] takes them).
    #[allow(clippy::too_many_arguments)]
    pub fn compile<'l>(
        devices: &[&dyn SplitDevice<'a>],
        graph: &Graph,
        lowering: &dyn Lowering<'l>,
        mode: LoweringMode,
        rows: usize,
        force: bool,
        pins: &Pins,
    ) -> Result<Self> {
        let memory = MemoryLimits::from_env()?;
        Self::compile_with(devices, graph, lowering, mode, rows, force, pins, &memory)
    }

    /// [`Self::compile`] under the memory limits `memory` ([`crate::memory`]): each segment
    /// counts against its device's domain, which the segments on one device share, and the
    /// split fails, naming the domain, if a device's segments don't fit its limit.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with<'l>(
        devices: &[&dyn SplitDevice<'a>],
        graph: &Graph,
        lowering: &dyn Lowering<'l>,
        mode: LoweringMode,
        rows: usize,
        force: bool,
        pins: &Pins,
        memory: &MemoryLimits,
    ) -> Result<Self> {
        let options = SplitOptions {
            pins: pins.clone(),
            memory: memory.clone(),
            ..SplitOptions::default()
        };
        Self::compile_options(devices, graph, lowering, mode, rows, force, &options)
    }

    /// [`Self::compile`] with `options`. Fails, too, if the pins or the placement put ops
    /// that share a state on different devices.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_options<'l>(
        devices: &[&dyn SplitDevice<'a>],
        graph: &Graph,
        lowering: &dyn Lowering<'l>,
        mode: LoweringMode,
        rows: usize,
        force: bool,
        options: &SplitOptions,
    ) -> Result<Self> {
        let SplitOptions {
            pins,
            assigned,
            memory,
            states,
        } = options;
        ensure!(
            !devices.is_empty(),
            "a split model needs at least one device"
        );
        let names: Vec<String> = devices.iter().map(|d| d.name().to_string()).collect();
        for (i, name) in names.iter().enumerate() {
            ensure!(
                !names[..i].contains(name),
                "two devices are named `{name}`; give one another name"
            );
        }
        let units: Vec<Vec<String>> = devices
            .iter()
            .map(|d| d.unit_names())
            .collect::<Result<_>>()?;

        // Each pin's device, in pin order; a unit pin also goes to its device's segments.
        let mut targets: Vec<(&str, usize)> = Vec::new();
        let mut unit_pins: Vec<Vec<(String, String)>> = vec![Vec::new(); devices.len()];
        for (pattern, unit) in pins.pairs() {
            let device =
                match device_named(&names, unit) {
                    Some(device) => device,
                    None => {
                        let device = units.iter().position(|u| u.contains(unit)).ok_or_else(|| {
                        anyhow!(
                            "TEENY_PLACE pins nodes to `{unit}`, which is neither a device ({}) \
                             nor a unit of one ({})",
                            names.join(", "),
                            units.iter().flatten().cloned().collect::<Vec<_>>().join(", ")
                        )
                    })?;
                        unit_pins[device].push((pattern.clone(), unit.clone()));
                        device
                    }
                };
            targets.push((pattern.as_str(), device));
        }

        let n = graph.nodes.len();
        let is_leaf = |i: usize| matches!(graph.nodes[i].op, Op::Input | Op::Constant { .. });
        let display = |i: usize| {
            graph
                .names
                .get(&i)
                .cloned()
                .unwrap_or_else(|| format!("#{i}"))
        };

        // Each op's device.
        let order = graph.topological_sort();
        for (&node, &device) in assigned {
            ensure!(
                node < n && !is_leaf(node),
                "the placement names node {node}, which is not an op of the graph"
            );
            ensure!(
                device < devices.len(),
                "the placement puts {} on device {device}, and there are {} ({})",
                display(node),
                devices.len(),
                names.join(", ")
            );
        }
        // Where the placement or a pin puts an op.
        let asked = |i: usize| {
            let pinned = || {
                let name = display(i);
                let pin = targets
                    .iter()
                    .find(|(pattern, _)| glob_matches(pattern, &name));
                pin.map(|&(_, device)| device)
            };
            assigned.get(&i).copied().or_else(pinned)
        };
        // Ops that share a state go together, wherever any of them is asked for.
        let mut with_state: HashMap<usize, usize> = HashMap::new();
        for group in state_groups(graph, states)? {
            let mut on: Option<(usize, usize)> = None;
            for &i in &group {
                let Some(device) = asked(i) else { continue };
                let &mut (first, other) = on.get_or_insert((i, device));
                ensure!(
                    device == other,
                    "{} is placed on {} and {} on {}, and they share a state, such as a \
                     layer's KV cache, which is in one device's memory; place them together",
                    display(first),
                    names[other],
                    display(i),
                    names[device]
                );
            }
            let device = on.map_or(0, |(_, device)| device);
            with_state.extend(group.into_iter().map(|i| (i, device)));
        }
        let mut device_of: Vec<Option<usize>> = vec![None; n];
        for &i in &order {
            if is_leaf(i) {
                continue;
            }
            device_of[i] = Some(match with_state.get(&i).copied().or_else(|| asked(i)) {
                Some(device) => device,
                None if !graph.names.contains_key(&i) => graph.nodes[i]
                    .inputs
                    .iter()
                    .find_map(|&j| device_of[j])
                    .unwrap_or(0),
                None => 0,
            });
        }

        // Segments: runs of ops on one device. The ops are ordered as a ready list that
        // stays on the current device while it has a ready op, so independent ops on
        // different devices don't interleave into more segments than the graph needs.
        let mut runs: Vec<(usize, Vec<usize>)> = Vec::new();
        {
            let mut waiting: Vec<usize> = (0..n)
                .map(|i| {
                    graph.nodes[i]
                        .inputs
                        .iter()
                        .filter(|&&j| device_of[j].is_some())
                        .count()
                })
                .collect();
            let mut readers: Vec<Vec<usize>> = vec![Vec::new(); n];
            for i in 0..n {
                if device_of[i].is_none() {
                    continue;
                }
                for &j in &graph.nodes[i].inputs {
                    if device_of[j].is_some() {
                        readers[j].push(i);
                    }
                }
            }
            let mut ready: BTreeSet<usize> = (0..n)
                .filter(|&i| device_of[i].is_some() && waiting[i] == 0)
                .collect();
            let mut current = None;
            while let Some(&first) = ready.iter().next() {
                let i = ready
                    .iter()
                    .copied()
                    .find(|&i| device_of[i] == current)
                    .unwrap_or(first);
                ready.remove(&i);
                let device = device_of[i].expect("only ops are scheduled");
                match runs.last_mut() {
                    Some((d, ops)) if *d == device => ops.push(i),
                    _ => runs.push((device, vec![i])),
                }
                current = Some(device);
                for &r in &readers[i] {
                    waiting[r] -= 1;
                    if waiting[r] == 0 {
                        ready.insert(r);
                    }
                }
            }
        }
        ensure!(!runs.is_empty(), "the graph has no ops to run");
        let mut segment_of: Vec<Option<usize>> = vec![None; n];
        for (s, (_, ops)) in runs.iter().enumerate() {
            for &i in ops {
                segment_of[i] = Some(s);
            }
        }

        let mut parts: Vec<Part<'a>> = Vec::with_capacity(runs.len());
        let mut computed: HashMap<usize, (usize, usize)> = HashMap::new();
        for (s, (device, ops)) in runs.iter().enumerate() {
            let mut sub = Graph::new();
            let mut local: HashMap<usize, usize> = HashMap::new();
            // Each of the segment graph's `Input` nodes, and what it reads.
            let mut inputs: Vec<(usize, Source)> = Vec::new();
            let mut crossing: Vec<(usize, usize, usize)> = Vec::new();
            for &i in ops {
                let node = &graph.nodes[i];
                let mut operands = Vec::with_capacity(node.inputs.len());
                for &j in &node.inputs {
                    let at = match local.get(&j) {
                        Some(&at) => at,
                        None => {
                            let src = &graph.nodes[j];
                            let at = if is_leaf(j) {
                                let at = sub.add_node(
                                    src.op.clone(),
                                    vec![],
                                    src.dtype,
                                    src.shape.clone(),
                                );
                                if matches!(src.op, Op::Input) {
                                    inputs.push((at, Source::Feed(j)));
                                }
                                at
                            } else {
                                // Computed by an earlier segment: fed to this one, at the
                                // shape that segment writes.
                                let at =
                                    sub.add_node(Op::Input, vec![], src.dtype, src.shape.clone());
                                inputs.push((at, Source::Value(j)));
                                let (producer, dag) = computed[&j];
                                crossing.push((at, producer, dag));
                                at
                            };
                            if let Some(name) = graph.names.get(&j) {
                                sub.names.insert(at, name.clone());
                            }
                            local.insert(j, at);
                            at
                        }
                    };
                    operands.push(at);
                }
                let at = sub.add_node(node.op.clone(), operands, node.dtype, node.shape.clone());
                if let Some(name) = graph.names.get(&i) {
                    sub.names.insert(at, name.clone());
                }
                local.insert(i, at);
            }

            let options = CompileOptions {
                pins: Pins::from_pairs(unit_pins[*device].clone()),
                memory: memory.clone(),
                input_shapes: crossing_shapes(&parts, &crossing),
                states: states
                    .iter()
                    .flat_map(|slots| slots.caches)
                    .filter_map(|cache| local.get(&cache).copied())
                    .collect(),
                ..CompileOptions::default()
            };
            let model = devices[*device]
                .compile(&sub, lowering, mode, rows, force, &options)
                .with_context(|| {
                    format!(
                        "compiling segment {s} ({} ops, from {}) on {}",
                        ops.len(),
                        display(ops[0]),
                        names[*device]
                    )
                })?;

            let to_dag = model.graph_to_dag();
            let by_dag: HashMap<usize, Source> = inputs
                .iter()
                .map(|&(at, source)| (to_dag[at], source))
                .collect();
            let sources = model
                .feed_nodes()
                .iter()
                .map(|dag| {
                    by_dag.get(dag).copied().ok_or_else(|| {
                        anyhow!(
                            "segment {s} on {} takes a feed for node {dag}, which reads nothing",
                            names[*device]
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let mut operands = Vec::new();
            for dag in model.operand_inputs() {
                match by_dag.get(&dag) {
                    Some(&Source::Feed(input)) => operands.push((input, dag)),
                    Some(&Source::Value(j)) => bail!(
                        "segment {s} on {} loads {} as a parameter, and another device computes \
                         it; a split model can't load a computed value into a parameter slot",
                        names[*device],
                        display(j)
                    ),
                    None => {}
                }
            }
            for &i in ops {
                computed.insert(i, (s, to_dag[local[&i]]));
            }
            let mut exports: Vec<usize> = ops
                .iter()
                .copied()
                .filter(|&i| {
                    graph.nodes.iter().enumerate().any(|(c, consumer)| {
                        consumer.inputs.contains(&i) && segment_of[c].is_some_and(|cs| cs != s)
                    })
                })
                .collect();
            exports.sort_unstable();
            parts.push(Part {
                device: *device,
                model,
                sources,
                exports,
                on_device: Vec::new(),
                operands,
                ops: ops.len(),
                crossing,
            });
        }

        // The feeds, in the order a model of the whole graph on one device takes them.
        let fed: BTreeSet<usize> = parts
            .iter()
            .flat_map(|p| p.sources.iter())
            .filter_map(|s| match *s {
                Source::Feed(i) => Some(i),
                Source::Value(_) => None,
            })
            .collect();
        let (dag, graph_to_dag) = lowering
            .lower_with_mapping(graph, mode)
            .context("lowering the whole graph, for its feed order")?;
        // An input nothing reads takes a feed too, ignored, as it does on one device: the
        // caller gives the same feeds either way.
        let mut read = vec![false; n];
        for node in &graph.nodes {
            for &j in &node.inputs {
                read[j] = true;
            }
        }
        let inputs_by_dag: HashMap<usize, usize> = (0..n)
            .filter(|&i| fed.contains(&i) || (matches!(graph.nodes[i].op, Op::Input) && !read[i]))
            .map(|i| (graph_to_dag[i], i))
            .collect();
        let mut feeds: Vec<usize> = dag
            .topological_sort()
            .into_iter()
            .filter_map(|d| inputs_by_dag.get(&d).copied())
            .collect();
        for &i in &fed {
            if !feeds.contains(&i) {
                feeds.push(i);
            }
        }
        for part in &mut parts {
            for source in &mut part.sources {
                if let Source::Feed(i) = *source {
                    let at = feeds
                        .iter()
                        .position(|&f| f == i)
                        .expect("every fed input is a feed");
                    *source = Source::Feed(at);
                }
            }
        }

        // Which exports pass device to device.
        let on_device: Vec<Vec<bool>> = parts
            .iter()
            .map(|producer| {
                producer
                    .exports
                    .iter()
                    .map(|&j| {
                        producer.model.device_memory()
                            && parts
                                .iter()
                                .filter(|reader| reader.sources.contains(&Source::Value(j)))
                                .all(|reader| {
                                    reader.model.device_memory()
                                        && reader.model.backend() == producer.model.backend()
                                })
                    })
                    .collect()
            })
            .collect();
        for (part, on_device) in parts.iter_mut().zip(on_device) {
            part.on_device = on_device;
        }

        let feed_lens = feeds
            .iter()
            .map(|&i| {
                graph.nodes[i]
                    .shape
                    .iter()
                    .map(|d| d.unwrap_or(rows))
                    .product()
            })
            .collect();
        Ok(Self {
            devices: names,
            parts,
            feeds,
            feed_lens,
            names: graph.names.clone(),
            computed,
            states: states.clone(),
            replayed: 0,
        })
    }

    /// The devices' names, in the order given.
    pub fn devices(&self) -> &[String] {
        &self.devices
    }

    /// Each segment's device and how many ops it runs, in run order.
    pub fn segments(&self) -> Vec<(&str, usize)> {
        self.parts
            .iter()
            .map(|p| (self.devices[p.device].as_str(), p.ops))
            .collect()
    }

    /// The device node `node` of the graph runs on, if it is an op.
    pub fn node_device(&self, node: usize) -> Option<&str> {
        let &(segment, _) = self.computed.get(&node)?;
        Some(&self.devices[self.parts[segment].device])
    }

    /// How many values pass between segments through host memory each run: one per value
    /// and later segment that reads it, which includes a value a later segment on the
    /// same device reads.
    pub fn crossings(&self) -> usize {
        self.parts
            .iter()
            .flat_map(|p| p.sources.iter())
            .filter(|s| matches!(s, Source::Value(_)))
            .count()
    }

    /// How many of the [`Self::crossings`] stay in device memory, copied device to device
    /// (a peer copy between GPUs) rather than through host memory: a value a GPU segment
    /// computes that only GPU segments read. In a run that asks for such a value, it is
    /// read back instead, and its readers copy it in from the host.
    pub fn device_crossings(&self) -> usize {
        let on_device: BTreeSet<usize> = self
            .parts
            .iter()
            .flat_map(|p| p.exports.iter().zip(&p.on_device))
            .filter_map(|(&j, &kept)| kept.then_some(j))
            .collect();
        self.parts
            .iter()
            .flat_map(|p| p.sources.iter())
            .filter(|s| matches!(s, Source::Value(j) if on_device.contains(j)))
            .count()
    }

    /// The graph's `Input` nodes a run takes a feed for, in the order it takes them.
    pub fn feed_nodes(&self) -> &[usize] {
        &self.feeds
    }

    /// [`Self::feed_nodes`]' names, or `#index` for an unnamed one.
    pub fn feed_names(&self) -> Vec<String> {
        self.feeds.iter().map(|&i| self.display(i)).collect()
    }

    /// How many values each feed takes at the compiled row count, in
    /// [`Self::feed_nodes`] order.
    pub fn feed_lens(&self) -> &[usize] {
        &self.feed_lens
    }

    /// The median time of `runs` runs on zeroed feeds, after one run to warm up. A model
    /// with state runs on zeroed state of its own, on its devices, and writes each run's new
    /// rows into its first ones, as its steps do.
    pub fn time(&mut self, outputs: &[usize], runs: usize) -> Result<Duration> {
        let states = self.states.clone();
        let buffers: Vec<[StateBuffer<'a>; 2]> = states
            .iter()
            .map(|slots| self.alloc_state(slots))
            .collect::<Result<_>>()?;
        let updates: Vec<StateUpdate<'_>> = states
            .iter()
            .zip(&buffers)
            .map(|(slots, [k, v])| StateUpdate {
                rows: slots.rows,
                into: [k, v],
            })
            .collect();
        let state_at = |feed: usize| {
            states.iter().zip(&buffers).find_map(|(slots, buffers)| {
                let i = slots.caches.iter().position(|&c| c == feed)?;
                Some(&buffers[i])
            })
        };
        let zeros: Vec<Vec<f32>> = self
            .feeds
            .iter()
            .zip(&self.feed_lens)
            .map(|(&f, &n)| match state_at(f) {
                Some(_) => Vec::new(),
                None => vec![0.0; n],
            })
            .collect();
        let inputs: Vec<Feed<'_>> = self
            .feeds
            .iter()
            .zip(&zeros)
            .map(|(&f, zeros)| state_at(f).map_or(Feed::Copy(zeros), Feed::State))
            .collect();
        self.run_updating(&inputs, outputs, &updates, 0)
            .context("the warm-up run")?;
        let mut times = Vec::with_capacity(runs.max(1));
        for _ in 0..runs.max(1) {
            let started = Instant::now();
            self.run_updating(&inputs, outputs, &updates, 0)?;
            times.push(started.elapsed());
        }
        times.sort_unstable();
        Ok(times[times.len() / 2])
    }

    /// The graph's `Input` nodes whose values ops read from parameter slots; load each with
    /// [`Self::load_operand_f32`].
    pub fn operand_inputs(&self) -> Vec<usize> {
        let inputs: BTreeSet<usize> = self
            .parts
            .iter()
            .flat_map(|p| p.operands.iter().map(|&(input, _)| input))
            .collect();
        inputs.into_iter().collect()
    }

    /// Loads `data` as operand input `input`'s value (a graph node index), in every segment
    /// that reads it.
    pub fn load_operand_f32(&mut self, input: usize, data: &[f32]) -> Result<()> {
        let mut found = false;
        for (s, part) in self.parts.iter_mut().enumerate() {
            for &(i, dag) in &part.operands {
                if i == input {
                    found = true;
                    part.model
                        .load_operand_f32(dag, data)
                        .with_context(|| format!("loading operand {input} into segment {s}"))?;
                }
            }
        }
        ensure!(
            found,
            "node {input} ({}) is not an operand input",
            self.display(input)
        );
        Ok(())
    }

    /// Every named parameter slot, keyed `<node name>.<slot name>` as
    /// [`BackendModel::param_info_named`] keys them, with where to load it.
    pub fn param_info_named(&self) -> Vec<(String, ParamSlot)> {
        self.parts
            .iter()
            .enumerate()
            .flat_map(|(segment, part)| {
                part.model
                    .param_info_named()
                    .into_iter()
                    .map(move |(name, node, param)| {
                        (
                            name,
                            ParamSlot {
                                segment,
                                node,
                                param,
                            },
                        )
                    })
            })
            .collect()
    }

    /// Parameter slot `slot`'s declared shape.
    pub fn param_shape(&self, slot: ParamSlot) -> Option<Vec<usize>> {
        self.parts
            .get(slot.segment)?
            .model
            .param_shape(slot.node, slot.param)
    }

    /// Parameter slot `slot`'s buffer as host memory, for its segment's device to read in
    /// place, where the backend keeps it there (the CPU backends); `None` on a GPU.
    pub fn param_host_slice(&mut self, slot: ParamSlot) -> Result<Option<&mut [f32]>> {
        let part = self
            .parts
            .get_mut(slot.segment)
            .ok_or_else(|| anyhow!("no segment {}", slot.segment))?;
        part.model.param_host_slice(slot.node, slot.param)
    }

    /// Uploads `data` into parameter slot `slot`, on its segment's device.
    pub fn load_param_f32(&mut self, slot: ParamSlot, data: &[f32]) -> Result<()> {
        let part = self
            .parts
            .get_mut(slot.segment)
            .ok_or_else(|| anyhow!("no segment {}", slot.segment))?;
        part.model.load_param_f32(slot.node, slot.param, data)
    }

    /// Makes later runs use `rows` rows, in every segment; see [`BackendModel::set_rows`].
    /// On failure, every segment is back at the rows it had.
    pub fn set_rows(&mut self, rows: usize) -> Result<()> {
        let before = self.parts.first().map_or(rows, |p| p.model.rows());
        if let Err((s, err)) = self.set_rows_in_order(rows) {
            self.set_rows_in_order(before).ok();
            return Err(err.context(format!("segment {s}")));
        }
        Ok(())
    }

    /// Sets every segment's row count in order, each segment's crossing inputs at the
    /// shapes its producers (earlier, so already set) now write. On failure, the segment
    /// that failed.
    fn set_rows_in_order(
        &mut self,
        rows: usize,
    ) -> std::result::Result<(), (usize, anyhow::Error)> {
        for s in 0..self.parts.len() {
            let (done, rest) = self.parts.split_at_mut(s);
            let part = &mut rest[0];
            let inputs = crossing_shapes(done, &part.crossing);
            part.model.set_rows(rows, &inputs).map_err(|e| (s, e))?;
        }
        Ok(())
    }

    /// Prints every segment's node times, as [`BackendModel::set_trace`] does.
    pub fn set_trace(&mut self, trace: bool) {
        for part in &mut self.parts {
            part.model.set_trace(trace);
        }
    }

    /// [`Self::run_feeds`] with every input copied.
    pub fn run(&mut self, inputs: &[&[f32]], outputs: &[usize]) -> Result<Vec<Vec<f32>>> {
        let feeds: Vec<Feed<'_>> = inputs.iter().map(|d| Feed::Copy(d)).collect();
        self.run_feeds(&feeds, outputs)
    }

    /// Runs one forward pass: each segment in turn, on its device. `inputs` are matched to
    /// [`Self::feed_nodes`], in that order; returns the values of the graph nodes in
    /// `outputs` (graph indices, each an op), in that order.
    ///
    /// A state input ([`SplitOptions::states`]) is read in place when fed
    /// [`Feed::State`] with a buffer on its ops' device ([`Self::alloc_state`]).
    pub fn run_feeds(&mut self, inputs: &[Feed<'_>], outputs: &[usize]) -> Result<Vec<Vec<f32>>> {
        let mut values = self.run_values(inputs, outputs, &BTreeSet::new())?;
        take_outputs(&mut values, outputs)
    }

    /// [`Self::run_feeds`], returning every value that crossed between segments or was asked
    /// for, by graph index. Nodes in `stay` are asked for too, and are left in their
    /// device's memory unless something needs them in the host's.
    fn run_values(
        &mut self,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        stay: &BTreeSet<usize>,
    ) -> Result<HashMap<usize, Value>> {
        ensure!(
            inputs.len() == self.feeds.len(),
            "the model takes {} feeds ({}), and was given {}",
            self.feeds.len(),
            self.feed_names().join(", "),
            inputs.len()
        );
        for &o in outputs.iter().chain(stay) {
            ensure!(
                self.computed.contains_key(&o),
                "node {o} ({}) is not an op of the model, so it has no output to return",
                self.display(o)
            );
        }
        let Self {
            parts,
            computed,
            devices,
            replayed,
            names,
            ..
        } = self;
        *replayed = 0;
        let mut values: HashMap<usize, Value> = HashMap::new();
        for s in 0..parts.len() {
            let (done, rest) = parts.split_at_mut(s);
            let part = &mut rest[0];
            let crossing_now = crossing_shapes(done, &part.crossing);
            let (wanted, keep) = wanted(part, s, computed, outputs, stay);
            if wanted.is_empty() {
                continue;
            }
            let dags: Vec<usize> = wanted.iter().map(|o| computed[o].1).collect();
            let out = {
                let feeds: Vec<Feed<'_>> = part
                    .sources
                    .iter()
                    .map(|source| match *source {
                        Source::Feed(i) => inputs[i],
                        // SAFETY: the segment that left the value on its device ran once
                        // in this run, earlier, and runs again only in the next.
                        Source::Value(j) => match &values[&j] {
                            Value::Device(value) => unsafe { Feed::device(*value) },
                            Value::Host(data) => Feed::Borrow(data),
                        },
                    })
                    .collect();
                part.model.run(&feeds, &dags, &keep).with_context(|| {
                    let mut ops: Vec<(usize, usize)> = computed
                        .iter()
                        .filter(|(_, (seg, _))| *seg == s)
                        .map(|(&i, &(_, dag))| (dag, i))
                        .collect();
                    ops.sort_unstable();
                    let ops: Vec<String> = ops
                        .iter()
                        .map(|&(dag, i)| {
                            format!(
                                "{dag}={}",
                                names.get(&i).map_or_else(|| format!("#{i}"), Clone::clone)
                            )
                        })
                        .collect();
                    format!(
                        "running segment {s} on {} at {} rows (its ops by DAG index: {}; inputs from other segments, by the segment graph's index: {crossing_now:?})",
                        devices[part.device],
                        part.model.rows(),
                        ops.join(", ")
                    )
                })?
            };
            *replayed += usize::from(part.model.replayed());
            values.extend(wanted.into_iter().zip(out));
        }
        Ok(values)
    }

    /// The graph's state, as it was declared ([`SplitOptions::states`]).
    pub fn states(&self) -> &[StateSlots] {
        &self.states
    }

    /// The segment that reads the state `slots` declares, which allocates and writes it.
    fn state_part(&self, slots: &StateSlots) -> Result<usize> {
        let reads = |part: &Part<'_>| {
            part.sources.iter().any(|source| match *source {
                Source::Feed(i) => slots.caches.contains(&self.feeds[i]),
                Source::Value(_) => false,
            })
        };
        self.parts
            .iter()
            .position(reads)
            .with_context(|| format!("no op reads the state in nodes {:?}", slots.caches))
    }

    /// Zeroed state for `slots`, one of [`Self::states`], in the memory of the device its
    /// ops run on.
    pub fn alloc_state(&self, slots: &StateSlots) -> Result<[StateBuffer<'a>; 2]> {
        let model = &self.parts[self.state_part(slots)?].model;
        let words = |cache: usize| {
            let feed = self.feeds.iter().position(|&f| f == cache);
            feed.map(|i| self.feed_lens[i])
                .with_context(|| format!("node {cache} isn't a feed of the model"))
        };
        Ok([
            model.alloc_state(words(slots.caches[0])?)?,
            model.alloc_state(words(slots.caches[1])?)?,
        ])
    }

    /// [`Self::run_feeds`], then writes the run's new rows into the state each of `updates`
    /// names, from row `row` on, as [`BackendModel::run_updating`] does. `updates` name graph
    /// indices. The rows are written once every segment has run, without leaving their
    /// device where the state is there too. Fails before running if the rows don't fit.
    pub fn run_updating(
        &mut self,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        updates: &[StateUpdate<'_>],
        row: usize,
    ) -> Result<Vec<Vec<f32>>> {
        // Each update's segment, if the state is on its device, and the word it starts at.
        let mut writes = Vec::with_capacity(updates.len());
        let mut stay = BTreeSet::new();
        let mut asked = outputs.to_vec();
        for update in updates {
            let shape = |node: usize| {
                let &(part, dag) = self
                    .computed
                    .get(&node)
                    .with_context(|| format!("state update: {node} isn't an op of the graph"))?;
                anyhow::Ok(self.parts[part].model.output_shape(dag))
            };
            let [k, v] = [shape(update.rows[0])?, shape(update.rows[1])?];
            let name = || self.display(update.rows[0]);
            ensure!(
                k == v,
                "state update: the keys and values of {} have different shapes, {k:?} and {v:?}",
                name()
            );
            let at = row * k.iter().skip(1).product::<usize>();
            for into in update.into {
                into.check_range(at, k.iter().product())
                    .with_context(|| format!("state update: {}'s rows at row {row}", name()))?;
            }
            let hosts = update.into.map(StateBuffer::is_host);
            ensure!(
                hosts[0] == hosts[1],
                "state update: one buffer of {}'s is in host memory and the other isn't",
                name()
            );
            if hosts[0] {
                asked.extend(update.rows);
                writes.push((None, at));
                continue;
            }
            let slots = self
                .states
                .iter()
                .find(|slots| slots.rows == update.rows)
                .with_context(|| {
                    format!(
                        "state update: {}'s state is on {}, and isn't declared \
                         (SplitOptions::states)",
                        name(),
                        update.into[0].domain()
                    )
                })?;
            let part = self.state_part(slots)?;
            let domain = self.parts[part].model.memory_domain();
            for into in update.into {
                ensure!(
                    into.domain() == domain,
                    "state update: {}'s state is on {}, and its ops run on {domain}",
                    name(),
                    into.domain()
                );
            }
            stay.extend(update.rows);
            writes.push((Some(part), at));
        }
        let mut values = self.run_values(inputs, &asked, &stay)?;
        for (update, (part, at)) in updates.iter().zip(writes) {
            let rows = [&values[&update.rows[0]], &values[&update.rows[1]]];
            let written = match part {
                Some(part) => self.parts[part].model.write_state(update.into, rows, at),
                None => update.into.iter().zip(rows).try_for_each(|(into, rows)| {
                    let Value::Host(data) = rows else {
                        bail!("the rows of state in host memory weren't read back");
                    };
                    into.write(at, data)
                }),
            };
            written.with_context(|| {
                format!("writing the rows {} computes", self.display(update.rows[0]))
            })?;
        }
        take_outputs(&mut values, outputs)
    }

    /// Records the pass that returns `outputs` (graph indices) in every segment on a
    /// backend that records, as CUDA does (teenygrad#473): each stretch of GPU ops becomes
    /// a CUDA graph, replayed by later runs for the same outputs, with the CPU segments run
    /// between replays. A stretch of fewer than `min_launches` launches is left to launch
    /// directly, where a graph's own launch would cost more than it saves. Arguments that
    /// change from step to step, such as an attention op's past length and the address of
    /// the state it reads, are changed in the graph before each replay.
    ///
    /// A model with state ([`SplitOptions::states`]) is recorded for [`Self::run_updating`]
    /// steps that update all of it.
    ///
    /// Replaces any earlier capture. A run for other outputs, or after [`Self::set_rows`]
    /// changes the row count, launches directly.
    pub fn capture(&mut self, outputs: &[usize], min_launches: usize) -> Result<Captured> {
        for &o in outputs {
            ensure!(
                self.computed.contains_key(&o),
                "node {o} ({}) is not an op of the model, so it has no output to capture",
                self.display(o)
            );
        }
        // What a step with its state on the device keeps there ([`Self::run_updating`]).
        let stay: BTreeSet<usize> = self
            .states
            .iter()
            .flat_map(|slots| slots.rows)
            .filter(|row| self.parts[self.computed[row].0].model.device_memory())
            .collect();
        let mut found = Captured::default();
        let Self {
            parts,
            computed,
            devices,
            ..
        } = self;
        for (s, part) in parts.iter_mut().enumerate() {
            part.model.release();
            if !part.model.records() {
                continue;
            }
            let (wanted, _) = wanted(part, s, computed, outputs, &stay);
            if wanted.is_empty() {
                continue;
            }
            let dags: Vec<usize> = wanted.iter().map(|o| computed[o].1).collect();
            let launches = part
                .model
                .capture(&dags)
                .with_context(|| format!("capturing segment {s} on {}", devices[part.device]))?;
            if launches < min_launches {
                part.model.release();
                found.direct += 1;
            } else {
                found.graphs += 1;
            }
        }
        Ok(found)
    }

    /// How many segments replayed a capture in the last run.
    pub fn replayed(&self) -> usize {
        self.replayed
    }

    /// Node `i`'s name, or `#i`.
    fn display(&self, i: usize) -> String {
        self.names
            .get(&i)
            .cloned()
            .unwrap_or_else(|| format!("#{i}"))
    }
}

/// What [`keep_split`] decided, with the times it measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kept {
    /// The split ran faster than the graph on its first device alone.
    Split {
        /// The split's median time.
        split: Duration,
        /// The first device's median time.
        alone: Duration,
    },
    /// The graph on its first device alone ran at least as fast.
    Alone {
        /// The split's median time.
        split: Duration,
        /// The first device's median time.
        alone: Duration,
    },
}

/// Measures `split` against `alone`, the same graph with every op on the first device, both
/// loaded, on zeroed feeds, `runs` times each; the split is kept only if its median time is
/// lower. `outputs` are the graph nodes a run returns, the same for both.
///
/// The keep-only-if-it-wins gate of teenygrad#379, for a split across devices: a split pays
/// for every value that crosses devices, which no cost of the ops alone shows.
pub fn keep_split(
    split: &mut SplitModel<'_>,
    alone: &mut SplitModel<'_>,
    outputs: &[usize],
    runs: usize,
) -> Result<Kept> {
    ensure!(
        split.feeds == alone.feeds,
        "the split and the first device's model take different feeds, so they aren't the same graph"
    );
    let alone_time = alone
        .time(outputs, runs)
        .context("timing the first device alone")?;
    let split_time = split.time(outputs, runs).context("timing the split")?;
    Ok(if split_time < alone_time {
        Kept::Split {
            split: split_time,
            alone: alone_time,
        }
    } else {
        Kept::Alone {
            split: split_time,
            alone: alone_time,
        }
    })
}

/// The fewest launches a GPU stretch needs for [`SplitModel::capture`] to make it a graph:
/// one. On an RTX 5070, a stretch of one or two small launches replayed as a graph ran a
/// toy step in 27 µs where launching it directly took 68 µs (65 against 92 split around
/// the CPU). A replay also skips planning the pass, so no stretch was too short to gain.
pub const MIN_GRAPH_LAUNCHES: usize = 1;

/// What [`SplitModel::capture`] recorded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Captured {
    /// Segments recorded as a graph each.
    pub graphs: usize,
    /// Segments too short to be worth a graph, launched directly.
    pub direct: usize,
}

/// The values of `outputs`, read back by the run that produced `values`.
fn take_outputs(values: &mut HashMap<usize, Value>, outputs: &[usize]) -> Result<Vec<Vec<f32>>> {
    let repeated = |i: usize| outputs[i + 1..].contains(&outputs[i]);
    (0..outputs.len())
        .map(|i| {
            let o = outputs[i];
            let value = if repeated(i) {
                values.get(&o).cloned()
            } else {
                values.remove(&o)
            };
            value
                .with_context(|| format!("node {o} returned no value"))?
                .into_host()
        })
        .collect()
}

/// The graph nodes segment `s` returns in a run for `outputs` and `stay`: what later segments
/// read, and those it computes; and for each, whether it stays in device memory. One of
/// `outputs` is read back, even where later segments would take it on the device; one of
/// `stay` only where a later segment reads it from the host.
fn wanted(
    part: &Part<'_>,
    s: usize,
    computed: &HashMap<usize, (usize, usize)>,
    outputs: &[usize],
    stay: &BTreeSet<usize>,
) -> (Vec<usize>, Vec<bool>) {
    let mut wanted = part.exports.clone();
    let mut on_device = part.on_device.clone();
    for &o in stay {
        if computed[&o].0 == s && !wanted.contains(&o) {
            wanted.push(o);
            on_device.push(part.model.device_memory());
        }
    }
    for &o in outputs {
        if computed[&o].0 != s {
            continue;
        }
        match wanted.iter().position(|&w| w == o) {
            Some(at) => on_device[at] = false,
            None => {
                wanted.push(o);
                on_device.push(false);
            }
        }
    }
    (wanted, on_device)
}

#[cfg(test)]
mod tests {
    use super::device_named;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn test_a_bare_backend_name_means_its_device_0() {
        let devices = names(&["cuda:1", "cuda:0", "x86"]);
        assert_eq!(device_named(&devices, "cuda"), Some(1));
        assert_eq!(device_named(&devices, "cuda:0"), Some(1));
        assert_eq!(device_named(&devices, "cuda:1"), Some(0));
        assert_eq!(device_named(&devices, "x86"), Some(2));
    }

    #[test]
    fn test_a_device_name_not_given_is_not_found() {
        let devices = names(&["cuda:1", "x86"]);
        assert_eq!(device_named(&devices, "cuda"), None, "no cuda:0");
        assert_eq!(device_named(&devices, "cuda:2"), None);
        assert_eq!(device_named(&devices, "x86:0"), None);
    }

    #[test]
    fn test_a_device_given_the_bare_name_is_found_by_it() {
        let devices = names(&["cuda", "x86"]);
        assert_eq!(device_named(&devices, "cuda"), Some(0));
    }
}
