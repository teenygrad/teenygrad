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

//! Runs Inkling-2 a token at a time: compiles each graph once, loads its parameters
//! once, then walks [`super::session::actions`] carrying the state between layers.
//!
//! **One graph per layer, 24 in all, not one per layer execution.** A step is 48
//! executions because the core runs three times, but a second compiled graph for a core
//! layer means a second copy of its 682 MB of expert weights: 8.2 GB that does not fit
//! beside everything else on a 31 GB board. The three passes differ only in their
//! inputs, `msg_scale` among them, so one graph serves them all.
//!
//! The block-state count a layer sees is fixed, which is what lets the graph be shared:
//! each later pass restores the hidden and block states the core was entered with, so a
//! core layer sees the same number of committed blocks on every pass.
//!
//! Prompt tokens go through the same one-token graphs as generated ones. Batching the
//! prompt would need a second set of graphs compiled for its length, and so a second
//! copy of every weight; at a few seconds a token that is the wrong trade here.

#![cfg(feature = "backend")]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Context;
use teeny_core::graph::{DtypeRepr, Graph, Op, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime as runtime;
use teeny_runtime::model::{CompileOptions, Feed, RuntimeModel};
use teeny_runtime::offload::{Group, Side};
use teeny_runtime::split::{ParamSlot, SplitDevice, SplitModel, SplitOptions};
use teeny_runtime::state::{StateBuffer, StateSlots, StateUpdate, state_groups};

use super::config::Inkling2TextConfig;
use super::kernels::attention::PastLen;
use super::model::{LayerInputs, build_embed, build_head, build_layer, build_message_block};
use super::runner::{State, argmax, cache_slots, checkpoint_name, plan};
use super::session::{Action, actions, message_states};
use super::weights::Checkpoint;

/// A compiled graph with its outputs, ready to run.
struct Compiled<'d> {
    model: Net<'d>,
    /// The outputs: DAG indices on one device, graph indices across devices.
    outs: Vec<usize>,
}

/// A graph compiled on one device, or across several ([`Engine::load_split`]).
enum Net<'d> {
    One(Box<RuntimeModel<'d>>),
    Split(SplitModel<'d>),
}

/// A parameter slot of a [`Net`].
#[derive(Debug, Clone, Copy)]
enum Slot {
    /// Node and parameter index.
    One(usize, usize),
    Split(ParamSlot),
}

/// Where a step runs: on the device given, or, for an engine loaded across devices, on
/// the devices each graph was compiled for. A `&runtime::Device` converts to it.
#[derive(Clone, Copy)]
pub enum On<'r, 'd: 'r> {
    /// One device.
    Device(&'r runtime::Device<'d>),
    /// The devices of [`Engine::load_split`].
    Split,
}

impl<'r, 'd: 'r> From<&'r runtime::Device<'d>> for On<'r, 'd> {
    fn from(device: &'r runtime::Device<'d>) -> Self {
        Self::Device(device)
    }
}

impl<'d> Net<'d> {
    fn slots(&self) -> Vec<(String, Slot)> {
        match self {
            Net::One(m) => m
                .param_info_named()
                .map(|(name, node, idx)| (name, Slot::One(node, idx)))
                .collect(),
            Net::Split(m) => m
                .param_info_named()
                .into_iter()
                .map(|(name, slot)| (name, Slot::Split(slot)))
                .collect(),
        }
    }

    fn param_shape(&self, slot: Slot) -> Option<Vec<usize>> {
        match (self, slot) {
            (Net::One(m), Slot::One(node, idx)) => m.param_shape(node, idx).map(<[usize]>::to_vec),
            (Net::Split(m), Slot::Split(slot)) => m.param_shape(slot),
            _ => None,
        }
    }

    fn param_host_slice(&mut self, slot: Slot) -> anyhow::Result<Option<&mut [f32]>> {
        match (self, slot) {
            (Net::One(m), Slot::One(node, idx)) => m.param_host_slice(node, idx),
            (Net::Split(m), Slot::Split(slot)) => m.param_host_slice(slot),
            _ => anyhow::bail!("a parameter slot of another kind of model"),
        }
    }

    fn load(&mut self, slot: Slot, data: &[f32]) -> anyhow::Result<()> {
        match (self, slot) {
            (Net::One(m), Slot::One(node, idx)) => m.load_param_f32(node, idx, data),
            (Net::Split(m), Slot::Split(slot)) => m.load_param_f32(slot, data),
            _ => anyhow::bail!("a parameter slot of another kind of model"),
        }
    }

    fn set_rows(&mut self, rows: usize) -> anyhow::Result<()> {
        match self {
            Net::One(m) => m.set_rows(rows),
            Net::Split(m) => m.set_rows(rows),
        }
    }

    fn run_feeds(
        &mut self,
        on: On<'_, 'd>,
        feeds: &[Feed<'_>],
        outs: &[usize],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        match (self, on) {
            (Net::One(m), On::Device(device)) => m.run_feeds(device, feeds, outs),
            (Net::Split(m), _) => m.run_feeds(feeds, outs),
            (Net::One(_), On::Split) => {
                anyhow::bail!("an engine loaded on one device steps on that device")
            }
        }
    }

    /// [`Self::run_feeds`], then writes the rows `update` names into its state, from row
    /// `row` on.
    fn run_updating(
        &mut self,
        on: On<'_, 'd>,
        feeds: &[Feed<'_>],
        outs: &[usize],
        update: StateUpdate<'_>,
        row: usize,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        match (self, on) {
            (Net::One(m), On::Device(device)) => {
                m.run_updating(device, feeds, outs, &[update], row)
            }
            (Net::Split(m), _) => m.run_updating(feeds, outs, &[update], row),
            (Net::One(_), On::Split) => {
                anyhow::bail!("an engine loaded on one device steps on that device")
            }
        }
    }
}

/// What a worker needs to read one graph's parameters: plain data, so it can
/// cross to a loader thread while the graph itself stays with the device.
struct ReadJob {
    graph: usize,
    names: Vec<String>,
    shapes: Vec<Vec<usize>>,
    layer: usize,
    /// Each slot's parameter buffer as host memory, when the backend has it there:
    /// the worker writes the values in place, and only the rest come back.
    dst: Vec<Option<HostDst>>,
}

/// A parameter buffer's storage, handed to one loader thread to write.
///
/// The buffer belongs to a [`Pending`] graph the main thread holds and does not
/// touch until the job's result comes back, and its heap storage never moves, so
/// one thread at a time writes it.
struct HostDst {
    ptr: *mut f32,
    len: usize,
}

// Safety: see the type's documentation; the job is the only path to the buffer
// while it is out.
unsafe impl Send for HostDst {}

/// What a loader thread sends back for one graph: the values it could not write in
/// place, and how many it did.
struct ReadDone<'a> {
    graph: usize,
    rest: anyhow::Result<Vec<(String, std::borrow::Cow<'a, [f32]>)>>,
    written: usize,
}

impl ReadJob {
    /// Reads the job's slots and writes every one that has a host buffer in place.
    fn run<'a>(self, ck: &'a Checkpoint, private: &mut Option<Checkpoint>) -> ReadDone<'a> {
        let mut written = 0;
        let rest = super::load::read_shared(ck, private, &self.names, &self.shapes, self.layer)
            .and_then(|values| {
                let mut rest = Vec::new();
                for ((slot, value), dst) in values.into_iter().zip(&self.dst) {
                    match dst {
                        Some(d) => {
                            anyhow::ensure!(
                                value.len() == d.len,
                                "{slot}: read {} values for a buffer of {}",
                                value.len(),
                                d.len
                            );
                            // Safety: `HostDst` -- this thread is the buffer's only user
                            // until the result is sent.
                            unsafe { std::slice::from_raw_parts_mut(d.ptr, d.len) }
                                .copy_from_slice(&value);
                            written += 1;
                        }
                        None => rest.push((slot, value)),
                    }
                }
                prefault(&rest);
                Ok(rest)
            });
        ReadDone {
            graph: self.graph,
            rest,
            written,
        }
    }
}

/// A compiled graph whose parameters have not been loaded yet.
struct Pending<'d> {
    model: Net<'d>,
    outs: Vec<usize>,
    slots: Vec<(String, Slot)>,
    layer: usize,
}

/// How a graph with `state` compiles for one device.
fn compile_options(state: Option<&StateSlots>) -> anyhow::Result<CompileOptions> {
    Ok(CompileOptions {
        states: state.into_iter().flat_map(|s| s.caches).collect(),
        ..CompileOptions::from_env()?
    })
}

/// Where [`Engine`] compiles its graphs.
enum Place<'s, 'd> {
    One(&'s runtime::Device<'d>),
    Split {
        devices: &'s [&'s dyn SplitDevice<'d>],
        plan: &'s SplitPlan,
        gpu: usize,
        host: usize,
    },
}

/// Loader threads reading parameters while the main thread compiles. The reads are
/// page faults on the mapped checkpoint and the occasional repack, which a single
/// thread did at about 0.5 GB/s; eight cores share them.
const LOAD_WORKERS: usize = 6;

impl<'d> Pending<'d> {
    /// Lowers `graph` and compiles it. `layer` is what [`checkpoint_name`] resolves
    /// slot names against; graphs that are not a layer (the embedding, the head, the
    /// messages) pass 0, since their slots name top-level tensors.
    #[allow(clippy::too_many_arguments)]
    fn compile(
        place: &Place<'_, 'd>,
        key: &str,
        graph: &Graph,
        outputs: &[SymTensor],
        state: Option<&StateSlots>,
        rows: usize,
        ck: &Checkpoint,
        layer: usize,
        index: usize,
    ) -> anyhow::Result<(Self, ReadJob)> {
        let lowering = TritonLowering::new();
        let (mut model, outs) = match place {
            Place::One(device) => {
                let target = runtime::default_target(device)?;
                let model = RuntimeModel::compile_with(
                    device,
                    graph,
                    &lowering,
                    LoweringMode::Inference,
                    &target,
                    rows,
                    false,
                    &compile_options(state)?,
                )?;
                let graph_to_dag = model.graph_to_dag();
                let outs = outputs.iter().map(|t| graph_to_dag[t.node_id]).collect();
                (Net::One(Box::new(model)), outs)
            }
            Place::Split {
                devices,
                plan,
                gpu,
                host,
            } => {
                let assigned = plan.assigned(key, graph, *gpu, *host);
                let model = SplitModel::compile_options(
                    devices,
                    graph,
                    &lowering,
                    LoweringMode::Inference,
                    rows,
                    false,
                    &SplitOptions {
                        assigned,
                        memory: runtime::memory::MemoryLimits::from_env()?,
                        states: state.copied().into_iter().collect(),
                        ..SplitOptions::default()
                    },
                )
                .with_context(|| format!("compiling {key} across devices"))?;
                (
                    Net::Split(model),
                    outputs.iter().map(|t| t.node_id).collect(),
                )
            }
        };
        let slots = model.slots();
        let names: Vec<String> = slots.iter().map(|(n, _)| n.clone()).collect();
        let missing = super::load::missing(ck, &names, layer);
        anyhow::ensure!(
            missing.is_empty(),
            "layer {layer} has no checkpoint tensor for {missing:?} \
             (resolved through checkpoint_name, e.g. {:?})",
            missing
                .first()
                .map(|(slot, _)| checkpoint_name(slot, layer)),
        );
        let shapes: Vec<Vec<usize>> = slots
            .iter()
            .map(|(name, slot)| {
                model
                    .param_shape(*slot)
                    .ok_or_else(|| anyhow::anyhow!("{name} has no declared shape"))
            })
            .collect::<anyhow::Result<_>>()?;
        let dst = slots
            .iter()
            .zip(&shapes)
            .map(|((_, slot), shape)| {
                let want: usize = shape.iter().product();
                Ok(model
                    .param_host_slice(*slot)?
                    .filter(|s| s.len() == want)
                    .map(|s| HostDst {
                        ptr: s.as_mut_ptr(),
                        len: s.len(),
                    }))
            })
            .collect::<anyhow::Result<_>>()?;
        let job = ReadJob {
            graph: index,
            names,
            shapes,
            layer,
            dst,
        };
        Ok((
            Self {
                model,
                outs,
                slots,
                layer,
            },
            job,
        ))
    }

    /// Copies what a worker could not write in place into the graph's parameter
    /// buffers, and checks that between them every slot was loaded.
    fn fill(&mut self, done: ReadDone<'_>) -> anyhow::Result<()> {
        let values = done.rest?;
        anyhow::ensure!(
            values.len() + done.written == self.slots.len(),
            "layer {}: {} slots, {} written in place and {} returned",
            self.layer,
            self.slots.len(),
            done.written,
            values.len()
        );
        let by_name: HashMap<&str, &[f32]> = values
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_ref()))
            .collect();
        for (name, slot) in &self.slots {
            if let Some(v) = by_name.get(name.as_str()) {
                self.model
                    .load(*slot, v)
                    .with_context(|| format!("loading {name} of layer {}", self.layer))?;
            }
        }
        Ok(())
    }
}

/// Touches one byte in every page of each borrowed value, so a loader thread takes
/// the page faults (the disk reads) rather than the main thread's copy after it.
fn prefault(values: &[(String, std::borrow::Cow<'_, [f32]>)]) {
    let mut sink = 0u32;
    for (_, v) in values {
        if let std::borrow::Cow::Borrowed(slice) = v {
            for chunk in slice.chunks(1024) {
                // Safety: reading an element of a live slice.
                sink ^= unsafe { std::ptr::read_volatile(chunk.as_ptr()) }.to_bits();
            }
        }
    }
    std::hint::black_box(sink);
}

impl<'d> Compiled<'d> {
    fn run(&mut self, on: On<'_, 'd>, feeds: &[&[f32]]) -> anyhow::Result<Vec<Vec<f32>>> {
        let feeds: Vec<Feed<'_>> = feeds.iter().map(|f| Feed::Copy(f)).collect();
        self.model.run_feeds(on, &feeds, &self.outs)
    }

    /// Makes later runs process `rows` tokens; see [`RuntimeModel::set_rows`].
    fn set_rows(&mut self, rows: usize) -> anyhow::Result<()> {
        self.model.set_rows(rows)
    }

    /// Zeroed keys and values for one of the layer's runs, `words` each, where the layer
    /// reads them in place: on the device that runs its attention.
    fn alloc_cache(
        &self,
        place: &Place<'_, 'd>,
        words: usize,
    ) -> anyhow::Result<[StateBuffer<'d>; 2]> {
        match (&self.model, place) {
            (Net::One(m), Place::One(device)) => {
                Ok([m.alloc_state(device, words)?, m.alloc_state(device, words)?])
            }
            (Net::Split(m), _) => {
                let slots = m.states().first().context("a layer has a KV cache")?;
                m.alloc_state(slots)
            }
            (Net::One(_), Place::Split { .. }) => {
                anyhow::bail!("a graph loaded on one device, in an engine across devices")
            }
        }
    }

    /// Runs a layer on `feeds`, its caches among them ([`layer_feeds`]), and writes the new
    /// keys and values into `cache` from row `row` on. They are returned, as the layer's
    /// second and third outputs, only with `rows`.
    fn run_layer(
        &mut self,
        on: On<'_, 'd>,
        feeds: &[Feed<'_>],
        cache: &[StateBuffer<'d>; 2],
        row: usize,
        rows: bool,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let outs: Vec<usize> = (0..self.outs.len())
            .filter(|i| rows || !(1..3).contains(i))
            .map(|i| self.outs[i])
            .collect();
        let update = StateUpdate {
            rows: [self.outs[1], self.outs[2]],
            into: [&cache[0], &cache[1]],
        };
        self.model.run_updating(on, feeds, &outs, update, row)
    }

    /// [`Self::run`] with each input either copied or read in place.
    fn run_feeds(&mut self, on: On<'_, 'd>, feeds: &[Feed<'_>]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.model.run_feeds(on, feeds, &self.outs)
    }
}

/// Builds a graph whose inputs are created in feed order.
struct Builder {
    graph: std::rc::Rc<std::cell::RefCell<Graph>>,
    first: SymTensor,
}

impl Builder {
    /// A graph whose first input is `shape`, `None` for a dimension that follows the
    /// row count: the token count, for a graph that runs on several tokens at once.
    fn new_dyn(shape: &[Option<usize>]) -> Self {
        let (first, graph) = SymTensor::input(DtypeRepr::F32, shape.to_vec());
        Self { graph, first }
    }

    fn input(&self, shape: &[usize]) -> SymTensor {
        let shape: Vec<Option<usize>> = shape.iter().map(|&d| Some(d)).collect();
        self.input_dyn(&shape)
    }

    fn input_dyn(&self, shape: &[Option<usize>]) -> SymTensor {
        let shape: Vec<Option<usize>> = shape.to_vec();
        let node_id =
            self.graph
                .borrow_mut()
                .add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
        SymTensor {
            node_id,
            graph: self.graph.clone(),
            dtype: DtypeRepr::F32,
            shape,
        }
    }
}

/// One layer's graph, as the engine compiles it: the token count left to the row count.
pub(crate) struct LayerGraph {
    builder: Builder,
    out: super::model::Layer,
    /// Its KV cache: the inputs holding it, and the ops computing a step's rows.
    state: StateSlots,
}

impl LayerGraph {
    /// Layer `layer`'s graph, attending over `n_states` block states ([`block_counts`])
    /// and a KV cache of `capacity` rows.
    pub(crate) fn build(
        cfg: &Inkling2TextConfig,
        layer: usize,
        n_states: usize,
        capacity: usize,
        past: &PastLen,
    ) -> Self {
        let hid = cfg.hidden_size;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let kw = cfg.sconv_kernel_size - 1;
        let core = cfg.loop_config.core_start..cfg.loop_config.core_end;
        let t = None;
        let b = Builder::new_dyn(&[t, Some(hid)]);
        let boundary = layer.is_multiple_of(cfg.n_layers_per_attn_res_block);
        let mlp_states = n_states + usize::from(boundary);
        // [T, n, hidden]: the same bytes as the [T * n, hidden] the block
        // attention reads, with the token count leading so it follows the rows.
        let block_states = b.input_dyn(&[t, Some(n_states), Some(hid)]);
        let mlp_block_states = b.input_dyn(&[t, Some(mlp_states), Some(hid)]);
        let k_hist = b.input(&[kw, kv]);
        let v_hist = b.input(&[kw, kv]);
        let attn_hist = b.input(&[kw, hid]);
        let mlp_hist = b.input(&[kw, hid]);
        let k_cache = b.input(&[capacity, kv]);
        let v_cache = b.input(&[capacity, kv]);
        let msgs: Option<Vec<SymTensor>> = core
            .contains(&layer)
            .then(|| (0..4).map(|_| b.input_dyn(&[t, Some(hid)])).collect());
        let scale = msgs.as_ref().map(|_| b.input_dyn(&[t, Some(hid)]));
        let msg_refs: Option<[&SymTensor; 4]> = msgs.as_ref().map(|m| [&m[0], &m[1], &m[2], &m[3]]);
        let inputs = LayerInputs {
            x: &b.first,
            block_states: &block_states,
            n_states,
            mlp_block_states: &mlp_block_states,
            mlp_n_states: mlp_states,
            k_hist: &k_hist,
            v_hist: &v_hist,
            attn_hist: &attn_hist,
            mlp_hist: &mlp_hist,
            k_cache: &k_cache,
            v_cache: &v_cache,
            messages: msg_refs,
            msg_scale: scale.as_ref(),
            // One graph serves the whole sequence, so the bias has to be as wide
            // as the cache can ever be rather than as wide as it is today.
            bias_width: Some(capacity),
        };
        let out = build_layer::<f32>(cfg, layer, &inputs, past.clone());
        let state = StateSlots {
            caches: [k_cache.node_id, v_cache.node_id],
            rows: [out.k.node_id, out.v.node_id],
        };
        Self {
            builder: b,
            out,
            state,
        }
    }

    /// The outputs, in the order the engine reads them.
    fn outputs(&self) -> [&SymTensor; 7] {
        [
            &self.out.out,
            &self.out.k,
            &self.out.v,
            &self.out.conv_in[0],
            &self.out.conv_in[1],
            &self.out.conv_in[2],
            &self.out.conv_in[3],
        ]
    }

    /// Compiles the graph with every unit's variant, for `rows` tokens at most, its
    /// parameters left to the tuner's random ones.
    pub(crate) fn compile_for_tuning<'d>(
        &self,
        device: &runtime::Device<'d>,
        rows: usize,
    ) -> anyhow::Result<RuntimeModel<'d>> {
        let lowering = TritonLowering::new();
        let target = runtime::default_target(device)?;
        let g: &Graph = &self.builder.graph.borrow();
        RuntimeModel::compile_with(
            device,
            g,
            &lowering,
            LoweringMode::Inference,
            &target,
            rows,
            false,
            &runtime::model::CompileOptions {
                policy: runtime::model::VariantPolicy::All,
                ..Default::default()
            },
        )
    }
}

/// How many committed block states each layer sees, by walking the action sequence.
///
/// This has to agree across a core layer's three passes or the graph could not be
/// shared; the walk asserts that rather than assuming it.
pub fn block_counts(cfg: &Inkling2TextConfig) -> anyhow::Result<Vec<usize>> {
    let mut seen: Vec<Option<usize>> = vec![None; cfg.num_hidden_layers];
    let mut blocks = 0usize;
    let mut saved = 0usize;
    for action in actions(cfg) {
        match action {
            Action::SaveCore => saved = blocks,
            Action::RestoreCore => blocks = saved,
            Action::Messages(_) => {}
            Action::PushBlock(_) => blocks += 1,
            Action::Run(step) => match seen[step.layer] {
                None => seen[step.layer] = Some(blocks),
                Some(n) => anyhow::ensure!(
                    n == blocks,
                    "layer {} sees {n} block states on one pass and {blocks} on another, \
                     so one compiled graph cannot serve both",
                    step.layer
                ),
            },
        }
    }
    seen.into_iter()
        .enumerate()
        .map(|(l, n)| n.ok_or_else(|| anyhow::anyhow!("layer {l} never runs")))
        .collect()
}

/// One graph the engine compiles: its key, the layer its slots resolve against, the graph
/// and its outputs, in the order the engine reads them, and how often it runs per token.
pub(crate) struct GraphSpec {
    /// `embed`, `layer<N>`, `messages` or `head`.
    pub(crate) key: String,
    /// The layer [`checkpoint_name`] resolves its slots against; 0 for the graphs that
    /// aren't a layer.
    layer: usize,
    graph: std::rc::Rc<std::cell::RefCell<Graph>>,
    outs: Vec<SymTensor>,
    /// Its runs per token: a core layer's three passes, the messages between them.
    pub(crate) runs: f64,
    /// A layer's KV cache, of which the engine keeps one for each of `runs`.
    state: Option<StateSlots>,
}

impl GraphSpec {
    /// The ops that share the graph's KV cache, by graph index, and the bytes of the caches
    /// the engine keeps for them.
    fn state_group(&self) -> anyhow::Result<Option<Group>> {
        let Some(slots) = self.state else {
            return Ok(None);
        };
        let graph = self.graph.borrow();
        let groups = state_groups(&graph, &[slots])?;
        let words: usize = slots
            .caches
            .iter()
            .map(|&c| {
                let shape = &graph.nodes[c].shape;
                shape.iter().map(|d| d.unwrap_or(1)).product::<usize>()
            })
            .sum();
        Ok(Some(Group {
            nodes: groups.into_iter().flatten().collect(),
            state_bytes: words as u64 * 4 * self.runs as u64,
        }))
    }
}

/// Every graph the engine compiles, in its order: the embedding, the layers, the messages,
/// then the head. Graphs that run per token leave the token count to the row count.
pub(crate) fn graph_specs(
    cfg: &Inkling2TextConfig,
    capacity: usize,
    past: &PastLen,
    mup_width_multiplier: f64,
) -> anyhow::Result<Vec<GraphSpec>> {
    let hid = cfg.hidden_size;
    let blocks = block_counts(cfg)?;
    let mut layer_runs = vec![0usize; cfg.num_hidden_layers];
    let mut message_runs = 0usize;
    for action in actions(cfg) {
        match action {
            Action::Run(step) => layer_runs[step.layer] += 1,
            Action::Messages(_) => message_runs += 1,
            _ => {}
        }
    }
    let t = None;
    let mut specs = Vec::with_capacity(cfg.num_hidden_layers + 3);
    let spec =
        |key: String, layer: usize, b: Builder, outs: Vec<SymTensor>, runs: usize| GraphSpec {
            key,
            layer,
            graph: b.graph,
            outs,
            runs: runs as f64,
            state: None,
        };

    let b = Builder::new_dyn(&[t]);
    let out = build_embed::<f32>(cfg, &b.first);
    specs.push(spec("embed".into(), 0, b, vec![out], 1));

    for (layer, &n_states) in blocks.iter().enumerate().take(cfg.num_hidden_layers) {
        let built = LayerGraph::build(cfg, layer, n_states, capacity, past);
        let outs = built.outputs().into_iter().cloned().collect();
        specs.push(GraphSpec {
            state: Some(built.state),
            ..spec(
                format!("layer{layer}"),
                layer,
                built.builder,
                outs,
                layer_runs[layer],
            )
        });
    }

    let n = message_states(cfg).max(1);
    let b = Builder::new_dyn(&[t, Some(n), Some(hid)]);
    let partial = b.input_dyn(&[t, Some(hid)]);
    let built = build_message_block::<f32>(cfg, &b.first, &partial, n);
    let flat: Vec<SymTensor> = built.iter().flatten().cloned().collect();
    specs.push(spec("messages".into(), 0, b, flat, message_runs));

    // The head sees the block states the last layer left behind: every boundary the token
    // crossed is one block state. The core's later passes restart from its entry state, so
    // each boundary contributes once however many times its layer runs.
    let per = cfg.n_layers_per_attn_res_block;
    let head_states = (0..cfg.num_hidden_layers).filter(|l| l % per == 0).count();
    // Per token like the layers, so a verify step can have every row's logits.
    let b = Builder::new_dyn(&[t, Some(head_states.max(1)), Some(hid)]);
    let partial = b.input_dyn(&[t, Some(hid)]);
    let out = build_head::<f32>(cfg, &partial, &b.first, head_states, mup_width_multiplier);
    specs.push(spec("head".into(), 0, b, vec![out], 1));
    Ok(specs)
}

/// The GPU and the CPU among `devices`, by index: the first device in device memory, and
/// the first in host memory (named `x86` or `riscv`).
fn gpu_and_host(devices: &[&dyn SplitDevice<'_>]) -> anyhow::Result<(usize, usize)> {
    let names: Vec<&str> = devices.iter().map(|d| d.name()).collect();
    let host = names
        .iter()
        .position(|n| matches!(*n, "x86" | "riscv"))
        .ok_or_else(|| {
            anyhow::anyhow!("splitting needs the CPU among the devices, and they are {names:?}")
        })?;
    let gpu = names.iter().position(|n| n.contains(':')).ok_or_else(|| {
        anyhow::anyhow!("splitting needs a GPU among the devices, and they are {names:?}")
    })?;
    Ok((gpu, host))
}

/// The node names of a layer's expert FFN: the experts' quantise and gate/up GEMV
/// (`mlp.experts`), the down GEMV (`mlp.experts_down`), and the SwiGLU, slot ids and
/// scatter-add between and after them (`mlp`). The router (`mlp.gate`) isn't among them.
const EXPERT_NODES: [&str; 3] = ["mlp", "mlp.experts", "mlp.experts_down"];

/// Where an engine loaded across devices runs each graph's ops.
#[derive(Debug, Clone, PartialEq)]
pub enum SplitPlan {
    /// The expert FFNs of these layers on the CPU, everything else on the GPU: llama.cpp's
    /// `--n-cpu-moe`. See [`Self::cpu_experts`].
    CpuExperts(BTreeSet<usize>),
    /// Each graph's ops by graph index, keyed as [`GraphSpec::key`]s: what
    /// [`plan_offload`] places. An op it doesn't name runs on the GPU.
    Placed(BTreeMap<String, BTreeMap<usize, Side>>),
    /// Every op on one side: the CPU alone, as a reference for a split's answers.
    AllOn(Side),
}

impl SplitPlan {
    /// The expert FFNs of `n` layers on the CPU, the layers that run fewest times a token
    /// first (the core's run three times), and of those the last first: Mini's last four
    /// hold MXFP8 experts, twice the bytes of NVFP4's, so they free the most memory.
    pub fn cpu_experts(cfg: &Inkling2TextConfig, n: usize) -> anyhow::Result<Self> {
        let layers = cfg.num_hidden_layers;
        anyhow::ensure!(
            n <= layers,
            "--cpu-experts {n}: the model has {layers} layers"
        );
        let core = cfg.loop_config.core_start..cfg.loop_config.core_end;
        let mut order: Vec<usize> = (0..layers).collect();
        order.sort_by_key(|&l| (core.contains(&l), std::cmp::Reverse(l)));
        Ok(Self::CpuExperts(order.into_iter().take(n).collect()))
    }

    /// Graph `key`'s ops' devices, by graph index, as indices into the devices: `gpu` or
    /// `host`.
    fn assigned(&self, key: &str, graph: &Graph, gpu: usize, host: usize) -> HashMap<usize, usize> {
        let ops = (0..graph.nodes.len())
            .filter(|&i| !matches!(graph.nodes[i].op, Op::Input | Op::Constant { .. }));
        match self {
            SplitPlan::CpuExperts(layers) => {
                let experts_here = key
                    .strip_prefix("layer")
                    .and_then(|l| l.parse::<usize>().ok())
                    .is_some_and(|l| layers.contains(&l));
                ops.map(|i| {
                    let expert = graph
                        .names
                        .get(&i)
                        .is_some_and(|name| EXPERT_NODES.contains(&name.as_str()));
                    (i, if experts_here && expert { host } else { gpu })
                })
                .collect()
            }
            SplitPlan::AllOn(side) => {
                let device = if *side == Side::Host { host } else { gpu };
                ops.map(|i| (i, device)).collect()
            }
            SplitPlan::Placed(graphs) => {
                let sides = graphs.get(key);
                ops.map(|i| {
                    let side = sides.and_then(|s| s.get(&i)).copied().unwrap_or(Side::Gpu);
                    (i, if side == Side::Host { host } else { gpu })
                })
                .collect()
            }
        }
    }
}

/// What [`plan_offload`] decided, for reporting.
#[derive(Debug, Clone)]
pub struct OffloadReport {
    /// The placement, with its estimated time per token and the GPU's weights and KV caches.
    pub placement: runtime::offload::Placement,
    /// The GPU-host link it charged copies over, measured.
    pub link: runtime::place::Link,
    /// Ops placed on the CPU, of all the model's ops.
    pub host_ops: usize,
    /// The model's ops.
    pub ops: usize,
    /// The bytes of weights placed on the CPU.
    pub host_bytes: u64,
    /// Every op's tuned timings on both sides, and where it went: [`Self::table_tsv`].
    pub timings: Vec<OpTiming>,
}

/// One op's timings, as [`plan_offload`] measured them, and the side it placed the op on.
#[derive(Debug, Clone, PartialEq)]
pub struct OpTiming {
    /// The graph's [`GraphSpec::key`]: `layer7`, `head`.
    pub graph: String,
    /// The op's index in its graph.
    pub node: usize,
    /// The op's name, or `#node` for an unnamed one.
    pub name: String,
    /// What it computes: a custom op's name (`llm.expert_gemv_nvfp4`), else the graph op's.
    pub kind: String,
    /// Times its graph runs a token: 3 for the looped core.
    pub runs: f64,
    /// Its kernels' tuned median time on the GPU and the CPU, at each of [`Self::rows`];
    /// `None` where a side couldn't time it, and zero for an op with no launch of its own.
    pub ns: [Vec<Option<f64>>; 2],
    /// The row counts timed: 1 (decoding) and [`MAX_TOKENS`] (a prompt chunk).
    pub rows: Vec<usize>,
    /// The bytes of weights it holds.
    pub weight_bytes: u64,
    /// The side placed on.
    pub side: Side,
}

impl OffloadReport {
    /// [`Self::timings`] as tab-separated values with a header line, one op a line, in
    /// graph order: times in microseconds, and `per_token` each side's cost to a token
    /// (a decoded token's time plus a prompt token's share of a chunk, times `runs`), as
    /// the placement charged it.
    pub fn table_tsv(&self) -> String {
        let mut out = String::from("graph\tnode\tname\tkind\truns\tweight_bytes\tside");
        let rows = self.timings.first().map_or(&[][..], |t| t.rows.as_slice());
        for side in ["gpu", "cpu"] {
            for r in rows {
                out.push_str(&format!("\t{side}_{r}_us"));
            }
        }
        out.push_str("\tgpu_per_token_us\tcpu_per_token_us\n");
        let us = |v: Option<f64>| v.map_or(String::new(), |ns| format!("{:.2}", ns / 1e3));
        for t in &self.timings {
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                t.graph,
                t.node,
                t.name,
                t.kind,
                t.runs,
                t.weight_bytes,
                if t.side == Side::Host { "cpu" } else { "gpu" }
            ));
            for side in &t.ns {
                for r in 0..t.rows.len() {
                    // An op with no launch of its own has no timings, and costs nothing.
                    let v = if side.is_empty() {
                        Some(0.0)
                    } else {
                        side.get(r).copied().flatten()
                    };
                    out.push('\t');
                    out.push_str(&us(v));
                }
            }
            for side in &t.ns {
                let per_token = match side.as_slice() {
                    [Some(one), Some(full)] => {
                        Some((one + full / *t.rows.last().unwrap_or(&1) as f64) * t.runs)
                    }
                    [] => Some(0.0),
                    _ => None,
                };
                out.push('\t');
                out.push_str(&us(per_token));
            }
            out.push('\n');
        }
        out
    }
}

/// A graph op's kind for [`OpTiming::kind`]: a custom op's own name, else the op's.
fn op_kind(op: &Op) -> String {
    let debug = format!("{op:?}");
    if let Some(at) = debug.find("Custom(") {
        let rest = &debug[at + "Custom(".len()..];
        return rest[..rest.find(')').unwrap_or(rest.len())].to_string();
    }
    debug
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or("")
        .to_string()
}

/// Places every graph's ops on the GPU and the CPU among `devices`, so the GPU holds at
/// most `budget` bytes of weights and KV caches (see [`runtime::offload`]). The ops that use
/// a layer's caches go on one side, where the caches are kept, so reading them costs no copy.
///
/// Each graph is timed on both sides ([`SplitDevice::measure`]), on random weights and
/// tuning what the devices' Tune DBs are missing, at one token and at [`MAX_TOKENS`]; an
/// op's cost is a decoded token's plus a prompt token's share of a full step, times the
/// graph's runs per token. Copies are charged over the measured link.
#[allow(clippy::too_many_arguments)]
pub fn plan_offload(
    devices: &[&dyn SplitDevice<'_>],
    cfg: &Inkling2TextConfig,
    capacity: usize,
    mup_width_multiplier: f64,
    budget: u64,
    tune: &runtime::tune::TuneOptions,
    progress: &dyn Fn(&str),
) -> anyhow::Result<(SplitPlan, OffloadReport)> {
    use runtime::offload::Node;
    let (gpu, host) = gpu_and_host(devices)?;
    let link = devices[gpu].measure_link()?.unwrap_or_default();
    progress(&format!(
        "{} <-> host: {:.1} us a copy, {:.1} GB/s",
        devices[gpu].name(),
        link.latency_ns / 1e3,
        link.bytes_per_ns
    ));
    let past = PastLen::default();
    let specs = graph_specs(cfg, capacity, &past, mup_width_multiplier)?;
    let lowering = TritonLowering::new();
    let rows = [1, MAX_TOKENS];
    // A decoded token, plus a prompt token's share of a full step.
    let per_token = |ns: Option<&Vec<Option<f64>>>| -> Option<f64> {
        match ns.map(Vec::as_slice) {
            Some([Some(one), Some(full)]) => Some(one + full / MAX_TOKENS as f64),
            Some(_) => None,
            // An op the lowering left without a launch of its own.
            None => Some(0.0),
        }
    };
    let rng = runtime::tune::Rng::new(0x0ff1_0ad5);
    let mut nodes: Vec<Node> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    let mut timings: Vec<(usize, OpTiming)> = Vec::new();
    // Each graph's first node, in `nodes`.
    let mut starts = Vec::with_capacity(specs.len());
    for spec in &specs {
        progress(&format!("measuring {} on both sides", spec.key));
        let g: &Graph = &spec.graph.borrow();
        let measure = |d: usize| {
            devices[d]
                .measure(
                    g,
                    &lowering,
                    LoweringMode::Inference,
                    &rows,
                    tune,
                    &mut rng.clone(),
                )
                .with_context(|| format!("measuring {} on {}", spec.key, devices[d].name()))
        };
        let (on_gpu, on_host) = (measure(gpu)?, measure(host)?);
        let start = nodes.len();
        starts.push(start);
        if let Some(mut group) = spec.state_group()? {
            group.nodes.iter_mut().for_each(|n| *n += start);
            groups.push(group);
        }
        let caches = spec.state.map_or([usize::MAX; 2], |state| state.caches);
        let outs: BTreeSet<usize> = spec.outs.iter().map(|t| t.node_id).collect();
        for (i, node) in g.nodes.iter().enumerate() {
            let name = format!(
                "{} node {i} ({})",
                spec.key,
                g.names.get(&i).map_or("unnamed", String::as_str)
            );
            let bytes = |shape: &[Option<usize>]| {
                shape.iter().map(|d| d.unwrap_or(1)).product::<usize>() as u64 * 4
            };
            nodes.push(match node.op {
                Op::Input => Node::feed(&name, bytes(&node.shape), spec.runs),
                Op::Constant { .. } => Node {
                    ns: [Some(0.0), Some(0.0)],
                    ..Node::feed(&name, 0, spec.runs)
                },
                _ => {
                    let timed =
                        |m: &runtime::split::Measured| m.ns.get(&i).cloned().unwrap_or_default();
                    timings.push((
                        start + i,
                        OpTiming {
                            graph: spec.key.clone(),
                            node: i,
                            name: g.names.get(&i).cloned().unwrap_or_else(|| format!("#{i}")),
                            kind: op_kind(&node.op),
                            runs: spec.runs,
                            ns: [timed(&on_gpu), timed(&on_host)],
                            rows: rows.to_vec(),
                            weight_bytes: on_gpu
                                .param_bytes
                                .get(&i)
                                .or_else(|| on_host.param_bytes.get(&i))
                                .copied()
                                .unwrap_or(0),
                            side: Side::Gpu,
                        },
                    ));
                    Node {
                        name,
                        // Not the caches, which are where the op runs.
                        preds: node
                            .inputs
                            .iter()
                            .filter(|j| !caches.contains(j))
                            .map(|&j| start + j)
                            .collect(),
                        ns: [per_token(on_gpu.ns.get(&i)), per_token(on_host.ns.get(&i))],
                        runs: spec.runs,
                        param_bytes: on_gpu
                            .param_bytes
                            .get(&i)
                            .or_else(|| on_host.param_bytes.get(&i))
                            .copied()
                            .unwrap_or(0),
                        out_bytes: on_gpu
                            .out_bytes
                            .get(&i)
                            .or_else(|| on_host.out_bytes.get(&i))
                            .copied()
                            .unwrap_or_else(|| bytes(&node.shape)),
                        output: outs.contains(&i),
                    }
                }
            });
        }
    }
    let placement = runtime::offload::place_with_state(&nodes, &groups, budget, link)?;
    let timings: Vec<OpTiming> = timings
        .into_iter()
        .map(|(at, t)| OpTiming {
            side: placement.side[at],
            ..t
        })
        .collect();
    let mut graphs: BTreeMap<String, BTreeMap<usize, Side>> = BTreeMap::new();
    let (mut host_ops, mut ops, mut host_bytes) = (0, 0, 0);
    for (spec, &start) in specs.iter().zip(&starts) {
        let g = spec.graph.borrow();
        let sides = graphs.entry(spec.key.clone()).or_default();
        for (i, node) in g.nodes.iter().enumerate() {
            if matches!(node.op, Op::Input | Op::Constant { .. }) {
                continue;
            }
            let side = placement.side[start + i];
            ops += 1;
            if side == Side::Host {
                host_ops += 1;
                host_bytes += nodes[start + i].param_bytes;
            }
            sides.insert(i, side);
        }
    }
    Ok((
        SplitPlan::Placed(graphs),
        OffloadReport {
            placement,
            link,
            host_ops,
            ops,
            host_bytes,
            timings,
        },
    ))
}

/// The most tokens one [`Engine::step_many`] processes: what every per-token graph
/// is compiled for. A compiled graph runs at any count up to this with one copy of
/// its weights, so this sizes only the activation buffers.
pub const MAX_TOKENS: usize = 16;

/// Compiles every graph's kernels into the kernel cache without loading any weights: what an
/// ahead-of-time build runs (`cargo teeny package`), so a device without `teenyc` finds every
/// kernel cached. The target and cache folder are the runtime's (`TEENYC_CAPABILITY`,
/// `TEENYC_CACHE_DIR`); `force` recompiles kernels that are already cached.
pub fn precompile(
    device: &runtime::Device<'_>,
    cfg: &Inkling2TextConfig,
    capacity: usize,
    force: bool,
) -> anyhow::Result<()> {
    let target = runtime::default_target(device)?;
    for spec in graph_specs(cfg, capacity, &PastLen::default(), 1.0)? {
        let graph: &Graph = &spec.graph.borrow();
        RuntimeModel::compile_with(
            device,
            graph,
            &TritonLowering::new(),
            LoweringMode::Inference,
            &target,
            MAX_TOKENS,
            force,
            &compile_options(spec.state.as_ref())?,
        )
        .with_context(|| format!("compiling {}", spec.key))?;
    }
    Ok(())
}

/// A loaded model, ready to generate.
pub struct Engine<'d> {
    cfg: Inkling2TextConfig,
    layers: Vec<Compiled<'d>>,
    messages: Compiled<'d>,
    embed: Compiled<'d>,
    head: Compiled<'d>,
    past: PastLen,
    /// What the host carries between layers and tokens. Its `k` and `v` are empty: they are
    /// [`Self::caches`].
    state: State,
    /// The keys and values of each cache slot, one for each layer run of a token, in the
    /// memory of the device that runs the layer's attention.
    caches: Vec<[StateBuffer<'d>; 2]>,
    capacity: usize,
    /// Tokens whose keys and values are in the cache.
    pub tokens: Vec<u32>,
    /// Whether [`Self::step_many`] keeps what [`Self::truncate`] needs to undo it.
    /// Off by default: it costs a copy of every convolution window a step.
    keep_undo: bool,
    /// How to undo the last step, when [`Self::keep_undo`] is on.
    undo: Option<StepUndo>,
}

/// One run of one of an engine's graphs, with its inputs and outputs
/// ([`Engine::step_recorded`]), for another engine to repeat ([`Engine::replay`]).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct GraphRun {
    /// `embed`, `layer<N>`, `messages` or `head`.
    pub graph: String,
    which: Which,
    rows: usize,
    past: usize,
    feeds: Vec<Vec<f32>>,
    outs: Vec<Vec<f32>>,
}

/// One of an engine's graphs.
#[derive(Debug, Clone, Copy)]
enum Which {
    Embed,
    Layer(usize),
    Messages,
    Head,
}

impl GraphRun {
    fn new(which: Which, rows: usize, past: usize, feeds: &[&[f32]], outs: &[Vec<f32>]) -> Self {
        Self {
            graph: match which {
                Which::Embed => "embed".to_string(),
                Which::Layer(l) => format!("layer{l}"),
                Which::Messages => "messages".to_string(),
                Which::Head => "head".to_string(),
            },
            which,
            rows,
            past,
            feeds: feeds.iter().map(|f| f.to_vec()).collect(),
            outs: outs.to_vec(),
        }
    }
}

/// Where a layer graph's inputs hold its KV cache: the keys, then the values.
const CACHES_AT: usize = 7;

/// A layer graph's inputs as it takes them: `feeds` copied, with `cache` among them, read in
/// place.
fn layer_feeds<'f>(feeds: &[&'f [f32]], cache: [Feed<'f>; 2]) -> Vec<Feed<'f>> {
    let copied = |feeds: &[&'f [f32]]| feeds.iter().map(|f| Feed::Copy(f)).collect::<Vec<_>>();
    let mut all = copied(&feeds[..CACHES_AT]);
    all.extend(cache);
    all.extend(copied(&feeds[CACHES_AT..]));
    all
}

/// The largest relative error of `b`'s rows from `a`'s, each row compared as a vector.
fn worst_row_error(a: &[f32], b: &[f32], rows: usize) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let width = (a.len() / rows.max(1)).max(1);
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    a.chunks(width)
        .zip(b.chunks(width))
        .map(|(a, b)| {
            let off = norm(&mut a.iter().zip(b).map(|(a, b)| a - b));
            let size = norm(&mut a.iter().copied());
            if off == 0.0 {
                0.0
            } else if off.is_finite() && size > 0.0 {
                off / size
            } else {
                f32::INFINITY
            }
        })
        .fold(0.0, f32::max)
}

/// What a step changed that cannot be undone by shortening the sequence: the
/// convolution windows. The KV caches need no record, since attention reads only up
/// to the sequence length and the next step overwrites what lies past it.
struct StepUndo {
    /// The sequence length before the step.
    start: usize,
    /// Every cache slot's four windows before the step.
    conv_before: Vec<[Vec<f32>; 4]>,
    /// The rows each slot's windows were rolled forward by, per window, in order.
    conv_rows: Vec<[Vec<f32>; 4]>,
}

impl<'d> Engine<'d> {
    /// Keeps, from now on, what [`Self::truncate`] needs to take back the latest step's
    /// tokens. Speculative decoding turns this on; plain decoding has no need of it.
    pub fn keep_undo(&mut self, on: bool) {
        self.keep_undo = on;
        if !on {
            self.undo = None;
        }
    }

    /// Empties the sequence, for a conversation that shares nothing with the cached one.
    ///
    /// The key and value caches need no clearing, since attention reads only up to the
    /// sequence length, but the convolution windows and block states carry over between
    /// tokens and start from zero.
    pub fn reset(&mut self) {
        for slot in &mut self.state.conv {
            for window in slot.iter_mut() {
                window.fill(0.0);
            }
        }
        self.state.blocks.clear();
        self.state.len = 0;
        self.past.set(0);
        self.tokens.clear();
        self.undo = None;
    }

    /// Takes the sequence back to `len` tokens, within the latest step: as if that
    /// step had been given only its first `len - start` tokens.
    ///
    /// This is how rejected draft tokens are discarded. Fails if undo is not kept or
    /// `len` lies outside the latest step.
    pub fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
        let undo = self
            .undo
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("truncate needs keep_undo before the step"))?;
        anyhow::ensure!(
            (undo.start..=self.state.len).contains(&len),
            "can only truncate to {}..={}, not {len}",
            undo.start,
            self.state.len
        );
        let keep = len - undo.start;
        let hid = self.cfg.hidden_size;
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;
        for (slot, (before, rows)) in undo.conv_before.iter().zip(&undo.conv_rows).enumerate() {
            for which in 0..4 {
                let width = if which < 2 { kv } else { hid };
                self.state.conv[slot][which].clone_from(&before[which]);
                let kept = (keep * width).min(rows[which].len());
                self.state
                    .roll_conv(slot, which, &rows[which][..kept], width);
            }
        }
        self.state.len = len;
        self.past.set(len);
        self.tokens.truncate(len);
        Ok(())
    }

    /// Compiles every graph and loads every weight. This is the slow part: the
    /// parameters are around 22 GB for Inkling-2-Mini.
    pub fn load(
        device: &runtime::Device<'d>,
        cfg: Inkling2TextConfig,
        mup_width_multiplier: f64,
        ck: &mut Checkpoint,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        Self::load_on(&Place::One(device), cfg, mup_width_multiplier, ck, capacity)
    }

    /// [`Self::load`] across `devices`, a GPU and the CPU (`SplitDevices::open("cuda:0,x86")`),
    /// each graph's ops placed by `plan`. Each device's weights count against its
    /// `TEENY_MEMORY` limit. Step it with [`On::Split`].
    ///
    /// Fails without a GPU and a CPU among `devices`.
    pub fn load_split(
        devices: &[&dyn SplitDevice<'d>],
        plan: &SplitPlan,
        cfg: Inkling2TextConfig,
        mup_width_multiplier: f64,
        ck: &mut Checkpoint,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        let (gpu, host) = gpu_and_host(devices)?;
        let place = Place::Split {
            devices,
            plan,
            gpu,
            host,
        };
        Self::load_on(&place, cfg, mup_width_multiplier, ck, capacity)
    }

    fn load_on(
        place: &Place<'_, 'd>,
        cfg: Inkling2TextConfig,
        mup_width_multiplier: f64,
        ck: &mut Checkpoint,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        let past = PastLen::default();
        let specs = graph_specs(&cfg, capacity, &past, mup_width_multiplier)?;

        // Every graph that runs per token leaves the token count unknown (`None`) and
        // is compiled for MAX_TOKENS, so one step can take a whole chunk of a prompt.
        // Every shard mapped up front, so loader threads can lend tensors out of a
        // shared checkpoint while this thread compiles the next graph.
        ck.map_all()?;
        let ck: &Checkpoint = ck;
        let timing = std::env::var_os("INKLING2_LOAD_TIMING").is_some();
        let t_load = std::time::Instant::now();
        let (job_tx, job_rx) = std::sync::mpsc::channel::<ReadJob>();
        let job_rx = std::sync::Mutex::new(job_rx);
        // Every graph's parameter buffers, which the loader threads write through raw
        // pointers (`HostDst`). Declared outside the scope so they outlive its threads:
        // `thread::scope` joins them only after the closure returns, and a closure that
        // returned early with an error would otherwise free the buffers while a thread
        // was still writing into one.
        let mut pending: Vec<Option<Pending<'d>>> = Vec::new();
        let (embed, layers, messages, head) = std::thread::scope(|scope| -> anyhow::Result<_> {
            let (res_tx, res_rx) = std::sync::mpsc::channel::<ReadDone<'_>>();
            for _ in 0..LOAD_WORKERS {
                let (jobs, results) = (&job_rx, res_tx.clone());
                scope.spawn(move || {
                    let mut private = None;
                    loop {
                        let job = match jobs.lock().map(|rx| rx.recv()) {
                            Ok(Ok(job)) => job,
                            _ => break,
                        };
                        if results.send(job.run(ck, &mut private)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(res_tx);

            let mut filled = 0usize;
            // Where the main thread's time goes, for INKLING2_LOAD_TIMING.
            let (t_compile, t_fill) = (std::cell::Cell::new(0.0f64), std::cell::Cell::new(0.0f64));
            let fill = |pending: &mut Vec<Option<Pending<'d>>>,
                        done: ReadDone<'_>|
             -> anyhow::Result<()> {
                let p = pending[done.graph]
                    .as_mut()
                    .expect("a graph is compiled before it is read");
                let t = std::time::Instant::now();
                p.fill(done)?;
                t_fill.set(t_fill.get() + t.elapsed().as_secs_f64());
                Ok(())
            };
            let mut stage = |spec: &GraphSpec| -> anyhow::Result<usize> {
                let index = pending.len();
                let t = std::time::Instant::now();
                let g: &Graph = &spec.graph.borrow();
                let (p, job) = Pending::compile(
                    place,
                    &spec.key,
                    g,
                    &spec.outs,
                    spec.state.as_ref(),
                    MAX_TOKENS,
                    ck,
                    spec.layer,
                    index,
                )?;
                t_compile.set(t_compile.get() + t.elapsed().as_secs_f64());
                pending.push(Some(p));
                job_tx
                    .send(job)
                    .map_err(|_| anyhow::anyhow!("the loader threads stopped"))?;
                // Copy what the workers have finished meanwhile, so the pages they
                // faulted in are still cached when they are copied.
                while let Ok(done) = res_rx.try_recv() {
                    fill(&mut pending, done)?;
                    filled += 1;
                }
                Ok(index)
            };
            // The specs are the embedding, the layers in order, the messages, then the head.
            let staged: Vec<usize> = specs
                .iter()
                .map(&mut stage)
                .collect::<anyhow::Result<_>>()?;
            let n_layers = cfg.num_hidden_layers;
            let (embed, layers, messages, head) = (
                staged[0],
                staged[1..=n_layers].to_vec(),
                staged[n_layers + 1],
                staged[n_layers + 2],
            );

            drop(stage);
            drop(job_tx);
            for done in res_rx.iter() {
                fill(&mut pending, done)?;
                filled += 1;
            }
            anyhow::ensure!(
                filled == pending.len(),
                "{filled} of {} graphs loaded",
                pending.len()
            );
            let mut take = |i: usize| -> Compiled<'d> {
                let p = pending[i].take().expect("each graph is taken once");
                Compiled {
                    model: p.model,
                    outs: p.outs,
                }
            };
            if timing {
                eprintln!(
                    "load: compiling {:.1} s, copying {:.1} s on the main thread",
                    t_compile.get(),
                    t_fill.get()
                );
            }
            let layers: Vec<Compiled<'d>> = layers.into_iter().map(&mut take).collect();
            Ok((take(embed), layers, take(messages), take(head)))
        })?;
        if timing {
            eprintln!(
                "load: {:.1} s with {LOAD_WORKERS} loader threads",
                t_load.elapsed().as_secs_f64()
            );
        }

        if let Ok(path) = std::env::var("INKLING2_DUMP_SHAPES") {
            let mut text = String::new();
            for (name, graph) in [("embed", &embed), ("messages", &messages), ("head", &head)] {
                if let Net::One(model) = &graph.model {
                    for (node, shape) in model.node_shapes() {
                        text += &format!("{name}\t{node}\t{shape:?}\n");
                    }
                }
            }
            for (i, graph) in layers.iter().enumerate() {
                if let Net::One(model) = &graph.model {
                    for (node, shape) in model.node_shapes() {
                        text += &format!("layer{i}\t{node}\t{shape:?}\n");
                    }
                }
            }
            std::fs::write(path, text)?;
        }
        // The rows of keys and values are on the devices, so the host holds none.
        let state = State::new(&cfg, 0);
        let words = capacity * cfg.num_key_value_heads * cfg.head_dim;
        let mut caches: Vec<Option<[StateBuffer<'d>; 2]>> = Vec::new();
        caches.resize_with(cache_slots(&cfg), || None);
        for step in plan(&cfg) {
            let cache = layers[step.layer]
                .alloc_cache(place, words)
                .with_context(|| format!("allocating a KV cache of layer {}", step.layer))?;
            caches[step.cache] = Some(cache);
        }
        let caches = caches
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .context("every cache slot belongs to a layer run")?;
        Ok(Self {
            cfg,
            layers,
            messages,
            embed,
            head,
            past,
            state,
            caches,
            capacity,
            tokens: Vec::new(),
            keep_undo: false,
            undo: None,
        })
    }

    /// How an engine loaded across devices runs a token: the segments its graphs run in, and
    /// the values passed between them through host memory. A graph run three times a
    /// token counts three times. Both 0 for an engine on one device.
    pub fn token_segments(&self) -> (usize, usize) {
        let of = |graph: &Compiled<'_>| match &graph.model {
            Net::One(_) => (0, 0),
            Net::Split(m) => (m.segments().len(), m.crossings() - m.device_crossings()),
        };
        let once = [&self.embed, &self.head].map(of);
        let per_action = actions(&self.cfg).into_iter().map(|action| match action {
            Action::Run(step) => of(&self.layers[step.layer]),
            Action::Messages(_) => of(&self.messages),
            _ => (0, 0),
        });
        once.into_iter()
            .chain(per_action)
            .fold((0, 0), |(s, c), (segments, crossings)| {
                (s + segments, c + crossings)
            })
    }

    /// Runs one token through all 48 layer executions and returns its logits.
    pub fn step<'r>(
        &mut self,
        device: impl Into<On<'r, 'd>>,
        token: u32,
    ) -> anyhow::Result<Vec<f32>>
    where
        'd: 'r,
    {
        self.step_many(device, &[token])
    }

    /// Runs `tokens`, up to [`MAX_TOKENS`] of them, through all 48 layer executions
    /// at once, and returns the last one's logits.
    ///
    /// The same computation as [`Self::step`] on each token in turn: attention is
    /// causal within the step, and every per-token state (block states, messages) is
    /// kept per token. What changes is that each weight is read once for all of them,
    /// which is what makes a prompt fast.
    pub fn step_many<'r>(
        &mut self,
        device: impl Into<On<'r, 'd>>,
        tokens: &[u32],
    ) -> anyhow::Result<Vec<f32>>
    where
        'd: 'r,
    {
        let mut rows = self.step_rows(device.into(), tokens, false, None)?;
        Ok(rows.pop().expect("a step has at least one token"))
    }

    /// [`Self::step_many`], returning every token's logits rather than the last's:
    /// what checking a run of drafted tokens needs.
    pub fn step_many_logits<'r>(
        &mut self,
        device: impl Into<On<'r, 'd>>,
        tokens: &[u32],
    ) -> anyhow::Result<Vec<Vec<f32>>>
    where
        'd: 'r,
    {
        self.step_rows(device.into(), tokens, true, None)
    }

    /// [`Self::step_many`], keeping what every graph was given and what it answered, for
    /// [`Self::replay`] on another engine.
    #[doc(hidden)]
    pub fn step_recorded<'r>(
        &mut self,
        device: impl Into<On<'r, 'd>>,
        tokens: &[u32],
    ) -> anyhow::Result<(Vec<f32>, Vec<GraphRun>)>
    where
        'd: 'r,
    {
        let mut runs = Vec::new();
        let mut rows = self.step_rows(device.into(), tokens, false, Some(&mut runs))?;
        let logits = rows.pop().expect("a step has at least one token");
        Ok((logits, runs))
    }

    /// Repeats a run another engine recorded, and returns how far this engine's outputs are
    /// from its: the largest relative error of a token's output, `|a - b| / |a|` as vectors,
    /// and infinite where an output isn't finite. For testing a placement: rounding grows
    /// from layer to layer until the logits of two correct engines differ about as much as a
    /// broken layer's do, where one graph's outputs tell them apart.
    ///
    /// Both engines must be loaded for the same model and context. This one's sequence
    /// doesn't change.
    #[doc(hidden)]
    pub fn replay<'r>(
        &mut self,
        device: impl Into<On<'r, 'd>>,
        run: &GraphRun,
    ) -> anyhow::Result<f32>
    where
        'd: 'r,
    {
        self.past.set(run.past);
        let compiled = match run.which {
            Which::Embed => &mut self.embed,
            Which::Layer(l) => &mut self.layers[l],
            Which::Messages => &mut self.messages,
            Which::Head => &mut self.head,
        };
        compiled.set_rows(run.rows)?;
        let feeds: Vec<&[f32]> = run.feeds.iter().map(Vec::as_slice).collect();
        let feeds = match run.which {
            Which::Layer(_) => {
                let (keys, values) = (feeds[CACHES_AT], feeds[CACHES_AT + 1]);
                let others = [&feeds[..CACHES_AT], &feeds[CACHES_AT + 2..]].concat();
                layer_feeds(&others, [Feed::Borrow(keys), Feed::Borrow(values)])
            }
            _ => feeds.into_iter().map(Feed::Copy).collect(),
        };
        let outs = compiled.run_feeds(device.into(), &feeds)?;
        self.past.set(self.state.len);
        anyhow::ensure!(
            outs.len() == run.outs.len(),
            "{} has {} outputs here and {} where it was recorded",
            run.graph,
            outs.len(),
            run.outs.len()
        );
        Ok(run
            .outs
            .iter()
            .zip(&outs)
            .map(|(a, b)| worst_row_error(a, b, run.rows))
            .fold(0.0, f32::max))
    }

    fn step_rows(
        &mut self,
        device: On<'_, 'd>,
        tokens: &[u32],
        all_rows: bool,
        mut record: Option<&mut Vec<GraphRun>>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        anyhow::ensure!(
            (1..=MAX_TOKENS).contains(&t),
            "a step takes 1 to {MAX_TOKENS} tokens, not {t}"
        );
        anyhow::ensure!(
            self.state.len + t <= self.capacity,
            "the KV cache holds {} tokens, and can't take {t} more after {}",
            self.capacity,
            self.state.len
        );
        for graph in self
            .layers
            .iter_mut()
            .chain([&mut self.embed, &mut self.messages])
        {
            graph.set_rows(t)?;
        }
        self.undo = self.keep_undo.then(|| StepUndo {
            start: self.state.len,
            conv_before: self.state.conv.clone(),
            conv_rows: vec![Default::default(); self.state.conv.len()],
        });
        let hid = self.cfg.hidden_size;
        let kw = self.cfg.sconv_kernel_size - 1;
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let past = self.state.len;
        self.past.set(past);
        // Block states belong to the token being run, not to the sequence: the
        // reference starts each forward pass with an empty stack and fills it at the
        // boundaries it crosses. Keeping the previous token's would both feed the
        // layer graphs a longer tensor than the shape they were compiled for and
        // retrieve from the wrong states. The KV cache and the convolution windows do
        // carry across tokens; these do not.
        self.state.reset_blocks(Vec::new());

        // INKLING2_TRACE names a file to append each layer execution's output to, in
        // order, for bisecting against the reference's own trace.
        let trace_to = std::env::var("INKLING2_TRACE").ok();
        let mut trace: Vec<f32> = Vec::new();
        // What a boundary commits is the layer's INPUT, not its output, and the push
        // happens after the layer has run, by which point `x` is the output.
        let mut layer_input: Vec<f32> = Vec::new();
        let mut dumped_messages = false;

        let ids: Vec<f32> = tokens.iter().map(|&id| id as f32).collect();
        let mut embedded = self.embed.run(device, &[&ids])?;
        if let Some(runs) = record.as_deref_mut() {
            runs.push(GraphRun::new(Which::Embed, t, past, &[&ids], &embedded));
        }
        let mut x = embedded.remove(0);

        // The messages of the pass being run, 12 loop layers by 4 each, and the states
        // the core was entered with.
        let core_start = self.cfg.loop_config.core_start;
        let mut messages: Vec<Vec<f32>> = Vec::new();
        let mut saved: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;
        let zeros_msg = vec![0.0f32; t * hid];
        let ones = vec![1.0f32; t * hid];
        let zeros = vec![0.0f32; t * hid];

        for action in actions(&self.cfg) {
            match action {
                Action::SaveCore => saved = Some((x.clone(), self.state.blocks.clone())),
                Action::RestoreCore => {
                    let (hx, hb) = saved
                        .clone()
                        .expect("the core was saved before a later pass");
                    x = hx;
                    self.state.reset_blocks(hb);
                }
                Action::Messages(_) => {
                    // The reference retrieves from the blocks this pass appended, less
                    // its first, with the previous pass's final hidden state stacked on.
                    let want = message_states(&self.cfg).max(1);
                    let n = self.state.blocks.len();
                    let states = if n >= want {
                        interleave_blocks(&self.state.blocks[n - want..], t, hid)
                    } else {
                        vec![0.0f32; t * want * hid]
                    };
                    messages = self.messages.run(device, &[&states, &x])?;
                    if let Some(runs) = record.as_deref_mut() {
                        let feeds = [states.as_slice(), &x];
                        runs.push(GraphRun::new(Which::Messages, t, past, &feeds, &messages));
                    }
                    // Only the first pass's messages: the dump is a single file, and
                    // the reference dumps pass 1, so writing every pass leaves pass 2's
                    // behind and the comparison silently compares different passes.
                    if let (Some(path), true) = (&trace_to, !dumped_messages) {
                        dumped_messages = true;
                        // The first messages any layer receives, beside the state they
                        // were retrieved from, for bisecting against the reference.
                        let dump = |suffix: &str, v: &[f32]| {
                            let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                            let _ = std::fs::write(path.replace(".bin", suffix), bytes);
                        };
                        if messages.len() >= 4 {
                            let flat: Vec<f32> = messages[..4].iter().flatten().copied().collect();
                            dump(".msg.bin", &flat);
                        }
                        dump(".prevx.bin", &x);
                        dump(".prevblocks.bin", &states);
                    }
                }
                Action::PushBlock(_) => self.state.push_block(&layer_input),
                Action::Run(step) => {
                    layer_input.clone_from(&x);
                    let slot = step.cache;
                    let n_states = self.state.n_blocks();
                    let block_in = self.state.block_input(t);
                    // At a boundary the MLP's stack already holds this layer's input;
                    // the host appends it here rather than the graph, because the
                    // attention before it must still see the shallower stack. Each
                    // token's own input goes on its own stack.
                    let mlp_in = if step.is_boundary {
                        let mut stack = self.state.blocks.clone();
                        stack.push(x.clone());
                        interleave_blocks(&stack, t, hid)
                    } else {
                        block_in.clone()
                    };
                    let conv = &self.state.conv[slot];
                    let mut feeds: Vec<&[f32]> = vec![
                        &x, &block_in, &mlp_in, &conv[0], &conv[1], &conv[2], &conv[3],
                    ];
                    let idx = step.layer - core_start;
                    let on_pass = step.pass.is_some_and(|p| p > 0);
                    if self.cfg.loop_config.core_start <= step.layer
                        && step.layer < self.cfg.loop_config.core_end
                    {
                        for m in 0..4 {
                            feeds.push(match (on_pass, messages.get(idx * 4 + m)) {
                                (true, Some(v)) => v.as_slice(),
                                _ => &zeros_msg,
                            });
                        }
                        feeds.push(if on_pass { &ones } else { &zeros });
                    }
                    anyhow::ensure!(
                        t * n_states * hid == block_in.len(),
                        "layer {} expected {n_states} block states, got {} floats",
                        step.layer,
                        block_in.len()
                    );
                    let cache = &self.caches[slot];
                    // A recorded run holds the caches as the layer read them.
                    let before = record
                        .is_some()
                        .then(|| {
                            let read = |buffer: &StateBuffer<'_>| {
                                let mut rows = vec![0.0f32; buffer.words()];
                                buffer.read(0, &mut rows).map(|()| rows)
                            };
                            anyhow::Ok([read(&cache[0])?, read(&cache[1])?])
                        })
                        .transpose()?;
                    let mut out = self.layers[step.layer].run_layer(
                        device,
                        &layer_feeds(&feeds, [Feed::State(&cache[0]), Feed::State(&cache[1])]),
                        cache,
                        past,
                        before.is_some(),
                    )?;
                    if let (Some(runs), Some(before)) = (record.as_deref_mut(), &before) {
                        let which = Which::Layer(step.layer);
                        let caches = before.iter().map(Vec::as_slice);
                        feeds.splice(CACHES_AT..CACHES_AT, caches);
                        runs.push(GraphRun::new(which, t, past, &feeds, &out));
                        out.drain(1..3);
                    }
                    let [x_new, conv0, conv1, conv2, conv3]: [Vec<f32>; 5] =
                        out.try_into().map_err(|out: Vec<_>| {
                            anyhow::anyhow!("layer {} returned {} values", step.layer, out.len())
                        })?;
                    x = x_new;
                    for (which, data) in [conv0, conv1, conv2, conv3].iter().enumerate() {
                        let width = if which < 2 { kv } else { hid };
                        self.state.roll_conv(slot, which, data, width);
                        if let Some(undo) = self.undo.as_mut() {
                            undo.conv_rows[slot][which].clone_from(data);
                        }
                    }
                    if trace_to.is_some() {
                        trace.extend_from_slice(&x);
                    }
                    let _ = kw;
                }
            }
        }

        if let Some(path) = trace_to {
            // One file per position, so a sequence's traces do not overwrite one
            // another and it is never ambiguous which token a trace belongs to.
            let bytes: Vec<u8> = trace.iter().flat_map(|v| v.to_le_bytes()).collect();
            let at = self.state.len;
            for p in [path.replace(".bin", &format!(".{at}.bin")), path.clone()] {
                std::fs::write(&p, &bytes)
                    .with_context(|| format!("writing the execution trace to {p}"))?;
            }
            // The step's tokens and the block states the head reads, so a host-side
            // reference can rebuild the final-norm hidden and line traces up with ids.
            let ids: Vec<u8> = tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
            let blocks: Vec<u8> = interleave_blocks(&self.state.blocks, t, hid)
                .iter()
                .chain(x.iter())
                .flat_map(|v| v.to_le_bytes())
                .collect();
            for (suffix, data) in [(".ids.bin", &ids), (".blocks.bin", &blocks)] {
                let p = path.replace(".bin", &format!(".{at}{suffix}"));
                std::fs::write(&p, data).with_context(|| format!("writing {p}"))?;
            }
        }
        self.state.len += t;
        self.past.set(self.state.len);
        self.tokens.extend_from_slice(tokens);
        if all_rows {
            self.head.set_rows(t)?;
            let head_blocks = interleave_blocks(&self.state.blocks, t, hid);
            let logits = self.head.run(device, &[&head_blocks, &x])?.remove(0);
            let vocab = logits.len() / t;
            return Ok(logits.chunks(vocab).map(<[f32]>::to_vec).collect());
        }
        // Only the last token's logits are wanted: its block states and hidden state.
        self.head.set_rows(1)?;
        let last = |v: &[f32]| v[(t - 1) * hid..t * hid].to_vec();
        let head_blocks: Vec<f32> = self.state.blocks.iter().flat_map(|b| last(b)).collect();
        let last_x = last(&x);
        let logits = self.head.run(device, &[&head_blocks, &last_x])?;
        if let Some(runs) = record {
            let feeds = [head_blocks.as_slice(), &last_x];
            runs.push(GraphRun::new(Which::Head, 1, past, &feeds, &logits));
        }
        Ok(logits)
    }

    /// The most likely next token, masked to the real vocabulary.
    ///
    /// The unembedding is padded out to `vocab_size` and those rows are not trained, so
    /// an unmasked argmax can land on a padding slot.
    pub fn pick(&self, logits: &[f32]) -> u32 {
        let n = self.cfg.unpadded_vocab_size;
        argmax(&logits[..n.min(logits.len())])
    }

    /// How many tokens are in the cache.
    pub fn len(&self) -> usize {
        self.state.len
    }

    /// Whether nothing has been fed yet.
    pub fn is_empty(&self) -> bool {
        self.state.len == 0
    }

    /// The plan this engine walks, for reporting.
    pub fn executions(&self) -> usize {
        plan(&self.cfg).len()
    }
}

/// `blocks`, each `[T, hidden]` (one row per token), as `[T, blocks, hidden]`: each
/// token's states together, which is how the block attention reads a stack.
fn interleave_blocks(blocks: &[Vec<f32>], tokens: usize, hidden: usize) -> Vec<f32> {
    let n = blocks.len();
    let mut out = vec![0.0f32; tokens * n * hidden];
    for (s, block) in blocks.iter().enumerate() {
        for t in 0..tokens {
            let to = (t * n + s) * hidden;
            out[to..to + hidden].copy_from_slice(&block[t * hidden..(t + 1) * hidden]);
        }
    }
    out
}

/// The graphs `teeny-bench tune` measures for a `prompt`-token prompt: every layer's
/// [`GraphKey`](super::session::GraphKey) at each step size the prompt runs at
/// ([`crate::models::tune::step_rows`] in chunks of [`MAX_TOKENS`]) and at one token, with
/// messages only for the layers that take them. A step size the prompt doesn't run at
/// isn't among them.
pub fn tune_keys(cfg: &Inkling2TextConfig, prompt: usize) -> Vec<super::session::GraphKey> {
    let mut keys = Vec::new();
    for rows in crate::models::tune::step_rows(prompt, MAX_TOKENS) {
        for key in super::session::graph_keys(cfg, rows) {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    keys
}

/// Measures every kernel of [`tune_keys`]'s graphs into `db`, on random weights: no
/// checkpoint is read. A layer's graph is the same with and without messages in the
/// engine (it always has their inputs), so its second key is all hits.
#[allow(clippy::too_many_arguments)]
pub fn tune(
    device: &runtime::Device<'_>,
    cfg: &Inkling2TextConfig,
    capacity: usize,
    prompt: usize,
    db: &mut runtime::tune::TuneDb,
    rng: &mut runtime::tune::Rng,
    options: &runtime::tune::TuneOptions,
    progress: &dyn Fn(&str),
) -> anyhow::Result<runtime::tune::TuneReport> {
    let blocks = block_counts(cfg)?;
    let past = PastLen::default();
    let keys = tune_keys(cfg, prompt);
    let mut report = runtime::tune::TuneReport::default();
    for (layer, &n_states) in blocks.iter().enumerate().take(cfg.num_hidden_layers) {
        let mut rows: Vec<usize> = keys
            .iter()
            .filter(|k| k.layer == layer)
            .map(|k| k.tokens)
            .collect();
        rows.sort_unstable_by(|a, b| b.cmp(a));
        rows.dedup();
        let Some(&most) = rows.first() else {
            continue;
        };
        let graph = LayerGraph::build(cfg, layer, n_states, capacity, &past);
        let mut model = graph
            .compile_for_tuning(device, most)
            .with_context(|| format!("compiling layer {layer} to tune it"))?;
        for tokens in rows {
            progress(&format!("tuning layer {layer} at {tokens} tokens"));
            model.set_rows(tokens)?;
            let got = model
                .tune_into(device, db, rng, options)
                .with_context(|| format!("tuning layer {layer} at {tokens} tokens"))?;
            report.tuned += got.tuned;
            report.skipped += got.skipped;
            report.written += got.written;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini() -> Inkling2TextConfig {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/inkling2-mini-config.json");
        super::super::Inkling2Config::load(&path)
            .expect("the shipped config")
            .text_config
    }

    #[test]
    fn test_cpu_experts_takes_the_layers_run_once_first_the_last_of_them_first() {
        let cfg = mini();
        let layers = |n| match SplitPlan::cpu_experts(&cfg, n).unwrap() {
            SplitPlan::CpuExperts(l) => l.into_iter().collect::<Vec<_>>(),
            other => panic!("{other:?}"),
        };
        // The MXFP8 layers first.
        assert_eq!(layers(4), [20, 21, 22, 23]);
        // Every layer outside the core before any inside it.
        let outside: Vec<usize> = (0..cfg.loop_config.core_start)
            .chain(cfg.loop_config.core_end..cfg.num_hidden_layers)
            .collect();
        assert_eq!(layers(outside.len()), outside);
        assert_eq!(layers(cfg.num_hidden_layers).len(), cfg.num_hidden_layers);
        assert!(SplitPlan::cpu_experts(&cfg, cfg.num_hidden_layers + 1).is_err());
    }

    #[test]
    fn test_cpu_experts_puts_only_the_chosen_layers_expert_ffn_on_the_cpu() {
        let cfg = mini();
        let specs = graph_specs(&cfg, 64, &PastLen::default(), 1.0).unwrap();
        let plan = SplitPlan::CpuExperts([23].into());
        let (gpu, host) = (0, 1);
        for spec in &specs {
            let g = spec.graph.borrow();
            let assigned = plan.assigned(&spec.key, &g, gpu, host);
            let ops = (0..g.nodes.len())
                .filter(|&i| !matches!(g.nodes[i].op, Op::Input | Op::Constant { .. }))
                .count();
            assert_eq!(assigned.len(), ops, "{}: every op is placed", spec.key);
            for (&i, &device) in &assigned {
                let name = g.names.get(&i).map_or("", String::as_str);
                let want = if spec.key == "layer23" && EXPERT_NODES.contains(&name) {
                    host
                } else {
                    gpu
                };
                assert_eq!(device, want, "{} node {i} ({name})", spec.key);
            }
        }
        let layer23 = specs.iter().find(|s| s.key == "layer23").unwrap();
        let g = layer23.graph.borrow();
        let on_host = plan
            .assigned("layer23", &g, gpu, host)
            .values()
            .filter(|&&d| d == host)
            .count();
        // Gate/up's quantiser and GEMV, the SwiGLU, the down GEMV and the scatter-add at
        // least; the router stays.
        assert!(on_host >= 4, "{on_host} ops on the CPU");
        assert!(
            g.names.values().any(|n| n == "mlp.gate"),
            "the router is named mlp.gate, and stays on the GPU"
        );
    }

    #[test]
    fn test_the_timings_table_has_a_line_an_op_with_each_sides_cost_to_a_token() {
        let report = OffloadReport {
            placement: runtime::offload::Placement::default(),
            link: runtime::place::Link::default(),
            host_ops: 1,
            ops: 2,
            host_bytes: 64,
            timings: vec![
                OpTiming {
                    graph: "layer7".into(),
                    node: 42,
                    name: "mlp.experts".into(),
                    kind: "llm.expert_gemv_nvfp4".into(),
                    runs: 3.0,
                    ns: [
                        vec![Some(10_000.0), Some(32_000.0)],
                        vec![Some(40_000.0), None],
                    ],
                    rows: vec![1, 16],
                    weight_bytes: 64,
                    side: Side::Host,
                },
                OpTiming {
                    graph: "head".into(),
                    node: 3,
                    name: "#3".into(),
                    kind: "Add".into(),
                    runs: 1.0,
                    ns: [Vec::new(), Vec::new()],
                    rows: vec![1, 16],
                    weight_bytes: 0,
                    side: Side::Gpu,
                },
            ],
        };
        let table = report.table_tsv();
        let lines: Vec<Vec<&str>> = table.lines().map(|l| l.split('\t').collect()).collect();
        assert_eq!(
            lines[0],
            [
                "graph",
                "node",
                "name",
                "kind",
                "runs",
                "weight_bytes",
                "side",
                "gpu_1_us",
                "gpu_16_us",
                "cpu_1_us",
                "cpu_16_us",
                "gpu_per_token_us",
                "cpu_per_token_us"
            ]
        );
        // (10 + 32 / 16) x 3 on the GPU; the CPU couldn't time 16 rows.
        assert_eq!(
            lines[1],
            [
                "layer7",
                "42",
                "mlp.experts",
                "llm.expert_gemv_nvfp4",
                "3",
                "64",
                "cpu",
                "10.00",
                "32.00",
                "40.00",
                "",
                "36.00",
                ""
            ]
        );
        // An op with no launch of its own costs nothing, in every column.
        assert_eq!(lines[2][7..], ["0.00"; 6]);
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn test_an_ops_kind_is_a_custom_ops_own_name() {
        assert_eq!(op_kind(&Op::Add), "Add");
        assert_eq!(op_kind(&Op::Input), "Input");
    }

    #[test]
    fn test_graph_specs_count_each_graphs_runs_a_token() {
        let cfg = mini();
        let specs = graph_specs(&cfg, 64, &PastLen::default(), 1.0).unwrap();
        assert_eq!(specs.len(), cfg.num_hidden_layers + 3);
        let runs = |key: &str| specs.iter().find(|s| s.key == key).unwrap().runs;
        assert_eq!(runs("embed"), 1.0);
        assert_eq!(runs("layer0"), 1.0);
        assert_eq!(runs(&format!("layer{}", cfg.loop_config.core_start)), 3.0);
        assert_eq!(runs("head"), 1.0);
        assert!(runs("messages") >= 1.0);
    }

    #[test]
    fn test_a_layers_state_group_holds_a_cache_for_each_of_its_runs() {
        let cfg = mini();
        let capacity = 128;
        let specs = graph_specs(&cfg, capacity, &PastLen::default(), 1.0).unwrap();
        let cache = (2 * capacity * cfg.num_key_value_heads * cfg.head_dim * 4) as u64;
        for spec in &specs {
            let group = spec.state_group().unwrap();
            assert_eq!(
                group.is_some(),
                spec.key.starts_with("layer"),
                "{}",
                spec.key
            );
            let Some(group) = group else { continue };
            assert_eq!(group.state_bytes, cache * spec.runs as u64, "{}", spec.key);
            let slots = spec.state.unwrap();
            let graph = spec.graph.borrow();
            // The attention reads both, and the ops computing the new rows are with it.
            assert!(slots.rows.iter().all(|r| group.nodes.contains(r)));
            let reads = |n: &&usize| {
                slots
                    .caches
                    .iter()
                    .all(|c| graph.nodes[**n].inputs.contains(c))
            };
            assert_eq!(group.nodes.iter().filter(reads).count(), 1, "{}", spec.key);
        }
    }

    #[test]
    fn test_worst_row_error_is_the_worst_tokens() {
        let a = [3.0, 4.0, 30.0, 40.0];
        assert_eq!(worst_row_error(&a, &a, 2), 0.0);
        // The second token is off by 5 of 50; over both as one vector it would look smaller.
        let b = [3.0, 4.0, 33.0, 44.0];
        assert!((worst_row_error(&a, &b, 2) - 0.1).abs() < 1e-6);
        assert_eq!(worst_row_error(&a, &b[..2], 2), f32::INFINITY);
        assert_eq!(
            worst_row_error(&a, &[f32::NAN, 4.0, 30.0, 40.0], 2),
            f32::INFINITY
        );
    }
}
