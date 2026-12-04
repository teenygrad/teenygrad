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

#![cfg(any(
    feature = "cuda",
    feature = "qemu",
    feature = "riscv",
    feature = "x86",
    feature = "xpu"
))]

use std::collections::HashMap;

use anyhow::Context;
use teeny_core::graph::{DtypeRepr, Graph, Op, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_test::model::{Feed, RuntimeModel, runtime};

use super::config::Inkling2TextConfig;
use super::kernels::attention::PastLen;
use super::paging::{PAGE, Pager, Span, fill_all};
use super::kernels::kv_pack16::{KvPack16Op, kv_pack16_words};
use super::kernels::kv_quant::{KvQuantOp, kv_quant_words};
use super::model::{
    LayerInputs, build_embed, build_head_norm, build_head_parts, build_head_rows, build_layer,
    build_message_block, build_norm,
};
use super::naming::RecordNamed;
use super::runner::{State, argmax, cache_slots, checkpoint_name, plan, slot_layer};
use super::session::{Action, actions, message_states};
use super::weights::Checkpoint;
use teeny_core::graph::CustomData;

/// A compiled graph with its outputs, ready to run.
pub(super) struct Compiled<'d> {
    pub(super) model: RuntimeModel<'d>,
    pub(super) outs: Vec<usize>,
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
    model: RuntimeModel<'d>,
    outs: Vec<usize>,
    slots: Vec<(String, usize, usize)>,
    layer: usize,
    /// The device the graph was compiled for, which its weights are copied to.
    on: usize,
}

/// Loader threads reading parameters while the main thread compiles. The reads are
/// page faults on the mapped checkpoint and the occasional repack, which a single
/// thread did at about 0.5 GB/s; eight cores share them.
const LOAD_WORKERS: usize = 6;

impl<'d> Pending<'d> {
    /// Lowers `graph` and compiles it. `layer` is what [`checkpoint_name`] resolves
    /// slot names against; graphs that are not a layer (the embedding, the head, the
    /// messages) pass 0, since their slots name top-level tensors.
    fn compile(
        device: &runtime::Device<'d>,
        graph: &Graph,
        outputs: &[&SymTensor],
        rows: usize,
        ck: &Checkpoint,
        layer: usize,
        index: usize,
    ) -> anyhow::Result<(Self, ReadJob)> {
        let lowering = TritonLowering::new();
        let target = runtime::default_target(device)?;
        let mut model = RuntimeModel::compile(
            device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            rows,
            false,
        )?;
        if whole_outputs() {
            model.assume_whole_outputs();
        }
        let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
        let names: Vec<String> = slots.iter().map(|(n, _, _)| n.clone()).collect();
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
            .map(|(name, node, idx)| {
                model
                    .param_shape(*node, *idx)
                    .map(<[usize]>::to_vec)
                    .ok_or_else(|| anyhow::anyhow!("{name} has no declared shape"))
            })
            .collect::<anyhow::Result<_>>()?;
        let graph_to_dag = model.graph_to_dag();
        let outs = outputs.iter().map(|t| graph_to_dag[t.node_id]).collect();
        let dst = slots
            .iter()
            .zip(&shapes)
            .map(|((_, node, idx), shape)| {
                let want: usize = shape.iter().product();
                Ok(model
                    .param_host_slice(*node, *idx)?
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
                on: 0,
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
        for (name, node, idx) in &self.slots {
            if let Some(v) = by_name.get(name.as_str()) {
                self.model
                    .load_param_f32(*node, *idx, v)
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
    pub(super) fn run(
        &mut self,
        device: &runtime::Device<'d>,
        feeds: &[&[f32]],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        self.model.run(device, feeds, &self.outs)
    }

    /// Makes later runs process `rows` tokens; see [`RuntimeModel::set_rows`].
    pub(super) fn set_rows(&mut self, rows: usize) -> anyhow::Result<()> {
        self.model.set_rows(rows)
    }

    /// Runs with `feeds`, leaving the outputs on the device: their pointers and lengths.
    fn run_device(
        &mut self,
        device: &runtime::Device<'d>,
        feeds: &[Feed<'_>],
    ) -> anyhow::Result<Vec<(*const f32, usize)>> {
        self.model.run_feeds_device(device, feeds, &self.outs)
    }

    /// [`Self::run`] with each input either copied or read in place.
    fn run_feeds(
        &mut self,
        device: &runtime::Device<'d>,
        feeds: &[Feed<'_>],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        self.model.run_feeds(device, feeds, &self.outs)
    }
}

/// Builds a graph whose inputs are created in feed order.
pub(super) struct Builder {
    pub(super) graph: std::rc::Rc<std::cell::RefCell<Graph>>,
    pub(super) first: SymTensor,
}

impl Builder {
    fn new(shape: &[usize]) -> Self {
        let (first, graph) =
            SymTensor::input(DtypeRepr::F32, shape.iter().map(|&d| Some(d)).collect());
        Self { graph, first }
    }

    /// A graph whose first input is `shape`, `None` for a dimension that follows the
    /// row count: the token count, for a graph that runs on several tokens at once.
    pub(super) fn new_dyn(shape: &[Option<usize>]) -> Self {
        let (first, graph) = SymTensor::input(DtypeRepr::F32, shape.to_vec());
        Self { graph, first }
    }

    fn input(&self, shape: &[usize]) -> SymTensor {
        let shape: Vec<Option<usize>> = shape.iter().map(|&d| Some(d)).collect();
        self.input_dyn(&shape)
    }

    pub(super) fn input_dyn(&self, shape: &[Option<usize>]) -> SymTensor {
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

/// The most tokens one [`Engine::step_many`] processes: what every per-token graph
/// is compiled for. A compiled graph runs at any count up to this with one copy of
/// its weights, so this sizes only the activation buffers.
pub const MAX_TOKENS: usize = 128;

/// A loaded model, ready to generate.
pub struct Engine<'d> {
    cfg: Inkling2TextConfig,
    layers: Vec<Compiled<'d>>,
    messages: Compiled<'d>,
    embed: Compiled<'d>,
    /// The whole head, unless it is split ([`Self::split_head`]).
    head: Option<Compiled<'d>>,
    past: PastLen,
    /// What the paged full-attention layers see as the sequence's length: their hot
    /// buffers' rows ([`Pager::vlen`]). The same as `past` when nothing is paged.
    vpast: PastLen,
    /// The host side of paging, when [`paged_hot`] is on.
    pager: Option<Pager>,
    /// The cache slots paged, in the pager's order.
    paged_slots: Vec<usize>,
    /// Each paged slot's latest token's queries, `[heads * head_dim]`, on its device:
    /// what pages are chosen by.
    qstash: Vec<Option<runtime::Buffer<'d, f32>>>,
    /// The hot buffer's length when the current step began, which its appends follow.
    vstart: usize,
    /// Whether a prompt chunk ran since pages were last chosen: the next decoded token
    /// chooses them again, by the new turn's queries.
    query_stale: bool,
    /// Hot-buffer layouts made so far, and the count at the mark: a rewind past a
    /// layout made since must lay the buffers out again, before the next step.
    layouts: usize,
    mark_layouts: usize,
    relayout_due: bool,
    state: State,
    /// Tokens whose keys and values are in the cache.
    pub tokens: Vec<u32>,
    /// Whether [`Self::step_many`] keeps what [`Self::truncate`] needs to undo it.
    /// Off by default: it costs a copy of every convolution window a step.
    keep_undo: bool,
    /// How to undo the last step, when [`Self::keep_undo`] is on.
    undo: Option<StepUndo>,
    /// The state in device memory, which plain steps run on.
    resident: Resident<'d>,
    /// Whether `resident` holds steps `state` has not seen.
    host_stale: bool,
    /// The last resident step's tap states for the draft model, `[T, 4, hidden]`,
    /// when [`mtp_enabled`]: what [`super::mtp::Drafter::append`] takes.
    pub last_taps: Vec<f32>,
    /// Which device each graph runs on.
    place: Placement,
    /// The embedding table, `[vocab, hidden]`, when [`host_embed`]: the embedding
    /// graph is then only its norm, fed the gathered rows.
    embed_table: Option<Vec<f32>>,
    /// Image embeddings by key token ([`IMAGE_KEY`]): each takes the place of its
    /// token's embedding, after `embed_norm`, as the reference's do.
    image_rows: HashMap<u32, Vec<f32>>,
    /// Each device's captured decode step ([`step_graphs`]), made on first use.
    graphs: Vec<Option<runtime::StepGraph>>,
    /// One-token steps run so far: the first runs as it is queued, which sizes the
    /// buffers its graph then reuses.
    decode_steps: usize,
    /// Set when a captured step failed: steps run as they are queued from then on.
    graphs_failed: bool,
    /// Each device's `copy_many` kernel ([`Self::copy_many`]), loaded on first use.
    copiers: Vec<Option<runtime::Program<'static, teeny_test::model::PackedKernel>>>,
    /// Whether the caller only ever takes the greedy pick ([`Self::set_greedy`]).
    greedy: bool,
    /// The argmax kernel and its one-word output on the head's device, made on
    /// first use.
    pickers: Vec<Option<DevicePicker<'d>>>,
    /// The head split across the two GPUs by vocabulary ([`split_head_rows`]), for
    /// greedy decode steps; the whole `head` serves every other step.
    split_head: Option<SplitHead<'d>>,
    /// The last step's greedy pick, when the device made it rather than returning
    /// the logits: [`Self::pick`] of the step's empty logits gives it.
    device_pick: Option<u32>,
    /// The second device, when the model is split over two: the engine opens it,
    /// while the caller's device is the first. Declared last so that it is dropped
    /// after every buffer and program allocated on it.
    second: Option<runtime::Device<'d>>,
}

/// The greedy pick made on the head's device (`logits_argmax.cu`): a decoded
/// token then copies back one word, not a vocabulary of logits (0.8 MB, half a
/// millisecond over the second GPU's narrow link).
struct DevicePicker<'d> {
    program: runtime::Program<'static, teeny_test::model::PackedKernel>,
    out: runtime::Buffer<'d, f32>,
}

/// The head of a model split over two GPUs, split again by vocabulary: the second
/// GPU (which runs the last layers) forms the normed hidden state and the logits of
/// rows `start ..`, the first those of rows `.. start` from a copy of the state, at
/// the same time. The unembedding is a 460 MB read a token; on the 5060 alone, at
/// its bandwidth, it was 1.1 ms of the step while the 5070 Ti waited.
struct SplitHead<'d> {
    /// The last block-attention residual and the norm, on the head's device.
    norm: Compiled<'d>,
    /// Rows `start ..` of the unembedding, on the head's device.
    hi: Compiled<'d>,
    /// Rows `.. start`, on [`SPLIT_HEAD_LO_DEVICE`].
    lo: Compiled<'d>,
    /// The normed hidden state of up to [`MAX_TOKENS`] rows, copied to the first
    /// device for `lo`.
    lo_in: runtime::Buffer<'d, f32>,
    start: usize,
}

/// The device the first rows of a split head run on: the caller's, the faster.
const SPLIT_HEAD_LO_DEVICE: usize = 0;

/// Where to split the head's vocabulary between the two GPUs, if it is split: on
/// CUDA with the head on the second device, unless `INKLING2_SPLIT_HEAD=0`. The first
/// device takes `INKLING2_HEAD_SHARE` of the rows, in whole blocks of the int8
/// linear's lanes: by default two thirds, the 5070 Ti's share of the two cards'
/// memory bandwidth, so both halves take about as long.
fn split_head_rows(cfg: &Inkling2TextConfig, place: &Placement) -> Option<usize> {
    if !cfg!(feature = "cuda")
        || place.head == SPLIT_HEAD_LO_DEVICE
        || std::env::var("INKLING2_SPLIT_HEAD").is_ok_and(|v| v == "0")
    {
        return None;
    }
    let share: f64 = std::env::var("INKLING2_HEAD_SHARE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2.0 / 3.0);
    let lanes = crate::kernels::linear::I8_LANES;
    let start = ((cfg.vocab_size as f64 * share) as usize / lanes) * lanes;
    (start > 0 && start < cfg.vocab_size && cfg.vocab_size % lanes == 0).then_some(start)
}

/// Blocks the argmax kernel spreads a vocabulary over (at most its `MAX_BLOCKS`).
const PICK_BLOCKS: u32 = 64;

/// `INKLING2_DUMP_TAPS=<file>`: append, for every token stepped, its id and the four
/// hidden states the speculative draft model (`mtp.safetensors`) reads from the
/// target: the inputs of layer executions 5, 23 and 41 and the head's normed hidden
/// state. Records are `u32` token, then `4 * hidden` `f32`, little-endian. For
/// measuring the draft model offline; it slows every step.
fn dump_taps() -> Option<std::path::PathBuf> {
    std::env::var_os("INKLING2_DUMP_TAPS")
        .filter(|v| !v.is_empty())
        .map(Into::into)
}

/// Whether the speculative draft model is on (`INKLING2_MTP` names its file): then
/// every step keeps the target's tap states in [`Engine::last_taps`].
pub fn mtp_enabled() -> bool {
    std::env::var_os("INKLING2_MTP").is_some_and(|v| !v.is_empty())
}

/// The layer executions whose inputs [`dump_taps`] records.
const TAP_VISITS: [usize; 3] = [5, 23, 41];

/// Keys a cache slot of `layer` holds for a sequence of `capacity`: a sliding-window
/// layer sees only its window, so it keeps a ring of the window plus a step, which
/// a step's appends cannot wrap onto keys a later query still sees, even when the
/// step is cut back to its first token ([`Engine::truncate`]).
pub fn cache_rows(cfg: &Inkling2TextConfig, layer: usize, capacity: usize) -> usize {
    // INKLING2_NO_RING=1 keeps whole caches, to check the rings against.
    let no_ring = std::env::var_os("INKLING2_NO_RING").is_some_and(|v| v == "1");
    if cfg.is_sliding(layer) && !no_ring {
        capacity.min(cfg.sliding_window_size + MAX_TOKENS)
    } else if let Some(hot) = paged_hot(capacity) {
        hot
    } else {
        capacity
    }
}

/// Whether a slot of `layer` is a ring: a sliding-window layer's, holding fewer rows
/// than the capacity. A paged slot ([`paged_hot`]) holds fewer too, but never wraps.
fn ring_slot(cfg: &Inkling2TextConfig, layer: usize, capacity: usize) -> bool {
    cfg.is_sliding(layer) && cache_rows(cfg, layer, capacity) < capacity
}

/// The rows of each full-attention slot's hot buffer when its keys and values are
/// paged to host memory ([`super::paging`]), or `None` when the whole context stays on
/// the device: `INKLING2_KV_HOT=<tokens>` sizes it (65536 by default) and `0` turns
/// paging off. Paging is on when the context is longer than the hot buffer, with
/// [`kv16`]'s bf16 rows.
pub fn paged_hot(capacity: usize) -> Option<usize> {
    let hot = match std::env::var("INKLING2_KV_HOT") {
        Ok(v) => v.parse::<usize>().ok()?,
        Err(_) => 65_536,
    };
    let hot = hot / PAGE * PAGE;
    (hot >= 16 * PAGE && capacity > hot && kv16(capacity)).then_some(hot)
}

/// Whether the full-attention layers' caches hold int8 rows ([`kv_quant`]): a
/// quarter of the memory, so a context of a million tokens fits in 17 GB, for a
/// small change in the numbers. `INKLING2_KV8=1` or `0` decides; otherwise it is on
/// for contexts above 128K tokens, and off below, where the f32 cache fits.
///
/// [`kv_quant`]: super::kernels::kv_quant
pub fn kv8(capacity: usize) -> bool {
    match std::env::var("INKLING2_KV8").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        // Only teeny-xpu has the SYCL kernels int8 rows need.
        _ => cfg!(all(feature = "xpu", not(feature = "x86"))) && capacity > 131_072,
    }
}

/// Whether the full-attention layers' caches hold bf16 pairs
/// ([`kv_pack16`](super::kernels::kv_pack16)) rather than f32: half the memory, read by
/// the Triton attention kernel, so it serves backends without [`kv8`]'s SYCL kernel.
/// `INKLING2_KV16=1` or `0` decides; otherwise it is on above 32K tokens where int8
/// rows are not, which on two consumer GPUs is where f32 caches stop fitting.
pub fn kv16(capacity: usize) -> bool {
    if kv8(capacity) {
        return false;
    }
    match std::env::var("INKLING2_KV16").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => !cfg!(all(feature = "xpu", not(feature = "x86"))) && capacity > 32_768,
    }
}

/// Words a cache slot of `layer` keeps a token in: an int8 row for a full-attention
/// layer when [`kv8`], else the f32 row.
pub fn cache_row_words(cfg: &Inkling2TextConfig, layer: usize, capacity: usize) -> usize {
    let (kvh, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    if kv8(capacity) && !cfg.is_sliding(layer) {
        kv_quant_words(kvh, hd)
    } else if kv16(capacity) {
        // The sliding-window rings too: small, but with their copies at the mark they
        // are a third of a gigabyte on the first of two cards.
        kv_pack16_words(kvh, hd)
    } else {
        kvh * hd
    }
}

/// Each cache slot's size in words.
fn cache_words(cfg: &Inkling2TextConfig, capacity: usize) -> Vec<usize> {
    (0..cache_slots(cfg))
        .map(|slot| {
            let layer = slot_layer(cfg, slot);
            cache_rows(cfg, layer, capacity) * cache_row_words(cfg, layer, capacity)
        })
        .collect()
}

/// The most block states a token carries in [`Resident`]: above Inkling-2-Mini's, which
/// [`Engine::load`] checks. Each device keeps four buffers of this many blocks of
/// [`MAX_TOKENS`] rows, so it is no larger than it needs to be.
const MAX_BLOCKS: usize = 16;

/// Rows a convolution window can slide before it is moved back to the start: two full
/// steps, so a step that is cut back (`Engine::truncate`) still finds its rows.
const CONV_SLACK: usize = 2 * MAX_TOKENS;

/// The sequence state kept in device memory, so a step's 48 layer executions hand it
/// on without the host reading or writing it: each layer reads the previous one's
/// output where it lies, and the KV appends, the convolution rolls and the block
/// stack are queued copies. Only the logits come back.
///
/// [`State`] stays the host's copy, for the paths that need the values themselves
/// (tracing, undo); [`Engine::pull`] and [`Engine::push`] move it across.
struct Resident<'d> {
    k: Vec<runtime::Buffer<'d, f32>>,
    v: Vec<runtime::Buffer<'d, f32>>,
    /// Each convolution window slides forward through a buffer of
    /// [`CONV_SLACK`] more rows than it holds: the window is the `keep` words at
    /// `pos`, and an update appends after it and moves `pos` on, one copy.
    conv: Vec<[runtime::Buffer<'d, f32>; 4]>,
    pos: Vec<[usize; 4]>,
    /// Where each window started before the latest step appended to it, and that
    /// step's start: what [`Engine::truncate`] needs, since moving `pos` back is the
    /// whole undo.
    undo_pos: Vec<[usize; 4]>,
    undo_start: Option<usize>,
    /// Each window's length and row width, in words.
    keep: [usize; 4],
    width: [usize; 4],
    n_blocks: usize,
    /// The buffers every layer reads, one set per device the model is split over:
    /// a GeForce card cannot read another's memory, so a step that moves to the next
    /// device copies its hidden state and block states over ([`Self::cross`]).
    sh: Vec<Shared<'d>>,
    /// The device whose [`Shared`] buffers the step is using now.
    cur: usize,
    /// A copy of every convolution window at a marked point of the sequence (see
    /// [`Engine::mark`]), with the tokens up to it.
    mark: Vec<[runtime::Buffer<'d, f32>; 4]>,
    mark_tokens: Option<Vec<u32>>,
    /// A copy of each ring slot's keys and values at the mark: a ring overwrites
    /// keys the marked sequence still needs once the sequence moves on past it.
    mark_kv: Vec<Option<[runtime::Buffer<'d, f32>; 2]>>,
    /// Whether each slot is a ring (fewer rows than the capacity).
    ring: Vec<bool>,
}

/// The per-step buffers of [`Resident`] that layers on one device read.
struct Shared<'d> {
    /// This step's block states, block `s` at `s * t * hidden`: for one token, already
    /// the `[n, hidden]` layout the graphs read.
    blocks: runtime::Buffer<'d, f32>,
    /// Interleaved block stacks, built when a step has more than one token.
    stack: runtime::Buffer<'d, f32>,
    stack2: runtime::Buffer<'d, f32>,
    saved_x: runtime::Buffer<'d, f32>,
    /// The hidden states a speculative step taps for the draft model
    /// ([`TAP_VISITS`]), copied here during the step and read once it has run, so a
    /// graphed step need not stop to read them.
    taps: runtime::Buffer<'d, f32>,
    /// Where the hidden state lands when a step moves onto this device.
    landing: runtime::Buffer<'d, f32>,
    /// Zeros enough for any feed, and ones for `msg_scale`.
    zeros: runtime::Buffer<'d, f32>,
    ones: runtime::Buffer<'d, f32>,
}

/// Which device each graph of a model split over devices runs on.
///
/// The core's layers must share one device: its later passes read the messages and
/// the saved entry state where the first pass left them.
#[derive(Clone, Debug)]
struct Placement {
    layer: Vec<usize>,
    core: usize,
    head: usize,
}

impl Placement {
    /// `INKLING2_SPLIT` names the layers on the second device: a list of layers and
    /// ranges (`0,18-23`), or one number `<layer>` for that layer onwards; `none` keeps
    /// everything on the first. The head goes with the last layer, the core's message
    /// block with the core.
    ///
    /// With two devices and no setting, the layers after the core go on the second: the
    /// core's three passes run on the first (faster) device, and on cards of 16 and
    /// 8 GB, with the embedding table on the host ([`host_embed`]), each keeps about a
    /// gigabyte to spare beside a 128K-token cache.
    fn new(cfg: &Inkling2TextConfig, devices: usize) -> anyhow::Result<Self> {
        let n = cfg.num_hidden_layers;
        let core = cfg.loop_config.core_start..cfg.loop_config.core_end;
        let second: Vec<usize> = match std::env::var("INKLING2_SPLIT").ok().as_deref() {
            Some("0") | Some("none") | Some("") => Vec::new(),
            Some(v) if !v.contains([',', '-']) => {
                let from = v
                    .parse::<usize>()
                    .map_err(|_| anyhow::anyhow!("INKLING2_SPLIT={v:?} is not a layer number"))?;
                (from..n).collect()
            }
            Some(v) => parse_layers(v)?,
            None if devices >= 2 => (core.end..n).collect(),
            None => Vec::new(),
        };
        anyhow::ensure!(
            second.iter().all(|&l| l < n),
            "INKLING2_SPLIT: the model has {n} layers, 0..{n}"
        );
        anyhow::ensure!(
            second.is_empty() || devices >= 2,
            "INKLING2_SPLIT puts layers on a second device, and {devices} is listed"
        );
        let layer: Vec<usize> = (0..n).map(|l| usize::from(second.contains(&l))).collect();
        anyhow::ensure!(
            core.clone().all(|l| layer[l] == layer[core.start]),
            "INKLING2_SPLIT would cut the core ({core:?}), whose layers share a device"
        );
        Ok(Self {
            core: layer[core.start],
            head: layer[n - 1],
            layer,
        })
    }

    fn devices(&self) -> usize {
        1 + usize::from(self.layer.contains(&1))
    }
}

/// Layers and ranges, `0,18-23`.
fn parse_layers(v: &str) -> anyhow::Result<Vec<usize>> {
    let num = |s: &str| {
        s.trim()
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("INKLING2_SPLIT={v:?}: {s:?} is not a layer number"))
    };
    let mut out = Vec::new();
    for part in v.split(',').filter(|p| !p.trim().is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => out.extend(num(a)?..=num(b)?),
            None => out.push(num(part)?),
        }
    }
    Ok(out)
}

/// Whether the compiled graphs skip zeroing outputs (see
/// [`RuntimeModel::assume_whole_outputs`]): on CUDA, where every kernel Inkling-2 runs
/// stores its whole output -- the int8 linear combines a split `K` itself rather than
/// adding into its output -- and greedy output is identical either way, decode and a
/// 4K-token prompt alike. `INKLING2_ZERO_OUTPUTS=1` zeroes them again.
pub fn whole_outputs() -> bool {
    cfg!(feature = "cuda") && std::env::var("INKLING2_ZERO_OUTPUTS").map_or(true, |v| v != "1")
}

/// The most tokens a step may have and still be captured as a graph: a speculative
/// step's anchor and drafts.
const GRAPH_MAX_TOKENS: usize = 8;

/// Key tokens of image embeddings start here, above every vocabulary id: a prompt's
/// image placeholders are replaced by keys derived from the image and the position
/// within it, so a cached or saved prompt with one image never matches another's.
pub const IMAGE_KEY: u32 = 1 << 31;

/// The placeholder an image key embeds as (`<|unused_200054|>`, the processor's
/// `image_token`) before its image's row replaces it.
pub const IMAGE_TOKEN: u32 = 200_054;

/// Whether `id` is an image key ([`IMAGE_KEY`]).
pub fn is_image_key(id: u32) -> bool {
    id >= IMAGE_KEY
}

/// How many layer runs a graphed step's segment holds before it is launched and the
/// next one recorded (`INKLING2_GRAPH_CUT`, 0 for one graph a device). Recording a
/// step costs the host about a third of the GPUs' time; launched in pieces, the GPU
/// runs the first layers while the host records the rest instead of waiting for all.
fn graph_cut_layers() -> usize {
    std::env::var("INKLING2_GRAPH_CUT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
}

/// Whether one-token steps are captured as CUDA graphs ([`runtime::StepGraph`]): where
/// the backend has them, unless `INKLING2_CUDA_GRAPHS=0`. A decoded token is about two
/// thousand launches and copies, whose driver time on the host exceeded the GPUs' own.
pub fn step_graphs() -> bool {
    runtime::STEP_GRAPHS && std::env::var("INKLING2_CUDA_GRAPHS").map_or(true, |v| v != "0")
}

/// Whether token embeddings are gathered on the host from a copy of the table rather
/// than by a kernel on the device: `INKLING2_HOST_EMBED=1` or `0`, else on for CUDA.
/// A token reads one 9 KB row of a table that takes 0.9 GB of device memory even as
/// bf16, memory a 128K-token cache needs more on two consumer GPUs.
pub fn host_embed() -> bool {
    match std::env::var("INKLING2_HOST_EMBED").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(feature = "cuda"),
    }
}

/// `words` as little-endian bytes.
pub(crate) fn write_words(w: &mut impl std::io::Write, words: &[f32]) -> anyhow::Result<()> {
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    w.write_all(&bytes)?;
    Ok(())
}

/// `n` words [`write_words`] wrote.
pub(crate) fn read_words(r: &mut impl std::io::Read, n: usize) -> anyhow::Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn dptr(b: &runtime::Buffer<'_, f32>) -> *mut f32 {
    b.as_device_ptr()
}

fn copy(dst: *mut f32, src: *const f32, words: usize) -> anyhow::Result<()> {
    runtime::copy_words(dst, src, words)
}

impl<'d> Resident<'d> {
    fn new(
        devices: &[&runtime::Device<'d>],
        place: &Placement,
        cfg: &Inkling2TextConfig,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        use teeny_core::device::Device as _;
        let host = State::with_words(cfg, &cache_words(cfg, capacity));
        let hid = cfg.hidden_size;
        // Allocations go to the current device, so each one names its own.
        let alloc = |d: usize, words: usize| -> anyhow::Result<runtime::Buffer<'d, f32>> {
            runtime::make_current(devices[d])?;
            let mut b = devices[d].buffer::<f32>(words.max(1))?;
            runtime::zero_fill(&mut b, &vec![0.0; words.max(1)])?;
            Ok(b)
        };
        let big = MAX_BLOCKS * MAX_TOKENS * hid;
        let sh = (0..devices.len())
            .map(|d| -> anyhow::Result<Shared<'d>> {
                let mut ones = alloc(d, MAX_TOKENS * hid)?;
                {
                    use teeny_core::device::buffer::Buffer as _;
                    ones.to_device(&vec![1.0f32; MAX_TOKENS * hid])?;
                }
                Ok(Shared {
                    blocks: alloc(d, big)?,
                    stack: alloc(d, big)?,
                    stack2: alloc(d, big)?,
                    saved_x: alloc(d, MAX_TOKENS * hid)?,
                    taps: alloc(d, TAP_VISITS.len() * MAX_TOKENS * hid)?,
                    landing: alloc(d, MAX_TOKENS * hid)?,
                    zeros: alloc(d, big)?,
                    ones,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let slot_dev: Vec<usize> = (0..host.k.len())
            .map(|slot| place.layer[slot_layer(cfg, slot)])
            .collect();
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let width = [kv, kv, hid, hid];
        let keep = [0, 1, 2, 3].map(|w| host.conv.first().map_or(0, |c| c[w].len()));
        let mut conv = Vec::new();
        let mut mark = Vec::new();
        for slot in 0..host.conv.len() {
            let d = slot_dev[slot];
            let m: Vec<_> = (0..4)
                .map(|w| alloc(d, keep[w]))
                .collect::<anyhow::Result<_>>()?;
            mark.push(m.try_into().map_err(|_| anyhow::anyhow!("four windows"))?);
            let mut w = Vec::new();
            for which in 0..4 {
                w.push(alloc(d, keep[which] + CONV_SLACK * width[which])?);
            }
            conv.push(w.try_into().map_err(|_| anyhow::anyhow!("four windows"))?);
        }
        let per_slot = |bufs: &[Vec<f32>]| -> anyhow::Result<Vec<runtime::Buffer<'d, f32>>> {
            bufs.iter()
                .enumerate()
                .map(|(slot, c)| alloc(slot_dev[slot], c.len()))
                .collect()
        };
        let out = Self {
            k: per_slot(&host.k)?,
            v: per_slot(&host.v)?,
            pos: vec![[0; 4]; host.conv.len()],
            undo_pos: vec![[0; 4]; host.conv.len()],
            undo_start: None,
            conv,
            keep,
            width,
            n_blocks: 0,
            sh,
            cur: 0,
            mark,
            mark_tokens: None,
            mark_kv: host
                .k
                .iter()
                .enumerate()
                .map(|(slot, c)| -> anyhow::Result<_> {
                    Ok(
                        if ring_slot(cfg, slot_layer(cfg, slot), capacity) {
                            Some([
                                alloc(slot_dev[slot], c.len())?,
                                alloc(slot_dev[slot], c.len())?,
                            ])
                        } else {
                            None
                        },
                    )
                })
                .collect::<anyhow::Result<_>>()?,
            ring: (0..host.k.len())
                .map(|slot| ring_slot(cfg, slot_layer(cfg, slot), capacity))
                .collect(),
        };
        runtime::make_current(devices[0])?;
        Ok(out)
    }

    /// The current device's shared buffers.
    fn s(&self) -> &Shared<'d> {
        &self.sh[self.cur]
    }

    /// Moves the step onto device `to`, if it is not there: makes it current and
    /// copies the hidden state `x` (`words` of it) and the `t`-token block states
    /// over. Returns where `x` is now.
    fn cross(
        &mut self,
        devices: &[&runtime::Device<'d>],
        to: usize,
        x: *const f32,
        words: usize,
        t: usize,
        hid: usize,
    ) -> anyhow::Result<*const f32> {
        if to == self.cur {
            return Ok(x);
        }
        // The copies below run in `to`'s context, which does not wait for the kernels
        // still queued on this device.
        runtime::synchronize()?;
        runtime::make_current(devices[to])?;
        let landing = dptr(&self.sh[to].landing);
        copy(landing, x, words)?;
        let blocks = self.n_blocks * t * hid;
        if blocks > 0 {
            copy(
                dptr(&self.sh[to].blocks),
                dptr(&self.sh[self.cur].blocks),
                blocks,
            )?;
        }
        self.cur = to;
        Ok(landing)
    }

    fn window(&self, slot: usize, which: usize) -> &runtime::Buffer<'d, f32> {
        &self.conv[slot][which]
    }

    /// Where window `which` of `slot` starts.
    fn window_ptr(&self, slot: usize, which: usize) -> *mut f32 {
        // Safety: `pos` stays within the buffer (see `roll_conv`).
        unsafe { dptr(&self.conv[slot][which]).add(self.pos[slot][which]) }
    }

    /// [`State::roll_conv`] on the device: the window becomes its last `keep` words of
    /// (window ++ `x`). The rows are always appended after the window, never copied
    /// over it, so the window before them stays where it was and undoing part of the
    /// step only moves `pos` (see `undo_pos`).
    ///
    /// Returns the append, `(dst, src, words)`, for the caller to queue with the
    /// layer's other copies ([`Engine::copy_many`]); a wrap back to the buffer's
    /// start, which the append may overlap, is queued here first.
    fn roll_conv(
        &mut self,
        slot: usize,
        which: usize,
        x: *const f32,
        len: usize,
    ) -> anyhow::Result<(*mut f32, *const f32, usize)> {
        let keep = self.keep[which];
        let room = keep + CONV_SLACK * self.width[which];
        let base = dptr(&self.conv[slot][which]);
        let mut pos = self.pos[slot][which];
        anyhow::ensure!(
            len <= MAX_TOKENS * self.width[which],
            "convolution rows: {len} words"
        );
        if pos + keep + len > room {
            // Back to the start; `pos` is far past `keep`, so the ranges do not overlap.
            anyhow::ensure!(pos >= keep, "convolution window slack too small");
            copy(base, unsafe { base.add(pos) }, keep)?;
            pos = 0;
        }
        self.undo_pos[slot][which] = pos;
        self.pos[slot][which] = pos + len;
        // Safety: inside the buffer, checked above.
        Ok((unsafe { base.add(pos + keep) }, x, len))
    }

    /// Block `s`'s rows, `[t, hidden]`.
    fn block(&self, s: usize, t: usize, hid: usize) -> *mut f32 {
        // Safety: `s < MAX_BLOCKS` and `t <= MAX_TOKENS` keep it inside.
        unsafe { dptr(&self.s().blocks).add(s * t * hid) }
    }

    /// Blocks `from..to` interleaved as `[t, to - from, hidden]`, the layout the
    /// graphs read: in place for one token, else copied into `into`.
    fn interleaved(
        &self,
        into: &runtime::Buffer<'d, f32>,
        from: usize,
        to: usize,
        t: usize,
        hid: usize,
    ) -> anyhow::Result<Feed<'static>> {
        let n = to - from;
        if n == 0 {
            return Ok(Feed::Device(dptr(&self.s().zeros), 0));
        }
        if t == 1 {
            return Ok(Feed::Device(self.block(from, 1, hid), n * hid));
        }
        let base = dptr(into);
        for s in 0..n {
            // Block s's t rows to every n-th row from s: one strided copy.
            // Safety: within `into`'s `MAX_BLOCKS * MAX_TOKENS * hidden` words.
            runtime::copy_rows(
                unsafe { base.add(s * hid) },
                n * hid,
                self.block(from + s, t, hid),
                hid,
                hid,
                t,
            )?;
        }
        Ok(Feed::Device(base, t * n * hid))
    }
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
    /// Whether the full-attention caches are paged to host memory ([`paged_hot`]).
    pub fn paged(&self) -> bool {
        self.pager.is_some()
    }

    /// The pager's index of cache slot `slot`, if it is paged.
    fn paged_index(&self, slot: usize) -> Option<usize> {
        self.paged_slots.iter().position(|&s| s == slot)
    }

    /// Sets what the paged layers see as the sequence's length from the real one.
    fn sync_vpast(&mut self) {
        let v = self.pager.as_ref().map_or(self.state.len, |p| p.vlen(self.state.len));
        self.vstart = v;
        self.vpast.set(v);
    }

    /// The device a cache slot's layer runs on, `first` being the caller's.
    fn slot_device<'a>(&'a self, first: &'a runtime::Device<'d>, slot: usize) -> &'a runtime::Device<'d> {
        match self.place.layer[slot_layer(&self.cfg, slot)] {
            0 => first,
            _ => self.second.as_ref().expect("a second device holds the layer"),
        }
    }

    /// Before a step of `t` tokens: lays the hot buffers out again when the step would
    /// overflow them, or when a decoded token follows a prompt and so has the new
    /// turn's queries to choose pages by.
    fn page_before(&mut self, device: &runtime::Device<'d>, t: usize) -> anyhow::Result<()> {
        let Some(p) = &self.pager else {
            return Ok(());
        };
        let len = self.state.len;
        let new_turn = self.query_stale && t <= GRAPH_MAX_TOKENS && p.layout.is_some();
        let due = self.relayout_due;
        if p.full(len, t) || new_turn || due {
            let started = std::time::Instant::now();
            self.flush_pages(device)?;
            self.lay_out(device, len, due)?;
            self.query_stale = false;
            self.relayout_due = false;
            if std::env::var_os("INKLING2_TIMING").is_some() || new_turn || len % 4096 < t {
                let p = self.pager.as_ref().expect("paged");
                eprintln!(
                    "inkling2: paged {len} tokens into {} rows ({} pages chosen) in {:.2} s",
                    p.vlen(len),
                    p.layout.as_ref().map_or(0, |l| l.pages.len()),
                    started.elapsed().as_secs_f64()
                );
            }
        }
        if t > GRAPH_MAX_TOKENS {
            self.query_stale = true;
        }
        runtime::make_current(device)?;
        self.sync_vpast();
        Ok(())
    }

    /// Reads back every paged slot's rows the host does not have yet.
    fn flush_pages(&mut self, device: &runtime::Device<'d>) -> anyhow::Result<()> {
        let len = self.state.len;
        let Some(span) = self.pager.as_ref().and_then(|p| p.flush_range(len)) else {
            return Ok(());
        };
        let rw = self.pager.as_ref().expect("paged").row_words();
        for (i, &slot) in self.paged_slots.clone().iter().enumerate() {
            runtime::make_current(self.slot_device(device, slot))?;
            let at = span.hot_row * rw;
            // Safety: the span lies inside the hot buffer (`Pager::flush_range`).
            let k = runtime::read_words(unsafe { dptr(&self.resident.k[slot]).add(at) }, span.rows * rw)?;
            let v = runtime::read_words(unsafe { dptr(&self.resident.v[slot]).add(at) }, span.rows * rw)?;
            self.pager.as_mut().expect("paged").store(i, &k, &v);
        }
        self.pager.as_mut().expect("paged").stored(len);
        Ok(())
    }

    /// Chooses the pages for a sequence of `len` tokens, all in host memory, and
    /// writes the hot buffers to match; with `whole`, every row, whatever is there.
    fn lay_out(&mut self, device: &runtime::Device<'d>, len: usize, whole: bool) -> anyhow::Result<()> {
        let (nh, hd) = (self.cfg.num_attention_heads, self.cfg.head_dim);
        let mut qs = Vec::with_capacity(self.paged_slots.len());
        for &slot in &self.paged_slots {
            runtime::make_current(self.slot_device(device, slot))?;
            let stash = self.qstash[slot].as_ref().expect("a paged slot's queries");
            qs.push(runtime::read_words(dptr(stash), nh * hd)?);
        }
        let p = self.pager.as_ref().expect("paged");
        let next = p.choose(len, &qs, nh, hd);
        let whole_rows = Span { hot_row: 0, token: 0, rows: len };
        let spans: Vec<Span> = match (&next, &p.layout) {
            (None, None) if !whole => Vec::new(),
            // Back to the sequence as it is: every row in place.
            (None, _) => vec![whole_rows],
            (Some(l), _) if whole => fill_all(l, len),
            (Some(l), _) => p.fill(l, len),
        };
        let rw = p.row_words();
        for (i, &slot) in self.paged_slots.iter().enumerate() {
            runtime::make_current(self.slot_device(device, slot))?;
            for &span in &spans {
                let (k, v) = p.host_rows(i, span);
                let at = span.hot_row * rw;
                // Safety: the layout fits the hot buffer (`Pager::choose`).
                unsafe {
                    runtime::write_words(dptr(&self.resident.k[slot]).add(at), k)?;
                    runtime::write_words(dptr(&self.resident.v[slot]).add(at), v)?;
                }
            }
        }
        // Only a layout that moves rows from where the sequence has them leaves a
        // marked prefix's rows elsewhere; an unpaged one rewrites them in place.
        let pager = self.pager.as_mut().expect("paged");
        if next.is_some() || pager.layout.is_some() {
            self.layouts += 1;
        }
        pager.layout = next;
        self.sync_vpast();
        Ok(())
    }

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
        if let Some(p) = &mut self.pager {
            p.reset();
        }
        self.query_stale = false;
        self.relayout_due = false;
        self.sync_vpast();
        self.tokens.clear();
        self.undo = None;
        self.resident.mark_tokens = None;
        self.host_stale = false;
        let _ = self.push();
    }

    /// Remembers the sequence as it is now, so [`Self::rewind_to_mark`] can come back to
    /// it after later steps: a copy of each convolution window, a few rows each. The
    /// key and value caches need none, since a shorter sequence reads only its rows.
    pub fn mark(&mut self) -> anyhow::Result<()> {
        // Paged slots keep no copy. Until the next layout their rows stay where they
        // are; a layout first reads every row back to host memory, from which a rewind
        // past it lays the buffers out again.
        self.mark_layouts = self.layouts;
        let r = &mut self.resident;
        for slot in 0..r.conv.len() {
            for which in 0..4 {
                copy(
                    dptr(&r.mark[slot][which]),
                    r.window_ptr(slot, which),
                    r.keep[which],
                )?;
            }
        }
        for slot in 0..r.k.len() {
            if let Some([mk, mv]) = &r.mark_kv[slot] {
                let words = self.state.k[slot].len();
                copy(dptr(mk), dptr(&r.k[slot]), words)?;
                copy(dptr(mv), dptr(&r.v[slot]), words)?;
            }
        }
        r.mark_tokens = Some(self.tokens.clone());
        Ok(())
    }

    /// The tokens at the mark, if one was set.
    pub fn marked(&self) -> Option<&[u32]> {
        self.resident.mark_tokens.as_deref()
    }

    /// Takes the sequence back to the mark: its tokens, caches and windows as they were
    /// when [`Self::mark`] was called.
    pub fn rewind_to_mark(&mut self) -> anyhow::Result<()> {
        let r = &mut self.resident;
        let tokens = r
            .mark_tokens
            .clone()
            .ok_or_else(|| anyhow::anyhow!("no mark set"))?;
        for slot in 0..r.conv.len() {
            for which in 0..4 {
                r.pos[slot][which] = 0;
                copy(
                    dptr(&r.conv[slot][which]),
                    dptr(&r.mark[slot][which]),
                    r.keep[which],
                )?;
            }
        }
        for slot in 0..r.k.len() {
            if let Some([mk, mv]) = &r.mark_kv[slot] {
                let words = self.state.k[slot].len();
                copy(dptr(&r.k[slot]), dptr(mk), words)?;
                copy(dptr(&r.v[slot]), dptr(mv), words)?;
            }
        }
        r.undo_start = None;
        self.undo = None;
        let n = tokens.len();
        self.state.len = n;
        self.past.set(n);
        self.tokens = tokens;
        self.host_stale = true;
        if let Some(p) = &mut self.pager
            && self.layouts != self.mark_layouts
        {
            p.truncate_host(n);
            self.relayout_due = true;
        }
        self.sync_vpast();
        Ok(())
    }

    /// Writes the marked sequence's state (see [`Self::mark`]) to `w`, so a later run
    /// can take it up with [`Self::load_mark`] instead of reading its tokens again:
    /// each convolution window at the mark, each ring slot's copy, and the other slots'
    /// first rows. The tokens themselves are the caller's to keep. Fails without a mark.
    ///
    /// A paged slot ([`paged_hot`]) writes its first rows from host memory, read back
    /// from `device` (the caller's) and the second device first.
    pub fn save_mark(
        &mut self,
        device: &runtime::Device<'d>,
        capacity: usize,
        w: &mut impl std::io::Write,
    ) -> anyhow::Result<()> {
        let n = self
            .resident
            .mark_tokens
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no mark set"))?
            .len();
        if self.pager.is_some() {
            anyhow::ensure!(n <= self.state.len, "the mark is past the sequence");
            self.flush_pages(device)?;
            runtime::make_current(device)?;
        }
        let r = &self.resident;
        for slot in 0..r.conv.len() {
            for which in 0..4 {
                write_words(
                    w,
                    &runtime::read_words(dptr(&r.mark[slot][which]), r.keep[which])?,
                )?;
            }
        }
        for slot in 0..r.k.len() {
            if let (Some(p), Some(i)) = (&self.pager, self.paged_index(slot)) {
                let (k, v) = p.host_rows(i, Span { hot_row: 0, token: 0, rows: n });
                write_words(w, k)?;
                write_words(w, v)?;
                continue;
            }
            let all = self.state.k[slot].len();
            let (k, v, words) = match &r.mark_kv[slot] {
                Some([mk, mv]) => (mk, mv, all),
                None => (&r.k[slot], &r.v[slot], (n * (all / capacity)).min(all)),
            };
            write_words(w, &runtime::read_words(dptr(k), words)?)?;
            write_words(w, &runtime::read_words(dptr(v), words)?)?;
        }
        Ok(())
    }

    /// Takes up a sequence [`Self::save_mark`] wrote, for `tokens`, by an engine of the
    /// same model and `capacity`: it becomes the mark, and the sequence is put there.
    pub fn load_mark(
        &mut self,
        capacity: usize,
        tokens: Vec<u32>,
        rd: &mut impl std::io::Read,
    ) -> anyhow::Result<()> {
        use teeny_core::device::buffer::Buffer as _;
        anyhow::ensure!(
            tokens.len() < capacity,
            "{} tokens do not fit",
            tokens.len()
        );
        let n = tokens.len();
        if let Some(p) = &mut self.pager {
            p.reset();
        }
        let paged: Vec<Option<usize>> = (0..self.resident.k.len()).map(|s| self.paged_index(s)).collect();
        let r = &mut self.resident;
        for slot in 0..r.conv.len() {
            for which in 0..4 {
                let keep = r.keep[which];
                r.mark[slot][which].to_device(&read_words(rd, keep)?)?;
            }
        }
        for slot in 0..r.k.len() {
            if let (Some(p), Some(i)) = (&mut self.pager, paged[slot]) {
                let words = n * p.row_words();
                let (k, v) = (read_words(rd, words)?, read_words(rd, words)?);
                p.store(i, &k, &v);
                continue;
            }
            let all = self.state.k[slot].len();
            let ring = r.mark_kv[slot].is_some();
            let words = if ring {
                all
            } else {
                (n * (all / capacity)).min(all)
            };
            let (k, v) = (read_words(rd, words)?, read_words(rd, words)?);
            match &mut r.mark_kv[slot] {
                Some([mk, mv]) => {
                    mk.to_device(&k)?;
                    mv.to_device(&v)?;
                }
                None => {
                    r.k[slot].to_device(&k)?;
                    r.v[slot].to_device(&v)?;
                }
            }
        }
        r.mark_tokens = Some(tokens);
        if let Some(p) = &mut self.pager {
            // The rows are in host memory only: the next step lays them out.
            p.stored(n);
            self.mark_layouts = self.layouts;
            self.relayout_due = true;
        }
        self.rewind_to_mark()
    }

    /// Takes the sequence back to `len` tokens, within the latest step: as if that
    /// step had been given only its first `len - start` tokens.
    ///
    /// This is how rejected draft tokens are discarded. Fails if undo is not kept or
    /// `len` lies outside the latest step.
    pub fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
        if let Some(start) = self.resident.undo_start {
            anyhow::ensure!(
                (start..=self.state.len).contains(&len),
                "can only truncate to {start}..={}, not {len}",
                self.state.len
            );
            let kept = len - start;
            let r = &mut self.resident;
            for (pos, before) in r.pos.iter_mut().zip(&r.undo_pos) {
                for which in 0..4 {
                    pos[which] = before[which] + kept * r.width[which];
                }
            }
            self.state.len = len;
            self.past.set(len);
            self.sync_vpast();
            self.tokens.truncate(len);
            self.host_stale = true;
            return Ok(());
        }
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
        self.push()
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
        let hid = cfg.hidden_size;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let kw = cfg.sconv_kernel_size - 1;
        let blocks = block_counts(&cfg)?;
        // A layer reads its block states plus the one a boundary adds; the head reads
        // one per boundary.
        let most = blocks.iter().max().copied().unwrap_or(0) + 1;
        let boundaries = (0..cfg.num_hidden_layers)
            .filter(|l| l % cfg.n_layers_per_attn_res_block == 0)
            .count();
        anyhow::ensure!(
            most.max(boundaries) < MAX_BLOCKS,
            "{} block states exceed the {MAX_BLOCKS} the engine keeps room for",
            most.max(boundaries)
        );
        let past = PastLen::default();
        let vpast = PastLen::default();
        let paged = paged_hot(capacity).is_some();
        let core = cfg.loop_config.core_start..cfg.loop_config.core_end;

        // A second device, when the backend lists one and INKLING2_SPLIT does not say
        // otherwise: the model's weights are split over the two.
        let listed = runtime::device_count()?;
        let place = Placement::new(&cfg, listed)?;
        let second = if place.devices() > 1 {
            Some(runtime::open_nth(1)?)
        } else {
            None
        };
        runtime::make_current(device)?;
        let devices: Vec<&runtime::Device<'d>> =
            std::iter::once(device).chain(second.as_ref()).collect();
        if second.is_some() {
            let on: Vec<usize> = (0..cfg.num_hidden_layers)
                .filter(|&l| place.layer[l] == 1)
                .collect();
            eprintln!("inkling2: split over two devices, layers {on:?} and the head on the second");
        }

        // Every graph that runs per token leaves the token count unknown (`None`) and
        // is compiled for MAX_TOKENS, so one step can take a whole chunk of a prompt.
        // Every shard mapped up front, so loader threads can lend tensors out of a
        // shared checkpoint while this thread compiles the next graph.
        ck.map_all()?;
        let ck: &Checkpoint = ck;
        let embed_table = if host_embed() {
            let name = checkpoint_name("embed.weight", 0);
            let table = ck
                .f32_slice(&name)
                .ok_or_else(|| anyhow::anyhow!("{name} is not an f32 tensor of the checkpoint"))?;
            anyhow::ensure!(
                table.len() == cfg.vocab_size * hid,
                "{name}: {} values, not {} x {hid}",
                table.len(),
                cfg.vocab_size
            );
            Some(table.to_vec())
        } else {
            None
        };
        let timing = std::env::var_os("INKLING2_LOAD_TIMING").is_some();
        let t_load = std::time::Instant::now();
        let (job_tx, job_rx) = std::sync::mpsc::channel::<ReadJob>();
        let job_rx = std::sync::Mutex::new(job_rx);
        // The head split by vocabulary across the two GPUs, rows `0 .. split` on the
        // first: for greedy decode steps, where both halves then run at once.
        let split = split_head_rows(&cfg, &place);
        let (embed, layers, messages, head, split_graphs) = std::thread::scope(|scope| -> anyhow::Result<_> {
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

            let mut pending: Vec<Option<Pending<'d>>> = Vec::new();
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
                // Copied with the graph's own device current: with the other one
                // current, the driver stages the copies in the wrong device's memory
                // and keeps hundreds of megabytes of it there.
                runtime::make_current(devices[p.on])?;
                let before = runtime::memory();
                p.fill(done)?;
                if timing && let (Some((b, _)), Some((a, _))) = (before, runtime::memory()) {
                    eprintln!(
                        "load: filled layer {} on device {}: {:.0} MiB",
                        p.layer,
                        p.on,
                        (b as f64 - a as f64) / (1u64 << 20) as f64
                    );
                }
                t_fill.set(t_fill.get() + t.elapsed().as_secs_f64());
                Ok(())
            };
            // The first graph compiled on each device, whose pool the rest share.
            let mut first_on: HashMap<usize, usize> = HashMap::new();
            let mut stage = |g: &Graph,
                             outs: &[&SymTensor],
                             layer: usize,
                             on: usize|
             -> anyhow::Result<usize> {
                let index = pending.len();
                let t = std::time::Instant::now();
                // Compiled, its buffers allocated and its programs loaded, on `on`.
                runtime::make_current(devices[on])?;
                let (mut p, job) =
                    Pending::compile(devices[on], g, outs, MAX_TOKENS, ck, layer, index)?;
                p.on = on;
                // One pool of activation buffers a device: the graphs run one at a
                // time, and a pool each held every layer's activations at once.
                match first_on.get(&on) {
                    Some(&first) => {
                        let owner = pending[first]
                            .as_ref()
                            .expect("the first graph is still pending");
                        p.model.share_pool(&owner.model);
                    }
                    None => {
                        first_on.insert(on, index);
                    }
                }
                if timing && let Some((free, _)) = runtime::memory() {
                    eprintln!(
                        "load: graph {index} (layer {layer}) on device {on}: {:.2} GiB free",
                        free as f64 / (1u64 << 30) as f64
                    );
                }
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
            let t = None;
            let embed = if embed_table.is_some() {
                let b = Builder::new_dyn(&[t, Some(hid)]);
                let out = build_norm::<f32>("embed_norm", &b.first, hid);
                let g: &Graph = &b.graph.borrow();
                stage(g, &[&out], 0, place.layer[0])?
            } else {
                let b = Builder::new_dyn(&[t]);
                let out = build_embed::<f32>(&cfg, &b.first);
                let g: &Graph = &b.graph.borrow();
                stage(g, &[&out], 0, place.layer[0])?
            };

            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for layer in 0..cfg.num_hidden_layers {
                let n_states = blocks[layer];
                let b = Builder::new_dyn(&[t, Some(hid)]);
                let boundary = layer % cfg.n_layers_per_attn_res_block == 0;
                let mlp_states = n_states + usize::from(boundary);
                // [T, n, hidden]: the same bytes as the [T * n, hidden] the block
                // attention reads, with the token count leading so it follows the rows.
                let block_states = b.input_dyn(&[t, Some(n_states), Some(hid)]);
                let mlp_block_states = b.input_dyn(&[t, Some(mlp_states), Some(hid)]);
                let k_hist = b.input(&[kw, kv]);
                let v_hist = b.input(&[kw, kv]);
                let attn_hist = b.input(&[kw, hid]);
                let mlp_hist = b.input(&[kw, hid]);
                let rows = cache_rows(&cfg, layer, capacity);
                let row_words = cache_row_words(&cfg, layer, capacity);
                let k_cache = b.input(&[rows, row_words]);
                let v_cache = b.input(&[rows, row_words]);
                let msgs: Option<Vec<SymTensor>> = core
                    .contains(&layer)
                    .then(|| (0..4).map(|_| b.input_dyn(&[t, Some(hid)])).collect());
                let scale = msgs.as_ref().map(|_| b.input_dyn(&[t, Some(hid)]));
                let msg_refs: Option<[&SymTensor; 4]> =
                    msgs.as_ref().map(|m| [&m[0], &m[1], &m[2], &m[3]]);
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
                    // One graph serves the whole sequence, so the bias has a fixed width:
                    // the keys within the relative extent of a step's queries.
                    bias_width: Some(cfg.rel_extent - 1 + MAX_TOKENS),
                };
                let paged_layer = paged && !cfg.is_sliding(layer);
                let lp = if paged_layer { vpast.clone() } else { past.clone() };
                let out = build_layer::<f32>(&cfg, layer, &inputs, lp);
                // What the cache keeps of this step's keys and values: int8 rows or
                // bf16 pairs for a long full-attention cache.
                let (kvh, hd) = (cfg.num_key_value_heads, cfg.head_dim);
                let (k_keep, v_keep) = if row_words == kv_pack16_words(kvh, hd) {
                    let q = || CustomData::new(KvPack16Op::<f32>::new(kvh, hd));
                    (
                        out.k.record_named(q(), &[], None),
                        out.v.record_named(q(), &[], None),
                    )
                } else if row_words != kv {
                    let q = || CustomData::new(KvQuantOp::<f32>::new(kvh, hd));
                    (
                        out.k.record_named(q(), &[], None),
                        out.v.record_named(q(), &[], None),
                    )
                } else {
                    (out.k.clone(), out.v.clone())
                };
                let g: &Graph = &b.graph.borrow();
                let mut outs = vec![
                    &out.out,
                    &k_keep,
                    &v_keep,
                    &out.conv_in[0],
                    &out.conv_in[1],
                    &out.conv_in[2],
                    &out.conv_in[3],
                ];
                // A paged layer's queries too, which the next choice of pages reads.
                if paged_layer {
                    outs.push(&out.q);
                }
                layers.push(stage(g, &outs, layer, place.layer[layer])?);
            }

            let messages = {
                let n = message_states(&cfg).max(1);
                let b = Builder::new_dyn(&[t, Some(n), Some(hid)]);
                let partial = b.input_dyn(&[t, Some(hid)]);
                let built = build_message_block::<f32>(&cfg, &b.first, &partial, n);
                let flat: Vec<&SymTensor> = built.iter().flatten().collect();
                let g: &Graph = &b.graph.borrow();
                stage(g, &flat, 0, place.core)?
            };

            // The head sees the block states the last layer left behind: every boundary
            // the token crossed, which is one per `n_layers_per_attn_res_block` over the
            // whole stack plus the first.
            // Every boundary the token crossed is one block state. The core's later
            // passes restart from its entry state, so each boundary contributes once
            // however many times its layer runs.
            let per = cfg.n_layers_per_attn_res_block;
            let head_states = (0..cfg.num_hidden_layers).filter(|l| l % per == 0).count();
            // Per token like the layers, so a verify step can have every row's logits.
            // A split head ([`SplitHead`]) serves every step, so the whole one is not
            // kept: its 460 MB went to the vision tower.
            let head = if split.is_some() {
                None
            } else {
                Some({
                let b = Builder::new_dyn(&[t, Some(head_states.max(1)), Some(hid)]);
                let partial = b.input_dyn(&[t, Some(hid)]);
                let (normed, out) = build_head_parts::<f32>(
                    &cfg,
                    &partial,
                    &b.first,
                    head_states,
                    mup_width_multiplier,
                );
                let g: &Graph = &b.graph.borrow();
                // INKLING2_DUMP_TAPS keeps the normed hidden state as a second output.
                if dump_taps().is_some() || mtp_enabled() {
                    stage(g, &[&out, &normed], 0, place.head)?
                } else {
                    stage(g, &[&out], 0, place.head)?
                }
                })
            };

            let split_graphs = match split {
                Some(start) => {
                    let norm = {
                        let b = Builder::new_dyn(&[t, Some(head_states.max(1)), Some(hid)]);
                        let partial = b.input_dyn(&[t, Some(hid)]);
                        let normed = build_head_norm::<f32>(&cfg, &partial, &b.first, head_states);
                        let g: &Graph = &b.graph.borrow();
                        stage(g, &[&normed], 0, place.head)?
                    };
                    let rows = |stage: &mut dyn FnMut(&Graph, &[&SymTensor], usize, usize) -> anyhow::Result<usize>,
                                from: usize,
                                to: usize,
                                on: usize|
                     -> anyhow::Result<usize> {
                        let b = Builder::new_dyn(&[t, Some(hid)]);
                        let out = build_head_rows::<f32>(&cfg, &b.first, from, to, mup_width_multiplier);
                        let g: &Graph = &b.graph.borrow();
                        stage(g, &[&out], 0, on)
                    };
                    let hi = rows(&mut stage, start, cfg.vocab_size, place.head)?;
                    let lo = rows(&mut stage, 0, start, SPLIT_HEAD_LO_DEVICE)?;
                    Some((norm, hi, lo))
                }
                None => None,
            };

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
            let split_graphs = split_graphs.map(|(n, h, l)| (take(n), take(h), take(l)));
            Ok((take(embed), layers, take(messages), head.map(&mut take), split_graphs))
        })?;
        if timing {
            eprintln!(
                "load: {:.1} s with {LOAD_WORKERS} loader threads",
                t_load.elapsed().as_secs_f64()
            );
        }

        // INKLING2_DUMP_DAG names a file for every layer graph's op nodes, one per
        // line: layer, node, name, A100 (1) or not, parents. For simulating schedules.
        if let Ok(path) = std::env::var("INKLING2_DUMP_DAG") {
            let mut text = String::new();
            for (i, graph) in layers.iter().enumerate() {
                for (node, name, parents, lib) in graph.model.dag() {
                    let a100 = lib.is_some_and(|l| l.contains("linear_ime"));
                    let parents: Vec<String> = parents.iter().map(usize::to_string).collect();
                    text += &format!(
                        "{i}\t{node}\t{name}\t{}\t{}\n",
                        u8::from(a100),
                        parents.join(",")
                    );
                }
            }
            std::fs::write(path, text)?;
        }
        if let Ok(path) = std::env::var("INKLING2_DUMP_SHAPES") {
            let mut text = String::new();
            let named = [("embed", Some(&embed)), ("messages", Some(&messages)), ("head", head.as_ref())];
            for (name, graph) in named.into_iter().filter_map(|(n, g)| g.map(|g| (n, g))) {
                for (node, shape) in graph.model.node_shapes() {
                    text += &format!("{name}\t{node}\t{shape:?}\n");
                }
            }
            for (i, graph) in layers.iter().enumerate() {
                for (node, shape) in graph.model.node_shapes() {
                    text += &format!("layer{i}\t{node}\t{shape:?}\n");
                }
            }
            std::fs::write(path, text)?;
        }
        let state = State::with_words(&cfg, &cache_words(&cfg, capacity));
        let resident = Resident::new(&devices, &place, &cfg, capacity)?;
        if timing {
            for (d, dev) in devices.iter().enumerate() {
                runtime::make_current(dev)?;
                if let Some((free, _)) = runtime::memory() {
                    eprintln!(
                        "load: device {d} after the caches: {:.2} GiB free",
                        free as f64 / (1u64 << 30) as f64
                    );
                }
            }
        }
        let n_devices = devices.len();
        let split_head = match split_graphs {
            Some((norm, hi, lo)) => {
                use teeny_core::device::Device as _;
                runtime::make_current(devices[SPLIT_HEAD_LO_DEVICE])?;
                let lo_in = devices[SPLIT_HEAD_LO_DEVICE].buffer::<f32>(MAX_TOKENS * cfg.hidden_size)?;
                Some(SplitHead {
                    norm,
                    hi,
                    lo,
                    lo_in,
                    start: split.expect("split graphs come from a split"),
                })
            }
            None => None,
        };
        let paged_slots: Vec<usize> = if paged {
            (0..state.k.len())
                .filter(|&slot| !cfg.is_sliding(slot_layer(&cfg, slot)))
                .collect()
        } else {
            Vec::new()
        };
        let q_words = cfg.num_attention_heads * cfg.head_dim;
        let mut qstash: Vec<Option<runtime::Buffer<'d, f32>>> = (0..state.k.len()).map(|_| None).collect();
        for &slot in &paged_slots {
            use teeny_core::device::Device as _;
            let d = devices[place.layer[slot_layer(&cfg, slot)]];
            runtime::make_current(d)?;
            let mut b = d.buffer::<f32>(q_words)?;
            runtime::zero_fill(&mut b, &vec![0.0; q_words])?;
            qstash[slot] = Some(b);
        }
        let pager = paged_hot(capacity).map(|hot| {
            let (kvh, hd) = (cfg.num_key_value_heads, cfg.head_dim);
            eprintln!(
                "inkling2: paging {} full-attention slots to host memory, {hot} tokens on the device",
                paged_slots.len()
            );
            Pager::new(paged_slots.len(), hot, kvh * hd, kv_pack16_words(kvh, hd))
        });
        drop(devices);
        runtime::make_current(device)?;
        Ok(Self {
            cfg,
            layers,
            messages,
            embed,
            head,
            past,
            vpast,
            pager,
            paged_slots,
            qstash,
            vstart: 0,
            query_stale: false,
            layouts: 0,
            mark_layouts: 0,
            relayout_due: false,
            state,
            tokens: Vec::new(),
            keep_undo: false,
            undo: None,
            resident,
            host_stale: false,
            last_taps: Vec::new(),
            graphs: (0..place.devices()).map(|_| None).collect(),
            place,
            embed_table,
            image_rows: HashMap::new(),
            decode_steps: 0,
            graphs_failed: false,
            copiers: (0..n_devices).map(|_| None).collect(),
            greedy: false,
            pickers: (0..n_devices).map(|_| None).collect(),
            split_head,
            device_pick: None,
            second,
        })
    }

    /// What the embedding graph is fed for `tokens`: their rows of the table when it
    /// is on the host, else the ids themselves.
    fn embed_feed(&self, tokens: &[u32]) -> Vec<f32> {
        // An image's key tokens embed as the placeholder, whose row its image replaces.
        let tokens: Vec<u32> = tokens
            .iter()
            .map(|&id| if is_image_key(id) { IMAGE_TOKEN } else { id })
            .collect();
        let tokens = &tokens[..];
        match &self.embed_table {
            Some(table) => {
                let hid = self.cfg.hidden_size;
                tokens
                    .iter()
                    .flat_map(|&id| &table[id as usize * hid..(id as usize + 1) * hid])
                    .copied()
                    .collect()
            }
            None => tokens.iter().map(|&id| id as f32).collect(),
        }
    }

    /// Gives each of `keys` ([`IMAGE_KEY`] tokens) its row of `rows`, `[keys, hidden]`:
    /// the image embedding a step uses in place of that token's.
    pub fn add_image_rows(&mut self, keys: &[u32], rows: &[f32]) -> anyhow::Result<()> {
        let hid = self.cfg.hidden_size;
        anyhow::ensure!(
            rows.len() == keys.len() * hid,
            "{} image rows for {} keys",
            rows.len() / hid,
            keys.len()
        );
        for (key, row) in keys.iter().zip(rows.chunks(hid)) {
            anyhow::ensure!(is_image_key(*key), "{key} is not an image key");
            self.image_rows.insert(*key, row.to_vec());
        }
        Ok(())
    }

    /// Whether every one of `keys` has its image row.
    pub fn has_image_rows(&self, keys: &[u32]) -> bool {
        keys.iter().all(|k| self.image_rows.contains_key(k))
    }

    /// Drops the image rows `keep` says no prompt still needs.
    pub fn retain_image_rows(&mut self, keep: impl Fn(u32) -> bool) {
        self.image_rows.retain(|k, _| keep(*k));
    }

    /// The image rows of the key tokens among `tokens`, in step order: `(row, values)`.
    fn image_overrides(&self, tokens: &[u32]) -> anyhow::Result<Vec<(usize, &[f32])>> {
        tokens
            .iter()
            .enumerate()
            .filter(|(_, id)| is_image_key(**id))
            .map(|(r, id)| {
                let row = self
                    .image_rows
                    .get(id)
                    .ok_or_else(|| anyhow::anyhow!("no image row for key {id:#x}"))?;
                Ok((r, row.as_slice()))
            })
            .collect()
    }

    /// The second device, when the model is split over two: where the vision tower
    /// goes, beside the layers that leave it the most memory.
    pub fn second_device(&self) -> Option<&runtime::Device<'d>> {
        self.second.as_ref()
    }

    /// Runs one token through all 48 layer executions and returns its logits.
    pub fn step(&mut self, device: &runtime::Device<'d>, token: u32) -> anyhow::Result<Vec<f32>> {
        self.step_many(device, &[token])
    }

    /// Runs `tokens`, up to [`MAX_TOKENS`] of them, through all 48 layer executions
    /// at once, and returns the last one's logits.
    ///
    /// The same computation as [`Self::step`] on each token in turn: attention is
    /// causal within the step, and every per-token state (block states, messages) is
    /// kept per token. What changes is that each weight is read once for all of them,
    /// which is what makes a prompt fast.
    pub fn step_many(
        &mut self,
        device: &runtime::Device<'d>,
        tokens: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        let mut rows = self.step_rows(device, tokens, false)?;
        Ok(rows.pop().expect("a step has at least one token"))
    }

    /// [`Self::step_many`], returning every token's logits rather than the last's:
    /// what checking a run of drafted tokens needs.
    pub fn step_many_logits(
        &mut self,
        device: &runtime::Device<'d>,
        tokens: &[u32],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        self.step_rows(device, tokens, true)
    }

    fn step_rows(
        &mut self,
        device: &runtime::Device<'d>,
        tokens: &[u32],
        all_rows: bool,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        anyhow::ensure!(
            (1..=MAX_TOKENS).contains(&t),
            "a step takes 1 to {MAX_TOKENS} tokens, not {t}"
        );
        // The host path is kept for what needs the values themselves: tracing them
        // and undoing a step. INKLING2_HOST_STATE=1 forces it, for comparison.
        let host = std::env::var_os("INKLING2_TRACE").is_some()
            || std::env::var_os("INKLING2_HOST_STATE").is_some_and(|v| v == "1");
        if !host {
            for graph in self
                .layers
                .iter_mut()
                .chain([&mut self.embed, &mut self.messages])
            {
                graph.set_rows(t)?;
            }
            self.undo = None;
            self.resident.undo_start = self.keep_undo.then_some(self.state.len);
            self.page_before(device, t)?;
            return self.step_rows_resident(device, tokens, all_rows);
        }
        anyhow::ensure!(
            self.second.is_none(),
            "INKLING2_TRACE and INKLING2_HOST_STATE run on one device; set INKLING2_SPLIT=0"
        );
        self.pull()?;
        self.resident.undo_start = None;
        let rows = self.step_rows_host(device, tokens, all_rows)?;
        self.push()?;
        Ok(rows)
    }

    /// Copies the device state into [`State`], if a resident step changed it since.
    fn pull(&mut self) -> anyhow::Result<()> {
        if !self.host_stale {
            return Ok(());
        }
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let dev = &self.resident;
        for slot in 0..self.state.k.len() {
            let rows = (self.state.len * kv).min(self.state.k[slot].len());
            self.state.k[slot][..rows]
                .copy_from_slice(&runtime::read_words(dptr(&dev.k[slot]), rows)?);
            self.state.v[slot][..rows]
                .copy_from_slice(&runtime::read_words(dptr(&dev.v[slot]), rows)?);
            for which in 0..4 {
                let w = &mut self.state.conv[slot][which];
                let len = w.len();
                w.copy_from_slice(&runtime::read_words(dev.window_ptr(slot, which), len)?);
            }
        }
        self.host_stale = false;
        Ok(())
    }

    /// Copies [`State`] into the device state, after the host changed it.
    fn push(&mut self) -> anyhow::Result<()> {
        use teeny_core::device::buffer::Buffer as _;
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;
        for slot in 0..self.state.k.len() {
            let rows = (self.state.len * kv).min(self.state.k[slot].len());
            self.resident.k[slot].to_device(&self.state.k[slot][..rows])?;
            self.resident.v[slot].to_device(&self.state.v[slot][..rows])?;
            for which in 0..4 {
                self.resident.pos[slot][which] = 0;
                self.resident.conv[slot][which].to_device(&self.state.conv[slot][which])?;
            }
        }
        self.host_stale = false;
        Ok(())
    }

    /// [`Self::step_rows`] with the state in device memory: the same actions, every
    /// tensor between them left where the kernels wrote it.
    fn step_rows_resident(
        &mut self,
        device: &runtime::Device<'d>,
        tokens: &[u32],
        all_rows: bool,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        // A decoded token, or a speculative step's few, taps and all: each is
        // captured as a graph once the first decoded token has run plainly.
        let graphable = t <= GRAPH_MAX_TOKENS && dump_taps().is_none();
        if graphable && step_graphs() && !self.graphs_failed && self.decode_steps > 0 {
            // What a failed capture must put back: the windows' positions and the
            // sequence, which a step moves on as it queues its work.
            let r = &self.resident;
            let saved = (
                r.pos.clone(),
                r.undo_pos.clone(),
                r.undo_start,
                self.state.len,
                self.tokens.len(),
            );
            match self.step_rows_resident_queued(device, tokens, all_rows, true) {
                Ok(rows) => return Ok(rows),
                Err(e) => {
                    for g in self.graphs.iter_mut().flatten() {
                        g.abort();
                    }
                    runtime::make_current(device)?;
                    let (pos, undo_pos, undo_start, len, n) = saved;
                    self.resident.pos = pos;
                    self.resident.undo_pos = undo_pos;
                    self.resident.undo_start = undo_start;
                    self.state.len = len;
                    self.past.set(len);
                    self.tokens.truncate(n);
                    self.graphs_failed = true;
                    eprintln!("inkling2: CUDA graphs off, a captured step failed: {e:#}");
                }
            }
        }
        let rows = self.step_rows_resident_queued(device, tokens, all_rows, false)?;
        if graphable {
            self.decode_steps += 1;
        }
        Ok(rows)
    }

    /// Every row's logits from a split head ([`SplitHead`]), and where its normed
    /// hidden state is on the head's device: the state and the last rows there, the
    /// first rows on `lo_dev` from a copy, each row's two parts joined. `feeds` are the
    /// head's (block states, hidden). A capture under way on the head's device ends
    /// with the state and the copy.
    #[allow(clippy::too_many_arguments)]
    fn split_logits(
        split: &mut SplitHead<'d>,
        graphs: &mut [Option<runtime::StepGraph>],
        capturing: Option<usize>,
        head_dev: &runtime::Device<'d>,
        lo_dev: &runtime::Device<'d>,
        feeds: &[Feed<'_>],
        rows: usize,
        hid: usize,
    ) -> anyhow::Result<(Vec<f32>, *const f32)> {
        for c in [&mut split.norm, &mut split.hi, &mut split.lo] {
            c.set_rows(rows)?;
        }
        let (normed, _) = split.norm.model.run_feeds_device(head_dev, feeds, &split.norm.outs)?.remove(0);
        let lo_in = dptr(&split.lo_in);
        copy(lo_in, normed, rows * hid)?;
        let (hi, n_hi) = split
            .hi
            .model
            .run_feeds_device(head_dev, &[Feed::Device(normed, rows * hid)], &split.hi.outs)?
            .remove(0);
        if let Some(d) = capturing {
            Self::launch_graph(graphs, d)?;
        }
        let hi = runtime::read_words(hi, n_hi)?;
        runtime::make_current(lo_dev)?;
        let (lo, n_lo) = split
            .lo
            .model
            .run_feeds_device(lo_dev, &[Feed::Device(lo_in, rows * hid)], &split.lo.outs)?
            .remove(0);
        let lo = runtime::read_words(lo, n_lo)?;
        let (w_lo, w_hi) = (n_lo / rows, n_hi / rows);
        let mut out = Vec::with_capacity(n_lo + n_hi);
        for row in 0..rows {
            out.extend_from_slice(&lo[row * w_lo..(row + 1) * w_lo]);
            out.extend_from_slice(&hi[row * w_hi..(row + 1) * w_hi]);
        }
        Ok((out, normed))
    }

    /// Has every later step whose logits stay on the device (a graphed decode step)
    /// return no logits, its greedy pick made by the device: for a caller that only
    /// ever takes [`Self::pick`] of a step's logits. Off without CUDA.
    pub fn set_greedy(&mut self, greedy: bool) {
        self.greedy = greedy && cfg!(feature = "cuda");
    }

    /// Queues `copies` (`(dst, src, words)`, none overlapping another) on `device` as
    /// one launch of teeny-cuda's `copy_many` kernel, up to eight at a time: as copy
    /// nodes of a step graph they cost about a microsecond each, 300 a token. Without
    /// CUDA, or the kernel, they are copied one by one.
    fn copy_many(
        program: &mut Option<runtime::Program<'static, teeny_test::model::PackedKernel>>,
        device: &runtime::Device<'d>,
        copies: &[(*mut f32, *const f32, usize)],
    ) -> anyhow::Result<()> {
        use teeny_core::device::Device as _;
        use teeny_core::device::program::ArgVisitor as _;
        const MAX: usize = 8;
        #[cfg(feature = "cuda")]
        if program.is_none() {
            if let Ok(path) = teeny_cuda::native::kernel("copy_many") {
                *program = Some(runtime::load_program::<teeny_test::model::PackedKernel>(
                    &path.to_string_lossy(),
                )?);
            }
        }
        let Some(program) = program.as_ref() else {
            for &(dst, src, words) in copies {
                copy(dst, src, words)?;
            }
            return Ok(());
        };
        for group in copies.chunks(MAX) {
            if let [(dst, src, words)] = *group {
                copy(dst, src, words)?;
                continue;
            }
            let mut args = teeny_test::model::PackedArgs::default();
            let slot = |i: usize| group.get(i).copied();
            for i in 0..MAX {
                args.visit_ptr(slot(i).map_or(std::ptr::null_mut(), |c| c.0.cast()));
            }
            for i in 0..MAX {
                args.visit_ptr(slot(i).map_or(std::ptr::null_mut(), |c| c.1.cast_mut().cast()));
            }
            for i in 0..MAX {
                args.visit_i32(i32::try_from(slot(i).map_or(0, |c| c.2))?);
            }
            let most = group.iter().map(|c| c.2).max().unwrap_or(0);
            let blocks = most.div_ceil(128).clamp(1, 16) as u32;
            let cfg = runtime::launch_config_grid([blocks, group.len() as u32, 1], program);
            device.launch(program, &cfg, args)?;
        }
        Ok(())
    }

    /// Queues the argmax of `n` logits at `logits` on `device`, returning where its
    /// one word (an `i32` index) will be.
    fn queue_pick(
        picker: &mut Option<DevicePicker<'d>>,
        device: &runtime::Device<'d>,
        logits: *const f32,
        n: usize,
    ) -> anyhow::Result<*const f32> {
        use teeny_core::device::Device as _;
        use teeny_core::device::program::ArgVisitor as _;
        if picker.is_none() {
            #[cfg(feature = "cuda")]
            let program = {
                let path = teeny_cuda::native::kernel("logits_argmax")?;
                runtime::load_program::<teeny_test::model::PackedKernel>(&path.to_string_lossy())?
            };
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("the device's greedy pick needs CUDA");
            #[cfg(feature = "cuda")]
            {
                // The index and its value.
                *picker = Some(DevicePicker { program, out: device.buffer::<f32>(2)? });
            }
        }
        let picker = picker.as_ref().expect("made above");
        let out = dptr(&picker.out);
        let mut args = teeny_test::model::PackedArgs::default();
        args.visit_ptr(logits.cast_mut().cast());
        args.visit_i32(i32::try_from(n)?);
        args.visit_ptr(out.cast());
        let cfg = runtime::launch_config_grid([PICK_BLOCKS, 1, 1], &picker.program);
        device.launch(&picker.program, &cfg, args)?;
        Ok(out.cast_const())
    }

    /// Starts capturing device `d`'s share of a step: its first segment, or the next
    /// if the step has been on `d` already (`begun`).
    fn begin_graph(
        graphs: &mut [Option<runtime::StepGraph>],
        begun: &mut [bool],
        d: usize,
    ) -> anyhow::Result<()> {
        if graphs[d].is_none() {
            graphs[d] = Some(runtime::StepGraph::new()?);
        }
        let g = graphs[d].as_mut().expect("made above");
        if std::mem::replace(&mut begun[d], true) {
            g.resume()
        } else {
            g.begin()
        }
    }

    /// Ends device `d`'s capture and launches it.
    fn launch_graph(graphs: &mut [Option<runtime::StepGraph>], d: usize) -> anyhow::Result<()> {
        graphs[d]
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("no capture on device {d}"))?
            .end_and_launch()
    }

    /// [`Self::step_rows_resident`] itself: with `graphed`, each device's share of
    /// the step is captured and launched as one graph rather than queued launch by
    /// launch.
    fn step_rows_resident_queued(
        &mut self,
        device: &runtime::Device<'d>,
        tokens: &[u32],
        all_rows: bool,
        graphed: bool,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        let started = std::time::Instant::now();
        let hid = self.cfg.hidden_size;
        let kv = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let keep_kv = (self.cfg.sconv_kernel_size - 1) * kv;
        let keep_hid = (self.cfg.sconv_kernel_size - 1) * hid;
        let th = t * hid;
        self.past.set(self.state.len);
        self.vpast.set(self.vstart);
        self.device_pick = None;
        self.resident.n_blocks = 0;
        self.host_stale = true;
        let devices: Vec<&runtime::Device<'d>> = std::iter::once(device)
            .chain(self.second.as_ref())
            .collect();
        // The embedding runs where layer 0 does.
        let first = self.place.layer[0];
        runtime::make_current(devices[first])?;
        self.resident.cur = first;

        let feed = self.embed_feed(tokens);
        let (x0, n0) = self
            .embed
            .run_device(devices[first], &[Feed::Copy(&feed)])?
            .remove(0);
        anyhow::ensure!(n0 == th, "embed gave {n0} values, not {th}");
        for (r, row) in self.image_overrides(tokens)? {
            // Safety: row `r` of the embedding's `[t, hidden]` output.
            unsafe { runtime::write_words(x0.cast_mut().add(r * hid), row)? };
        }
        // The device being captured, if the step is graphed: from here to the logits.
        let mut capturing: Option<usize> = None;
        // The devices whose graphs this step has begun: a device the step comes back
        // to resumes its step rather than beginning another.
        let mut begun = vec![false; self.graphs.len()];
        if graphed {
            Self::begin_graph(&mut self.graphs, &mut begun, first)?;
            capturing = Some(first);
        }
        // Layers recorded into the current segment since the last cut.
        let mut since_cut = 0usize;
        // Cuts made on the device the step is on now.
        let mut cuts_here = 0usize;
        let cut_every = graph_cut_layers();
        let mut x = x0;
        // Moving the step to device `to`: the capture on the one it leaves ends and
        // runs, the copies across run as they are queued, and a capture starts on `to`.
        macro_rules! move_to {
            ($to:expr) => {{
                let to = $to;
                if let Some(d) = capturing.filter(|&d| d != to) {
                    Self::launch_graph(&mut self.graphs, d)?;
                    capturing = None;
                }
                x = self.resident.cross(&devices, to, x, th, t, hid)?;
                if graphed && capturing.is_none() {
                    Self::begin_graph(&mut self.graphs, &mut begun, to)?;
                    capturing = Some(to);
                }
            }};
        }
        // The input of the layer last run, which a boundary pushes.
        let mut layer_input = x;
        let core_start = self.cfg.loop_config.core_start;
        let core_end = self.cfg.loop_config.core_end;
        let mut messages: Vec<(*const f32, usize)> = Vec::new();
        let mut saved_n: Option<usize> = None;
        let dump = dump_taps();
        let capture = dump.is_some() || mtp_enabled();
        let mut visit = 0usize;
        // Where each tap was copied, read once the step has run.
        let mut taps: Vec<*const f32> = Vec::new();

        for action in actions(&self.cfg) {
            match action {
                Action::SaveCore => {
                    move_to!(self.place.core);
                    copy(dptr(&self.resident.s().saved_x), x, th)?;
                    saved_n = Some(self.resident.n_blocks);
                }
                Action::RestoreCore => {
                    anyhow::ensure!(
                        self.resident.cur == self.place.core,
                        "the core left its device"
                    );
                    x = dptr(&self.resident.s().saved_x);
                    self.resident.n_blocks =
                        saved_n.expect("the core was saved before a later pass");
                }
                Action::Messages(_) => {
                    move_to!(self.place.core);
                    let want = message_states(&self.cfg).max(1);
                    let n = self.resident.n_blocks;
                    let states = if n >= want {
                        self.resident
                            .interleaved(&self.resident.s().stack, n - want, n, t, hid)?
                    } else {
                        Feed::Device(dptr(&self.resident.s().zeros), t * want * hid)
                    };
                    messages = self
                        .messages
                        .run_device(devices[self.place.core], &[states, Feed::Device(x, th)])?;
                }
                Action::PushBlock(_) => {
                    let n = self.resident.n_blocks;
                    anyhow::ensure!(n < MAX_BLOCKS, "more than {MAX_BLOCKS} block states");
                    copy(self.resident.block(n, t, hid), layer_input, th)?;
                    self.resident.n_blocks = n + 1;
                }
                Action::Run(step) => {
                    if capture && TAP_VISITS.contains(&visit) {
                        // Safety: tap `i` of up to MAX_TOKENS rows, inside `taps`.
                        let dst = unsafe {
                            dptr(&self.resident.s().taps).add(taps.len() * MAX_TOKENS * hid)
                        };
                        copy(dst, x, th)?;
                        taps.push(dst.cast_const());
                    }
                    visit += 1;
                    let on = self.place.layer[step.layer];
                    if let Some(d) = capturing.filter(|&d| d == on) {
                        // A device's first segment is cut after one layer, so it
                        // starts work at once; later ones after `cut_every`.
                        let every = if cuts_here == 0 { 1 } else { cut_every };
                        if cut_every > 0 && since_cut >= every {
                            self.graphs[d].as_mut().expect("capturing").cut()?;
                            since_cut = 0;
                            cuts_here += 1;
                        }
                    } else {
                        since_cut = 0;
                        cuts_here = 0;
                    }
                    since_cut += 1;
                    move_to!(on);
                    let r = &self.resident;
                    layer_input = x;
                    let slot = step.cache;
                    let n = r.n_blocks;
                    let block_in = r.interleaved(&r.s().stack, 0, n, t, hid)?;
                    let mlp_in = if step.is_boundary {
                        anyhow::ensure!(n < MAX_BLOCKS, "more than {MAX_BLOCKS} block states");
                        if t == 1 {
                            // The block a boundary pushes after it runs is this input,
                            // so writing it now is what the push writes then.
                            copy(r.block(n, 1, hid), x, hid)?;
                            Feed::Device(r.block(0, 1, hid), (n + 1) * hid)
                        } else {
                            let base = dptr(&r.s().stack2);
                            // Each block's rows, then the input's, to every (n + 1)-th
                            // row: a strided copy each.
                            for s in 0..n {
                                // Safety: inside `stack2`.
                                runtime::copy_rows(
                                    unsafe { base.add(s * hid) },
                                    (n + 1) * hid,
                                    r.block(s, t, hid),
                                    hid,
                                    hid,
                                    t,
                                )?;
                            }
                            runtime::copy_rows(
                                unsafe { base.add(n * hid) },
                                (n + 1) * hid,
                                x,
                                hid,
                                hid,
                                t,
                            )?;
                            Feed::Device(base, t * (n + 1) * hid)
                        }
                    } else {
                        block_in
                    };
                    let cap = self.state.k[slot].len();
                    let mut feeds: Vec<Feed<'_>> = vec![
                        Feed::Device(x, th),
                        block_in,
                        mlp_in,
                        Feed::Device(r.window_ptr(slot, 0), keep_kv),
                        Feed::Device(r.window_ptr(slot, 1), keep_kv),
                        Feed::Device(r.window_ptr(slot, 2), keep_hid),
                        Feed::Device(r.window_ptr(slot, 3), keep_hid),
                        Feed::Device(dptr(&r.k[slot]), cap),
                        Feed::Device(dptr(&r.v[slot]), cap),
                    ];
                    if core_start <= step.layer && step.layer < core_end {
                        let idx = step.layer - core_start;
                        let on_pass = step.pass.is_some_and(|p| p > 0);
                        for m in 0..4 {
                            feeds.push(match (on_pass, messages.get(idx * 4 + m)) {
                                (true, Some(&(p, len))) => Feed::Device(p, len),
                                _ => Feed::Device(dptr(&r.s().zeros), th),
                            });
                        }
                        feeds.push(Feed::Device(
                            dptr(if on_pass { &r.s().ones } else { &r.s().zeros }),
                            th,
                        ));
                    }
                    let out = self.layers[step.layer].run_device(devices[on], &feeds)?;
                    // Outputs: x, then the new keys and values, then the four windows' rows.
                    // Row `len % rows`: a ring slot wraps, in two copies when the step
                    // straddles its end.
                    // Words a token's row takes in this slot: f32 or int8.
                    let words = out[1].1;
                    let paged_slot = self.qstash[slot].is_some();
                    let at = if paged_slot { self.vstart } else { self.state.len } * (words / t);
                    anyhow::ensure!(
                        self.resident.ring[slot] || at + words <= cap,
                        "slot {slot} is full"
                    );
                    let at = at % cap;
                    let first = words.min(cap - at);
                    // The cache appends and window rolls, none overlapping another,
                    // queued as one launch.
                    let mut batch: Vec<(*mut f32, *const f32, usize)> = Vec::with_capacity(8);
                    for (buf, src) in [
                        (&self.resident.k[slot], out[1].0),
                        (&self.resident.v[slot], out[2].0),
                    ] {
                        // Safety: inside the caches, by the split above.
                        batch.push((unsafe { dptr(buf).add(at) }, src, first));
                        if first < words {
                            batch.push((dptr(buf), unsafe { src.add(first) }, words - first));
                        }
                    }
                    for which in 0..4 {
                        let (p, len) = out[3 + which];
                        batch.push(self.resident.roll_conv(slot, which, p, len)?);
                    }
                    if let (Some(stash), Some(&(q, n))) = (&self.qstash[slot], out.get(7)) {
                        // The last token's queries, kept for choosing pages.
                        let row = n / t;
                        // Safety: row `t - 1` of the `[t, row]` queries.
                        batch.push((dptr(stash), unsafe { q.add((t - 1) * row) }, row));
                    }
                    Self::copy_many(&mut self.copiers[on], devices[on], &batch)?;
                    // The output is read where it lies: it stays put until this layer
                    // runs again, on the next pass, after everything that reads it.
                    x = out[0].0;
                }
            }
        }

        self.state.len += t;
        self.past.set(self.state.len);
        // As `sync_vpast`, which `devices` holding a borrow of `self` rules out here.
        let v = self.pager.as_ref().map_or(self.state.len, |p| p.vlen(self.state.len));
        self.vstart = v;
        self.vpast.set(v);
        self.tokens.extend_from_slice(tokens);
        move_to!(self.place.head);
        let head_dev = devices[self.place.head];
        let r = &self.resident;
        let n = r.n_blocks;
        if capture {
            anyhow::ensure!(
                taps.len() == TAP_VISITS.len(),
                "taps: {} of the tap visits ran",
                taps.len()
            );
            let blocks = r.interleaved(&r.s().stack, 0, n, t, hid)?;
            let feeds = [blocks, Feed::Device(x, th)];
            let (logits, normed) = match self.split_head.as_mut() {
                Some(split) => {
                    let (logits, normed) =
                        Self::split_logits(split, &mut self.graphs, capturing, head_dev, device, &feeds, t, hid)?;
                    runtime::make_current(head_dev)?;
                    (logits, runtime::read_words(normed, th)?)
                }
                None => {
                    let head = self.head.as_mut().expect("a whole head when it is not split");
                    head.set_rows(t)?;
                    // On the device, so a graphed step runs to the end before anything is read.
                    let outs = head.model.run_feeds_device(head_dev, &feeds, &head.outs)?;
                    if let Some(d) = capturing {
                        Self::launch_graph(&mut self.graphs, d)?;
                    }
                    (runtime::read_words(outs[0].0, outs[0].1)?, runtime::read_words(outs[1].0, outs[1].1)?)
                }
            };
            let taps: Vec<Vec<f32>> = taps
                .iter()
                .map(|&p| runtime::read_words(p, th))
                .collect::<anyhow::Result<_>>()?;
            runtime::make_current(device)?;
            // Each row's four states together: [T, 4, hidden].
            self.last_taps.clear();
            for row in 0..t {
                for tap in taps.iter().chain(std::iter::once(&normed)) {
                    self.last_taps
                        .extend_from_slice(&tap[row * hid..(row + 1) * hid]);
                }
            }
            if let Some(path) = &dump {
                use std::io::Write as _;
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)?;
                for (row, &tok) in tokens.iter().enumerate() {
                    f.write_all(&tok.to_le_bytes())?;
                    for v in &self.last_taps[row * 4 * hid..(row + 1) * 4 * hid] {
                        f.write_all(&v.to_le_bytes())?;
                    }
                }
            }
            let vocab = logits.len() / t;
            let rows: Vec<Vec<f32>> = logits.chunks(vocab).map(<[f32]>::to_vec).collect();
            return Ok(if all_rows {
                rows
            } else {
                vec![rows[t - 1].clone()]
            });
        }
        if all_rows {
            let blocks = r.interleaved(&r.s().stack, 0, n, t, hid)?;
            let feeds = [blocks, Feed::Device(x, th)];
            let logits = match self.split_head.as_mut() {
                Some(split) => {
                    Self::split_logits(split, &mut self.graphs, capturing, head_dev, device, &feeds, t, hid)?.0
                }
                None => {
                    let head = self.head.as_mut().expect("a whole head when it is not split");
                    head.set_rows(t)?;
                    let (ptr, len) = head.model.run_feeds_device(head_dev, &feeds, &head.outs)?.remove(0);
                    if let Some(d) = capturing {
                        Self::launch_graph(&mut self.graphs, d)?;
                    }
                    runtime::read_words(ptr, len)?
                }
            };
            runtime::make_current(device)?;
            let vocab = logits.len() / t;
            return Ok(logits.chunks(vocab).map(<[f32]>::to_vec).collect());
        }
        let queued = started.elapsed();
        // Only the last token's: each block's last row, gathered.
        let base = dptr(&r.s().stack);
        for s in 0..n {
            // Safety: inside `stack` and the block store.
            copy(
                unsafe { base.add(s * hid) },
                unsafe { r.block(s, t, hid).add((t - 1) * hid) },
                hid,
            )?;
        }
        let feeds = [
            Feed::Device(base, n * hid),
            // Safety: the last row of `x`.
            Feed::Device(unsafe { x.add((t - 1) * hid) }, hid),
        ];
        let logits = match capturing {
            // The logits stay on the device until the graph has run.
            Some(d) if self.greedy && self.split_head.is_some() && d == self.place.head => {
                // The split head: the normed state, then this device's rows and their
                // pick queued behind it; once the state is done, a copy of it runs the
                // first device's rows while this device's still run.
                let split = self.split_head.as_mut().expect("checked above");
                let unpadded = self.cfg.unpadded_vocab_size;
                for c in [&mut split.norm, &mut split.hi, &mut split.lo] {
                    c.set_rows(1)?;
                }
                let (normed, _) = split
                    .norm
                    .model
                    .run_feeds_device(head_dev, &feeds, &split.norm.outs)?
                    .remove(0);
                // The copy to the first device goes in the same segment: issued after
                // the graph, it would wait on this device's stream for the rows below.
                let lo_in = dptr(&split.lo_in);
                copy(lo_in, normed, hid)?;
                let g = self.graphs[d].as_mut().expect("capturing");
                g.cut()?;
                g.mark()?;
                let (hi, n_hi) = split
                    .hi
                    .model
                    .run_feeds_device(head_dev, &[Feed::Device(normed, hid)], &split.hi.outs)?
                    .remove(0);
                let hi_n = unpadded.saturating_sub(split.start).min(n_hi);
                let hi_pick = Self::queue_pick(&mut self.pickers[self.place.head], head_dev, hi, hi_n.max(1))?;
                Self::launch_graph(&mut self.graphs, d)?;
                self.graphs[d].as_ref().expect("capturing").wait_mark()?;
                runtime::make_current(device)?;
                let (lo, n_lo) = split
                    .lo
                    .model
                    .run_feeds_device(device, &[Feed::Device(lo_in, hid)], &split.lo.outs)?
                    .remove(0);
                let lo_pick =
                    Self::queue_pick(&mut self.pickers[SPLIT_HEAD_LO_DEVICE], device, lo, n_lo.min(unpadded))?;
                let lo_w = runtime::read_words(lo_pick, 2)?;
                runtime::make_current(head_dev)?;
                let hi_w = runtime::read_words(hi_pick, 2)?;
                // The first of tied maxima wins, as the host's argmax: the first rows'.
                self.device_pick = Some(if hi_n > 0 && hi_w[1] > lo_w[1] {
                    (split.start + hi_w[0].to_bits() as usize) as u32
                } else {
                    lo_w[0].to_bits()
                });
                Vec::new()
            }
            _ if self.split_head.is_some() => {
                let split = self.split_head.as_mut().expect("checked above");
                Self::split_logits(split, &mut self.graphs, capturing, head_dev, device, &feeds, 1, hid)?.0
            }
            Some(d) => {
                let head = self.head.as_mut().expect("a whole head when it is not split");
                head.set_rows(1)?;
                let (ptr, n) = head.model.run_feeds_device(head_dev, &feeds, &head.outs)?.remove(0);
                let picked = if self.greedy {
                    Some(Self::queue_pick(
                        &mut self.pickers[self.place.head],
                        head_dev,
                        ptr,
                        n.min(self.cfg.unpadded_vocab_size),
                    )?)
                } else {
                    None
                };
                Self::launch_graph(&mut self.graphs, d)?;
                match picked {
                    Some(out) => {
                        let word = runtime::read_words(out, 1)?;
                        self.device_pick = Some(word[0].to_bits());
                        Vec::new()
                    }
                    None => runtime::read_words(ptr, n)?,
                }
            }
            None => {
                let head = self.head.as_mut().expect("a whole head when it is not split");
                head.set_rows(1)?;
                head.model.run_feeds(head_dev, &feeds, &head.outs)?.remove(0)
            }
        };
        runtime::make_current(device)?;
        // INKLING2_STEP_TIMING: how long the host took to queue the step, against the
        // whole step (queueing plus waiting for the GPU to finish).
        if std::env::var_os("INKLING2_STEP_TIMING").is_some() {
            eprintln!(
                "step: queued in {:.1} ms, done in {:.1} ms",
                queued.as_secs_f64() * 1e3,
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(vec![logits])
    }

    fn step_rows_host(
        &mut self,
        device: &runtime::Device<'d>,
        tokens: &[u32],
        all_rows: bool,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        anyhow::ensure!(
            (1..=MAX_TOKENS).contains(&t),
            "a step takes 1 to {MAX_TOKENS} tokens, not {t}"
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
        self.past.set(self.state.len);
        self.device_pick = None;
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

        let feed = self.embed_feed(tokens);
        let mut x = self.embed.run(device, &[&feed])?.remove(0);
        for (r, row) in self.image_overrides(tokens)? {
            x[r * hid..(r + 1) * hid].copy_from_slice(row);
        }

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
                    let (kc, vc) = (&self.state.k[slot], &self.state.v[slot]);
                    let mut feeds: Vec<&[f32]> = vec![
                        &x, &block_in, &mlp_in, &conv[0], &conv[1], &conv[2], &conv[3], kc, vc,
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
                    // The KV caches are the large inputs, 2 MB each at 512 tokens, and
                    // the layer only reads them: passed in place they cost nothing,
                    // where copying them was 200 MB a token.
                    let feeds: Vec<Feed<'_>> = feeds
                        .into_iter()
                        .enumerate()
                        .map(|(i, f)| {
                            if i == 7 || i == 8 {
                                Feed::Borrow(f)
                            } else {
                                Feed::Copy(f)
                            }
                        })
                        .collect();
                    let mut out = self.layers[step.layer].run_feeds(device, &feeds)?;
                    let (conv3, conv2) = (out.remove(6), out.remove(5));
                    let (conv1, conv0) = (out.remove(4), out.remove(3));
                    let (v_new, k_new) = (out.remove(2), out.remove(1));
                    x = out.remove(0);
                    self.state.append_kv(slot, &k_new, &v_new)?;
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
        let head = self.head.as_mut().ok_or_else(|| {
            anyhow::anyhow!("the host path needs the whole head: run with INKLING2_SPLIT_HEAD=0")
        })?;
        if all_rows {
            head.set_rows(t)?;
            let head_blocks = interleave_blocks(&self.state.blocks, t, hid);
            let logits = head.run(device, &[&head_blocks, &x])?.remove(0);
            let vocab = logits.len() / t;
            return Ok(logits.chunks(vocab).map(<[f32]>::to_vec).collect());
        }
        // Only the last token's logits are wanted: its block states and hidden state.
        head.set_rows(1)?;
        let last = |v: &[f32]| v[(t - 1) * hid..t * hid].to_vec();
        let head_blocks: Vec<f32> = self.state.blocks.iter().flat_map(|b| last(b)).collect();
        Ok(vec![head.run(device, &[&head_blocks, &last(&x)])?.remove(0)])
    }

    /// Greedy speculative decoding's step: runs `next` with `draft` after it in one
    /// step and keeps `next` plus the longest prefix of `draft` that greedy decoding
    /// would have produced, undoing the rest. Returns the accepted draft tokens and the
    /// logits after the last token kept, as [`Self::step`] after each would have.
    ///
    /// The checks read each weight once for all of them, which is the saving; an
    /// empty draft is a plain step.
    pub fn step_speculative(
        &mut self,
        device: &runtime::Device<'d>,
        next: u32,
        draft: &[u32],
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        let draft = &draft[..draft.len().min(MAX_TOKENS - 1)];
        if draft.is_empty() {
            return Ok((Vec::new(), self.step(device, next)?));
        }
        let was = self.keep_undo;
        self.keep_undo(true);
        let mut tokens = vec![next];
        tokens.extend_from_slice(draft);
        let result = self.step_many_logits(device, &tokens);
        let mut rows = match result {
            Ok(rows) => rows,
            Err(e) => {
                self.keep_undo(was);
                return Err(e);
            }
        };
        let accepted = draft
            .iter()
            .zip(&rows)
            .take_while(|(d, row)| self.pick(row) == **d)
            .count();
        let len = self.len() - (draft.len() - accepted);
        self.truncate(len)?;
        self.keep_undo(was);
        Ok((draft[..accepted].to_vec(), rows.swap_remove(accepted)))
    }

    /// A draft for [`Self::step_speculative`] from the sequence itself (prompt lookup):
    /// what followed the latest earlier occurrence of its last `n` tokens, longest `n`
    /// first, with `next` taken as already appended. Up to `k` tokens; empty when the
    /// tail has not been seen before.
    pub fn lookup_draft(&self, next: u32, k: usize) -> Vec<u32> {
        let mut ctx = self.tokens.clone();
        ctx.push(next);
        lookup_draft(&ctx, k)
    }

    /// The most likely next token, masked to the real vocabulary.
    ///
    /// The unembedding is padded out to `vocab_size` and those rows are not trained, so
    /// an unmasked argmax can land on a padding slot.
    /// The vocabulary's size without the padding rows of the head: the logits past
    /// it are never picked.
    pub fn vocab(&self) -> usize {
        self.cfg.unpadded_vocab_size
    }

    pub fn pick(&self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            if let Some(token) = self.device_pick {
                return token;
            }
        }
        let n = self.cfg.unpadded_vocab_size;
        argmax(&logits[..n.min(logits.len())])
    }

    /// One token's embedding after `embed_norm`: the draft model's anchor input.
    pub fn embed_row(
        &mut self,
        device: &runtime::Device<'d>,
        token: u32,
    ) -> anyhow::Result<Vec<f32>> {
        if let Some(row) = self.image_rows.get(&token) {
            return Ok(row.clone());
        }
        self.embed.set_rows(1)?;
        let feed = self.embed_feed(&[token]);
        let on = match (self.place.layer[0], &self.second) {
            (1, Some(second)) => second,
            _ => device,
        };
        runtime::make_current(on)?;
        let row = self.embed.run(on, &[&feed]);
        runtime::make_current(device)?;
        Ok(row?.remove(0))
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
/// [`Engine::lookup_draft`] over `ctx`: the continuation of the latest earlier
/// occurrence of `ctx`'s last 3 or 2 tokens (one token alone matches too often to
/// be worth a check), up to `k` of them.
pub fn lookup_draft(ctx: &[u32], k: usize) -> Vec<u32> {
    for n in (2..=3usize).rev() {
        if ctx.len() <= n {
            continue;
        }
        let tail = &ctx[ctx.len() - n..];
        // Latest first; the match must end before the tail itself.
        for start in (0..ctx.len() - n).rev() {
            if &ctx[start..start + n] == tail {
                let from = start + n;
                let to = (from + k).min(ctx.len());
                if from < to {
                    return ctx[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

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
