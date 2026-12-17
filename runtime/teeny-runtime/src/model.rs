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

//! Runs a lowered `teeny-core` [`Graph`] on the backend this crate was built for: CUDA,
//! RISC-V (natively, or under `qemu-riscv64`) or x86. [`RuntimeModel`] is how teenygrad runs a
//! model, from teeny-llm's step graphs to an imported ONNX model, and the same model gives
//! the same answer on every backend.
//!
//! Kernels are launched one at a time through [`teeny_core::device::Device::launch`].
//! Parameters and inputs get their own buffers; activations come from a pool and go back to
//! it as soon as nothing reads them again.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::ExecKernel;
use crate::memory::{MemoryLimits, Reservation};
use crate::state::{KV_WRITE_BLOCK, KvWrite, StateBuffer, StateUpdate, pack_kv_write};
use anyhow::{Context, Result, anyhow, bail, ensure};
use teeny_core::device::Device as _;
use teeny_core::device::backend::Backend;
use teeny_core::device::buffer::Buffer as _;
use teeny_core::device::program::{ArgVisitor, Kernel, KernelArgs, Program as _};
use teeny_core::device::stream::Stream as _;
use teeny_core::device::topology::UnitId;
use teeny_core::graph::{DtypeRepr, Graph, Shape};
use teeny_core::model::{Lowering, LoweringMode, ParamBinding, RawPtr, RuntimeOp};

mod lanes;
pub use lanes::UnitTiming;

/// The device of backend `B`.
type Device<'a, B> = <B as Backend>::Device<'a>;
/// A buffer of `N` on backend `B`'s device.
type Buffer<'a, B, N> = <Device<'a, B> as teeny_core::device::Device<'a>>::Buffer<N>;
/// Kernel `K` loaded on backend `B`'s device.
type Program<'a, B, K> = <Device<'a, B> as teeny_core::device::Device<'a>>::Program<K>;
/// What backend `B` compiles a kernel for.
type Target<B> = <B as Backend>::Target;
/// Backend `B`'s stream, which [`BackendModel::capture`] records a pass on.
type Stream<'a, B> = <Device<'a, B> as teeny_core::device::Device<'a>>::Stream;
/// What backend `B`'s stream records.
type Recording<'a, B> = <Stream<'a, B> as teeny_core::device::stream::Stream<'a>>::Recording;

/// Whether backend `B`'s stream records work for a replay; see [`crate::capture::CAPTURES`].
pub(crate) fn captures<B: Backend>() -> bool {
    <Stream<'static, B> as teeny_core::device::stream::Stream<'static>>::RECORDS
}

/// One recorded kernel argument -- see [`PackedArgs`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum Arg {
    Ptr(RawPtr),
    Bool(bool),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
}

/// A kernel argument list recorded from [`RuntimeOp::pack_args`] (which emits arguments through
/// a `dyn ArgVisitor`) and replayed into a backend's [`teeny_core::device::Device::launch`]
/// (which takes them as [`KernelArgs`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PackedArgs(Vec<Arg>);

impl ArgVisitor for PackedArgs {
    fn visit_ptr(&mut self, ptr: *mut core::ffi::c_void) {
        self.0.push(Arg::Ptr(ptr));
    }
    fn visit_bool(&mut self, val: bool) {
        self.0.push(Arg::Bool(val));
    }
    fn visit_i8(&mut self, val: i8) {
        self.0.push(Arg::I8(val));
    }
    fn visit_i16(&mut self, val: i16) {
        self.0.push(Arg::I16(val));
    }
    fn visit_i32(&mut self, val: i32) {
        self.0.push(Arg::I32(val));
    }
    fn visit_i64(&mut self, val: i64) {
        self.0.push(Arg::I64(val));
    }
    fn visit_u8(&mut self, val: u8) {
        self.0.push(Arg::U8(val));
    }
    fn visit_u16(&mut self, val: u16) {
        self.0.push(Arg::U16(val));
    }
    fn visit_u32(&mut self, val: u32) {
        self.0.push(Arg::U32(val));
    }
    fn visit_u64(&mut self, val: u64) {
        self.0.push(Arg::U64(val));
    }
    fn visit_f32(&mut self, val: f32) {
        self.0.push(Arg::F32(val));
    }
    fn visit_f64(&mut self, val: f64) {
        self.0.push(Arg::F64(val));
    }
}

impl KernelArgs for PackedArgs {
    fn visit_args<V: ArgVisitor>(&self, visitor: &mut V) {
        for arg in &self.0 {
            match *arg {
                Arg::Ptr(v) => visitor.visit_ptr(v),
                Arg::Bool(v) => visitor.visit_bool(v),
                Arg::I8(v) => visitor.visit_i8(v),
                Arg::I16(v) => visitor.visit_i16(v),
                Arg::I32(v) => visitor.visit_i32(v),
                Arg::I64(v) => visitor.visit_i64(v),
                Arg::U8(v) => visitor.visit_u8(v),
                Arg::U16(v) => visitor.visit_u16(v),
                Arg::U32(v) => visitor.visit_u32(v),
                Arg::U64(v) => visitor.visit_u64(v),
                Arg::F32(v) => visitor.visit_f32(v),
                Arg::F64(v) => visitor.visit_f64(v),
            }
        }
    }
}

/// The type-erased kernel every [`RuntimeModel`] program is loaded as: kernels are compiled via
/// [`ExecKernel`], and only launched through this type, whose arguments are [`PackedArgs`].
pub struct PackedKernel;

impl Kernel for PackedKernel {
    type Args<'a> = PackedArgs;

    fn name(&self) -> &str {
        "packed"
    }

    fn source(&self) -> &str {
        ""
    }

    fn kernel_source(&self) -> &str {
        ""
    }

    fn entry_point_source(&self) -> &str {
        ""
    }
}

fn dtype_bytes(dtype: DtypeRepr) -> usize {
    match dtype {
        DtypeRepr::Bool | DtypeRepr::I8 | DtypeRepr::U8 => 1,
        DtypeRepr::I16 | DtypeRepr::U16 | DtypeRepr::F16 | DtypeRepr::BF16 => 2,
        DtypeRepr::I32 | DtypeRepr::U32 | DtypeRepr::F32 => 4,
        DtypeRepr::I64 | DtypeRepr::U64 | DtypeRepr::F64 => 8,
    }
}

fn resolve_shape(shape: &Shape, batch_size: usize) -> Vec<usize> {
    shape.iter().map(|d| d.unwrap_or(batch_size)).collect()
}

/// A DAG node's concrete shape: its own shape where that is known, and the shape
/// [`concrete_dag_shapes`] worked out (`derived`) only for the dimensions it leaves
/// unknown. Several graph nodes can lower to one DAG node -- constants folded into
/// their consumer, say -- so the derived map can carry another node's shape (a 9-value
/// input came out sized for its 1-value clip bound); the node's own shape is the
/// authority wherever it has one.
fn node_shape(own: &Shape, derived: Option<&Vec<usize>>, rows: usize) -> Vec<usize> {
    match derived {
        Some(d) if d.len() == own.len() => {
            own.iter().zip(d).map(|(o, &dv)| o.unwrap_or(dv)).collect()
        }
        Some(d) if own.iter().any(Option::is_none) => d.clone(),
        _ => resolve_shape(own, rows),
    }
}

/// Every DAG node's concrete shape at `rows` rows, for the nodes the graph maps to.
///
/// Inputs take `rows` for their unknown dimensions, or their shape in `inputs` (by graph
/// index, [`CompileOptions::input_shapes`]) where it gives one; every other node applies its own
/// shape rule ([`teeny_core::graph::infer_output_shape`]) to its inputs' concrete
/// shapes. Filling unknowns with `rows` node by node instead would be wrong for any
/// op downstream of one whose row count is not the input's -- a linear after a
/// regroup to `rows * heads`, say, would get `rows`.
fn concrete_dag_shapes(
    graph: &Graph,
    graph_to_dag: &[usize],
    rows: usize,
    inputs: &BTreeMap<usize, Vec<usize>>,
) -> HashMap<usize, Vec<usize>> {
    let mut shapes: Vec<Shape> = Vec::with_capacity(graph.nodes.len());
    for (gi, node) in graph.nodes.iter().enumerate() {
        let shape = if let Some(given) = inputs.get(&gi).filter(|_| node.inputs.is_empty()) {
            given.iter().copied().map(Some).collect()
        } else if node.inputs.is_empty() {
            node.shape.clone()
        } else {
            let inputs: Vec<&Shape> = node.inputs.iter().map(|&i| &shapes[i]).collect();
            let inferred = teeny_core::graph::infer_output_shape(&node.op, &inputs);
            // Keep every dimension the graph recorded and take the rule's only where the
            // graph left one unknown: some rules are weaker than the builder that recorded
            // the shape (MatMul's doesn't broadcast batch axes, so a [1, m, k] operand
            // against a [4, k, n] one would come out [1, m, n], not [4, m, n]).
            if inferred.len() == node.shape.len() {
                node.shape
                    .iter()
                    .zip(&inferred)
                    .map(|(&recorded, &rule)| recorded.or(rule))
                    .collect()
            } else {
                node.shape.clone()
            }
        };
        shapes.push(shape.iter().map(|d| Some(d.unwrap_or(rows))).collect());
    }
    graph_to_dag
        .iter()
        .enumerate()
        .filter_map(|(gi, &di)| {
            let shape = shapes.get(gi)?;
            Some((di, shape.iter().map(|d| d.unwrap_or(rows)).collect()))
        })
        .collect()
}

/// How many `f32` words `n_elems` elements of `dtype` occupy. Storage is always words,
/// since kernels only ever see the raw pointer.
fn buffer_words(n_elems: usize, dtype: DtypeRepr) -> usize {
    data_words(n_elems, dtype).max(1)
}

/// `f32` words that `n_elems` elements of `dtype` fill: what a feed, a seed or an output
/// holds. [`buffer_words`], what a buffer for them holds, is never less than one, since a
/// device refuses an allocation of nothing.
fn data_words(n_elems: usize, dtype: DtypeRepr) -> usize {
    (n_elems * dtype_bytes(dtype)).div_ceil(4)
}

/// Copies the first `words` words of `buffer` to the host. An empty tensor's buffer still
/// holds a word, and none of it is data.
fn read_words<B: Backend>(buffer: &Buffer<'_, B, f32>, words: usize) -> Result<Vec<f32>> {
    if words == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0f32; words];
    buffer.to_host(&mut out)?;
    Ok(out)
}

/// Operand input to the slots it fills, and every slot that holds an operand's value,
/// from the lowering's [`ParamBinding`]s.
///
/// Each binding is checked: its slot must exist and be the operand's size, so a
/// binding that disagrees with the kernel is an error here instead of a wrong answer.
/// An `Input` operand counts as one only when every node that reads it reads it from a
/// slot; one that is also read as an activation stays a feed.
#[allow(clippy::type_complexity)]
fn bind_operands<B: Backend>(
    bindings: &[ParamBinding],
    graph_to_dag: &[usize],
    parents: &[Vec<usize>],
    nodes: &[Node<'_, B>],
    names: &HashMap<usize, String>,
) -> Result<(
    BTreeMap<usize, Vec<(usize, usize)>>,
    BTreeSet<(usize, usize)>,
)> {
    let name = |idx: usize| {
        names
            .get(&idx)
            .cloned()
            .unwrap_or_else(|| format!("#{idx}"))
    };
    let mut slots: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut unloaded = BTreeSet::new();
    for b in bindings {
        let operand = *graph_to_dag
            .get(b.operand)
            .ok_or_else(|| anyhow!("binding names graph node {}, past the graph", b.operand))?;
        let op = nodes
            .get(b.node)
            .and_then(|n| n.op.as_ref())
            .ok_or_else(|| anyhow!("binding names DAG node {}, which runs no kernel", b.node))?;
        let shape = op.param_shapes.get(b.param).ok_or_else(|| {
            anyhow!(
                "node {} ({}) has no parameter slot {} for operand {} ({})",
                b.node,
                name(b.node),
                b.param,
                operand,
                name(operand)
            )
        })?;
        let slot_elems: usize = shape.iter().product();
        let operand_elems: usize = nodes[operand].output_shape.iter().product();
        ensure!(
            slot_elems == operand_elems,
            "node {} ({}) reads operand {} ({}, shape {:?}) from parameter slot {}, \
             which has shape {shape:?}",
            b.node,
            name(b.node),
            operand,
            name(operand),
            nodes[operand].output_shape,
            b.param
        );
        unloaded.insert((b.node, b.param));
        if nodes[operand].op.is_none() {
            slots.entry(operand).or_default().push((b.node, b.param));
        }
    }
    // Keep only the operands no node reads as an activation.
    slots.retain(|&operand, filled| {
        parents.iter().enumerate().all(|(child, ps)| {
            !ps.contains(&operand) || filled.iter().any(|&(node, _)| node == child)
        })
    });
    Ok((slots, unloaded))
}

/// Allocates a zero-filled buffer of `n_elems` elements of `dtype`. Storage is always `f32`
/// words (rounded up), since kernels only ever see the raw pointer.
fn zeroed_buffer<'a, B: Backend>(
    device: &Device<'a, B>,
    n_elems: usize,
    dtype: DtypeRepr,
) -> Result<Buffer<'a, B, f32>> {
    let words = (n_elems * dtype_bytes(dtype)).div_ceil(4).max(1);
    let mut buf = device.buffer::<f32>(words)?;
    buf.to_device(&vec![0.0f32; words])?;
    Ok(buf)
}

/// How much larger than the request a free buffer may be and still be reused.
///
/// Bounds what a node holds beyond its own size, since the spare words stay resident.
/// Above this the pool allocates instead, trading a little more total allocation for a
/// lower live peak. Measured over the FoundationStereo export at 480x640, 15651
/// activation buffers:
///
/// ```text
/// factor   allocated   live peak
///      1    16.60 GiB    3.62 GiB   exact match: a buffer per distinct size, all held
///      2     6.72 GiB    4.04 GiB
///      3     6.01 GiB    4.16 GiB
///      4     5.98 GiB    4.30 GiB
///      8     6.15 GiB    4.87 GiB
///   none     8.13 GiB    8.11 GiB   any buffer that fits, however much larger
/// ```
///
/// `allocated` is what the device is holding by the end, since the pool never gives a
/// buffer back, so that is the number a board has to have. Three is where it stops
/// falling; four buys 0.03 GiB of it for 0.14 GiB of peak.
const WASTE_FACTOR: usize = 3;

/// Buffers that nothing needs any more, ready to be handed out again.
///
/// Keyed by each buffer's real capacity in words, and a request takes the smallest one
/// that fits rather than one of exactly its size. That is safe because a node's buffer
/// is only ever read and written through the node's own shape: `read_output_f32` and
/// `read_output_bytes` size the host side from `output_shape`, and both `to_device` and
/// `to_host` take a slice shorter than the buffer. The words past the node's own output
/// are never touched, which is also why `acquire` zeroes only as many as the node asked
/// for.
struct BufferPool<'a, B: Backend> {
    /// Free buffers by their real capacity in words, smallest key first, so a request
    /// can be served by the smallest buffer that already fits.
    free: BTreeMap<usize, Vec<Buffer<'a, B, f32>>>,
    /// How many buffers were handed out, and how many of those came from the pool.
    acquired: usize,
    reused: usize,
    /// Words allocated rather than reused, and the most held at once.
    allocated_words: usize,
    live_words: usize,
    peak_words: usize,
    /// Zeros to clear an acquired buffer from, grown to the largest request, so a
    /// clear copies rather than allocating a vector of zeros every time.
    zeros: Vec<f32>,
    /// The memory its buffers hold, against the domain's limit: a model's pool holds its
    /// weights and inputs too.
    memory: Reservation,
}

impl<B: Backend> Default for BufferPool<'_, B> {
    fn default() -> Self {
        Self {
            free: BTreeMap::new(),
            acquired: 0,
            reused: 0,
            allocated_words: 0,
            live_words: 0,
            peak_words: 0,
            zeros: Vec::new(),
            memory: Reservation::default(),
        }
    }
}

/// What a run cost in buffers.
///
/// `peak_words` is the most held at once and `allocated_words` the total asked of the
/// device, which is the same number only when nothing could be reused. Both count a
/// buffer's real capacity, which can exceed what the node asked for: a request is
/// served by the smallest free buffer that fits, so the words a node does not use are
/// still held.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BufferStats {
    /// Buffers handed to a node's output.
    pub acquired: usize,
    /// How many of those came back from the pool rather than from the device.
    pub reused: usize,
    /// Words the device was asked for, across the run.
    pub allocated_words: usize,
    /// The most words held by activations at one time.
    pub peak_words: usize,
}

impl<'a, B: Backend> BufferPool<'a, B> {
    /// A zeroed buffer of at least `words` words, and its real capacity.
    ///
    /// Served by the smallest free buffer that fits, not only by one of exactly the
    /// right size. Exact matching kept a buffer per distinct size for the whole run, so
    /// what the pool held grew to the total ever allocated -- 16.60 GiB for the
    /// FoundationStereo export at 480x640, against a live peak of 3.62 GiB, which is
    /// out of memory on a 16 GiB card. Reads and writes are bounded by what the node
    /// asked for, so the spare words at the end are never touched.
    ///
    /// Zeroed on every acquire, not just on allocation: a kernel that writes only part
    /// of its output would otherwise read the last tensor that lived here, which is a
    /// bug that would appear only once buffers start being shared. Only the words the
    /// node will use are zeroed, for the same reason the rest is never read.
    fn acquire(
        &mut self,
        device: &Device<'a, B>,
        words: usize,
    ) -> Result<(Buffer<'a, B, f32>, usize)> {
        self.acquired += 1;
        let words = words.max(1);
        // The smallest free capacity that fits, but not one so much larger that holding
        // it costs more than a fresh allocation: the words a node does not use are
        // still resident, so an unbounded best fit traded the total allocated for a
        // higher live peak. Up to WASTE_FACTOR times the request, else allocate.
        let fit = self
            .free
            .range(words..=words.saturating_mul(WASTE_FACTOR))
            .find(|(_, bufs)| !bufs.is_empty())
            .map(|(&capacity, _)| capacity);
        if let Some(capacity) = fit
            && let Some(mut buf) = self.free.get_mut(&capacity).and_then(|v| v.pop())
        {
            self.reused += 1;
            self.live_words += capacity;
            self.peak_words = self.peak_words.max(self.live_words);
            buf.to_device(self.zeros(words))?;
            return Ok((buf, capacity));
        }
        self.memory.reserve(&[("activations", words as u64 * 4)])?;
        self.allocated_words += words;
        self.live_words += words;
        self.peak_words = self.peak_words.max(self.live_words);
        let mut buf = device.buffer::<f32>(words)?;
        buf.to_device(self.zeros(words))?;
        Ok((buf, words))
    }

    /// `words` zeros, from the pool's own buffer of them.
    fn zeros(&mut self, words: usize) -> &[f32] {
        if self.zeros.len() < words {
            self.zeros.resize(words, 0.0);
        }
        &self.zeros[..words]
    }

    /// Starts a run's accounting afresh, keeping the free buffers and the zeros.
    fn begin_run(&mut self) {
        self.acquired = 0;
        self.reused = 0;
        self.allocated_words = 0;
        self.live_words = 0;
        self.peak_words = 0;
    }

    /// Takes a buffer back, filed under the capacity `acquire` reported for it.
    fn release(&mut self, capacity: usize, buf: Buffer<'a, B, f32>) {
        self.live_words = self.live_words.saturating_sub(capacity);
        self.free.entry(capacity).or_default().push(buf);
    }

    fn stats(&self) -> BufferStats {
        BufferStats {
            acquired: self.acquired,
            reused: self.reused,
            allocated_words: self.allocated_words,
            peak_words: self.peak_words,
        }
    }
}

/// One input to [`RuntimeModel::run_feeds`].
#[derive(Clone, Copy, Debug)]
pub enum Feed<'f> {
    /// Copied into the input's device buffer.
    Copy(&'f [f32]),
    /// Read in place by the kernels, where they can read host memory, and copied
    /// otherwise. For large inputs the kernels only read, such as a KV cache.
    Borrow(&'f [f32]),
    /// A value another model of the same backend left in device memory, copied device to
    /// device into the input's buffer: a peer copy where it is on another GPU. Made with
    /// [`Feed::device`].
    Device(DeviceFeed),
    /// A value in this device's memory, read in place by the kernels, as [`Feed::Borrow`]
    /// reads the host's: a KV cache held on the device. Made with [`Feed::in_place`].
    InPlace(DeviceFeed),
    /// State kept from run to run ([`crate::state`]), such as a KV cache: read in place
    /// where the running device's kernels can, and else copied in from host memory. Fails
    /// where it is in another device's memory.
    State(&'f StateBuffer<'f>),
}

/// A value in device memory: one a run left there, where [`BackendModel::run_feeds_values`]
/// was asked to, which stays valid until the model that produced it runs again or is
/// dropped; or a buffer's contents ([`DeviceValue::of`]), valid while the buffer lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceValue {
    ptr: RawPtr,
    words: usize,
}

impl DeviceValue {
    /// The first `words` 4-byte words of `buffer`, to feed with [`Feed::in_place`] or
    /// [`Feed::device`].
    pub fn of<'b>(buffer: &impl teeny_core::device::buffer::Buffer<'b, f32>, words: usize) -> Self {
        Self {
            ptr: buffer.as_raw_ptr(),
            words,
        }
    }

    /// Its length in 4-byte words, as a [`Feed::Copy`] of it would be.
    pub fn words(&self) -> usize {
        self.words
    }
}

/// A [`DeviceValue`] fed to another model ([`Feed::device`]).
#[derive(Clone, Copy, Debug)]
pub struct DeviceFeed(DeviceValue);

impl Feed<'_> {
    /// Feeds `value`, left in device memory by another model of the same backend.
    ///
    /// # Safety
    ///
    /// The model that produced `value` must not have run again or been dropped since: its
    /// memory would hold something else, or nothing.
    pub unsafe fn device(value: DeviceValue) -> Self {
        Feed::Device(DeviceFeed(value))
    }

    /// Feeds `value` without copying it: the kernels read it where it is, for this run only.
    /// For large inputs that stay on the device and that kernels only read, such as a KV
    /// cache.
    ///
    /// # Safety
    ///
    /// `value` must lie in memory the running model's own device can read, hold the words it
    /// claims, and stay allocated and unwritten until the run returns.
    pub unsafe fn in_place(value: DeviceValue) -> Self {
        Feed::InPlace(DeviceFeed(value))
    }

    /// The feed's length in 4-byte words.
    fn words(&self) -> usize {
        match self {
            Feed::Copy(data) | Feed::Borrow(data) => data.len(),
            Feed::Device(DeviceFeed(value)) | Feed::InPlace(DeviceFeed(value)) => value.words,
            Feed::State(state) => state.words(),
        }
    }
}

/// One output of [`BackendModel::run_feeds_values`].
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Read back to the host.
    Host(Vec<f32>),
    /// Left in device memory.
    Device(DeviceValue),
}

impl Value {
    /// The value on the host, if it was read back.
    pub fn into_host(self) -> Result<Vec<f32>> {
        match self {
            Value::Host(data) => Ok(data),
            Value::Device(_) => bail!("the value was left in device memory, not read back"),
        }
    }
}

fn ptr<B: Backend>(buf: &Buffer<'_, B, f32>) -> RawPtr {
    buf.as_raw_ptr()
}

/// `words` zeroed words on `device`, at least one.
pub(crate) fn zeroed_words<'a, B: Backend>(
    device: &Device<'a, B>,
    words: usize,
) -> Result<Buffer<'a, B, f32>> {
    zeroed_buffer::<B>(device, words, DtypeRepr::F32)
}

/// Copies `feed` into an input's `buffer`: from the host, or device to device. State must
/// be in host memory or this device's.
fn copy_feed<B: Backend>(buffer: &mut Buffer<'_, B, f32>, feed: Feed<'_>) -> Result<()> {
    match feed {
        Feed::Copy(data) | Feed::Borrow(data) => buffer.to_device(data),
        // SAFETY: a `DeviceFeed` is made only by `Feed::device` and `Feed::in_place`, whose
        // caller vouches that its memory still holds the value. On a backend whose device
        // memory is the host's, that makes it a host slice.
        Feed::Device(DeviceFeed(value)) | Feed::InPlace(DeviceFeed(value)) => unsafe {
            if B::HOST_MEMORY {
                buffer.to_device(std::slice::from_raw_parts(value.ptr.cast(), value.words))
            } else {
                buffer.copy_from_device(value.ptr, value.words)
            }
        },
        // SAFETY: the model reads its feeds before it writes any state, so nothing writes
        // the host words while they are copied; and the buffer is alive and holds `words()`.
        Feed::State(state) => unsafe {
            match state.host_words() {
                Some(words) => buffer.to_device(words),
                None => buffer.copy_from_device(state.raw(), state.words()),
            }
        },
    }
}

/// A padded output buffer, for ops whose kernel writes rows with a stride wider than the
/// tight output layout (see [`RuntimeOp::forward_output_row_stride`]).
struct Padded<'a, B: Backend> {
    buf: Buffer<'a, B, f32>,
    natural_stride: usize,
    required_stride: usize,
    n_rows: usize,
}

struct Node<'a, B: Backend> {
    /// `None` for `Input` placeholder nodes.
    op: Option<NodeOp<'a, B>>,
    /// The shape this run produces: [`Self::graph_shape`] resolved for the current
    /// row count ([`RuntimeModel::set_rows`]).
    output_shape: Vec<usize>,
    /// The graph's shape, whose unknown dimensions take the row count.
    graph_shape: Shape,
    /// Words the node needs at the compiled row count, the most any run can ask for.
    max_words: usize,
    /// The output buffer, held only while something still needs it.
    ///
    /// An input's is allocated once and kept, since a feed is written before the run
    /// and read whenever its consumers come up. An op's is taken from the pool just
    /// before it runs and given back once the last node that reads it has run, which is
    /// what keeps a long graph's footprint to what is live rather than to its whole
    /// sum: for the FoundationStereo export at 480x640 that is the difference between
    /// 42 GiB and 274 GiB.
    output: Option<Buffer<'a, B, f32>>,
    /// Words the node's output needs, which is what it asks the pool for.
    words: usize,
    /// The real capacity of the buffer in `output`, which can exceed `words` when the
    /// pool served the request from a larger free buffer. Release files it under this,
    /// so the spare capacity stays findable.
    capacity: usize,
    /// The last step of the run that reads this node, if any reads it at all.
    last_reader: Option<usize>,
    /// What the buffer's bytes mean, for reading it back at the right width.
    dtype: DtypeRepr,
}

/// Which units [`RuntimeModel::compile_with`] compiles each node's forward kernel for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VariantPolicy {
    /// Unit 0 only, on the target the caller passes: what [`RuntimeModel::compile`] does.
    #[default]
    Single,
    /// Every unit of the device ([`crate::unit_targets`]), unit 0 still on the caller's
    /// target. Units whose targets are equal share one artifact and one loaded program.
    All,
}

/// How [`RuntimeModel::compile_with`] compiles a model, and where its nodes run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompileOptions {
    /// Which units each node's forward kernel is compiled for.
    pub policy: VariantPolicy,
    /// Nodes pinned to a unit: they run there, and are compiled for it whatever `policy`
    /// says.
    pub pins: Pins,
    /// How a forward run issues its launches.
    pub placement: Placement,
    /// The most words a schedule's arena may take: laying out a bigger one fails, before
    /// anything runs. `None`, the default, sets no limit.
    pub arena_cap_words: Option<usize>,
    /// The most memory each memory domain may hold ([`crate::memory`]): checked before the
    /// model allocates anything, and as its buffers grow. Empty, the default: unlimited.
    pub memory: MemoryLimits,
    /// Concrete shapes for `Input` nodes, by graph index, at the row count the model is
    /// compiled for, in place of their graph shapes: for an input that another model
    /// computes, where a custom op's graph shape need not be what it really writes
    /// (a [`crate::split::SplitModel`]'s segments). Change them with the row count through
    /// [`BackendModel::set_rows_with`]. Empty, the default: every input as its graph says.
    pub input_shapes: BTreeMap<usize, Vec<usize>>,
    /// The `Input` nodes, by graph index, that are state kept from run to run
    /// ([`crate::state`]), such as KV caches. Each is meant to be fed in place, so the model
    /// allocates no buffer for it until a run feeds it some other way. Where any is set, and
    /// the device has memory of its own, the kernel that writes state is compiled too.
    pub states: BTreeSet<usize>,
}

impl CompileOptions {
    /// What [`RuntimeModel::compile`] uses: [`VariantPolicy::Single`], the pins
    /// `TEENY_PLACE` sets ([`Pins::from_env`]), and `TEENY_PLACEMENT`'s
    /// [`Placement`].
    /// [`Placement::Auto`] compiles with [`VariantPolicy::All`], since it may place a node
    /// on any unit.
    pub fn from_env() -> Result<Self> {
        let placement = Placement::from_env()?;
        Ok(Self {
            policy: if placement == Placement::Auto {
                VariantPolicy::All
            } else {
                VariantPolicy::Single
            },
            pins: Pins::from_env()?,
            placement,
            arena_cap_words: match std::env::var("TEENY_ARENA_CAP_WORDS") {
                Ok(v) => Some(v.trim().parse().with_context(|| {
                    format!("TEENY_ARENA_CAP_WORDS={v:?} is not a number of words")
                })?),
                Err(_) => None,
            },
            memory: MemoryLimits::from_env()?,
            input_shapes: BTreeMap::new(),
            states: BTreeSet::new(),
        })
    }
}

/// How a forward run ([`RuntimeModel::run_feeds`]) issues its launches: `TEENY_PLACEMENT`.
/// Training runs ignore it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Placement {
    /// Plan each run as it comes, buffers from the model's pool: `off`, the default.
    #[default]
    Off,
    /// Lay the run out once as a schedule, every launch's arguments packed, and replay it on
    /// the calling thread while the outputs and row count stay the same: `sequential`. A
    /// model holding an op whose arguments change between steps
    /// ([`teeny_core::model::RuntimeOp::per_step_slots`]), or a pinned node, runs as `off`
    /// ([`RuntimeModel::schedule_refusal`] says why).
    Sequential,
    /// Run each row count by its plan (`plans/` under the kernel cache): `auto`. The first
    /// run at a row count without one tunes the launches the Tune DB is missing, inside
    /// `TEENY_TUNE_BUDGET` seconds (60 by default), places the nodes, and writes the plan
    /// [`crate::place::keep_gate`] allows. A placed plan runs as a schedule across the
    /// units, a `sequential` one as [`Self::Sequential`]; with no plan the run is
    /// [`Self::Off`], and says why once per process. Compiles every unit's variants.
    Auto,
}

impl Placement {
    /// `TEENY_PLACEMENT`: `off` (or unset), `sequential` or `auto`.
    pub fn from_env() -> Result<Self> {
        match std::env::var("TEENY_PLACEMENT") {
            Ok(value) => value.parse(),
            Err(_) => Ok(Self::Off),
        }
    }
}

impl std::str::FromStr for Placement {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim() {
            "" | "off" => Ok(Self::Off),
            "sequential" => Ok(Self::Sequential),
            "auto" => Ok(Self::Auto),
            other => bail!(
                "TEENY_PLACEMENT={other:?}: the placements are `off`, `sequential` and `auto`"
            ),
        }
    }
}

/// Nodes pinned to units, by name: `TEENY_PLACE='*linear*=a100,lm_head=x100'`.
///
/// Each pin is a node-name pattern, where `*` matches any run of characters, and the name
/// of a unit, as `Device::units` names them. A node runs on the unit of the first pin its
/// name matches (a node without a name is `#<index>`), and on unit 0 when none does. A
/// pinned node's launches run on its unit one at a time: each finishes before the next node
/// starts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pins(Vec<(String, String)>);

impl Pins {
    /// Parses `pattern=unit` pairs separated by commas; whitespace around each is ignored.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut pins = Vec::new();
        for pin in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let Some((pattern, unit)) = pin.split_once('=') else {
                bail!(
                    "the pin `{pin}` has no `=`: write `<node pattern>=<unit>`, as `*linear*=a100`"
                );
            };
            let (pattern, unit) = (pattern.trim(), unit.trim());
            ensure!(
                !pattern.is_empty() && !unit.is_empty(),
                "the pin `{pin}` needs both a node pattern and a unit, as `*linear*=a100`"
            );
            pins.push((pattern.to_string(), unit.to_string()));
        }
        Ok(Self(pins))
    }

    /// The pins in `TEENY_PLACE`; none when it is unset or empty.
    pub fn from_env() -> Result<Self> {
        match std::env::var("TEENY_PLACE") {
            Ok(spec) => Self::parse(&spec).context("TEENY_PLACE"),
            Err(_) => Ok(Self::default()),
        }
    }

    /// Whether there are no pins.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The pins, as `(node pattern, unit)` pairs, in order.
    pub(crate) fn pairs(&self) -> &[(String, String)] {
        &self.0
    }

    /// Pins from `(node pattern, unit)` pairs.
    pub(crate) fn from_pairs(pairs: Vec<(String, String)>) -> Self {
        Self(pairs)
    }

    /// The unit the first pin matching node name `name` names.
    pub(crate) fn unit_for(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(pattern, _)| glob_matches(pattern, name))
            .map(|(_, unit)| unit.as_str())
    }
}

/// [`Placement::Auto`]'s decision for one row count.
#[derive(Debug, Clone)]
enum AutoState {
    /// Run each listed node on its unit, the rest on unit 0.
    Placed(Vec<(usize, UnitId)>),
    /// Run as [`Placement::Sequential`].
    Sequential,
    /// Run as [`Placement::Off`], for this reason.
    Off(String),
}

/// How many times [`Placement::Auto`] has tuned in this process: a test's way to see that
/// a second load found the plan the first wrote.
static AUTO_TUNES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many times [`Placement::Auto`] has tuned a model in this process.
pub fn auto_tunes() -> usize {
    AUTO_TUNES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Says, once per process, why [`Placement::Auto`] runs a model as `off`.
fn explain_auto_once(why: &str) {
    static EXPLAINED: std::sync::Once = std::sync::Once::new();
    EXPLAINED.call_once(|| eprintln!("TEENY_PLACEMENT=auto: running as `off`: {why}"));
}

/// Says, once per process, that `auto` left a unit's variant out because it couldn't be
/// compiled.
fn note_missing_variant_once(e: &anyhow::Error) {
    static NOTED: std::sync::Once = std::sync::Once::new();
    NOTED.call_once(|| {
        eprintln!(
            "TEENY_PLACEMENT=auto: leaving out variants that aren't in the kernel cache and \
             can't be compiled here, first: {e:#}"
        );
    });
}

/// The placements `auto` chose in this process, by plan id.
static PLACEMENTS: std::sync::Mutex<BTreeMap<String, &'static str>> =
    std::sync::Mutex::new(BTreeMap::new());

fn record_placement(id: String, how: &'static str) {
    PLACEMENTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id, how);
}

/// How this process places its models, for a benchmark's report: `off` or `sequential`
/// from `TEENY_PLACEMENT`, or under `auto` each graph's plan id (`0123abcd/rows=16`) and
/// what it ran as (`placed`, `sequential` or `off`), in order of id.
pub fn placement_report() -> String {
    match Placement::from_env() {
        Ok(Placement::Off) => "off".into(),
        Ok(Placement::Sequential) => "sequential".into(),
        Ok(Placement::Auto) => {
            let placements = PLACEMENTS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if placements.is_empty() {
                return "auto (nothing ran)".into();
            }
            let plans: Vec<String> = placements
                .iter()
                .map(|(id, how)| format!("{id} {how}"))
                .collect();
            format!("auto: {}", plans.join(", "))
        }
        Err(e) => format!("unknown ({e:#})"),
    }
}

/// `TEENY_TUNE_BUDGET`, in seconds; 60 when unset.
fn tune_budget() -> Result<Duration> {
    match std::env::var("TEENY_TUNE_BUDGET") {
        Ok(v) => Ok(Duration::from_secs_f64(v.trim().parse().with_context(
            || format!("TEENY_TUNE_BUDGET={v:?} is not a number of seconds"),
        )?)),
        Err(_) => Ok(Duration::from_secs(60)),
    }
}

/// What [`RuntimeModel::plan_heft`] and [`RuntimeModel::plan_auto`] place: the problem,
/// each task's cost per unit, the units' ids, and the launches not yet measured.
struct PlacementInputs {
    problem: crate::place::Problem,
    costs: Vec<Vec<Option<f64>>>,
    ids: Vec<UnitId>,
    missing: Vec<String>,
}

/// The kernel cache file a variant was loaded from, as a plan names it: on the CPU
/// backends the file's name. CUDA programs don't keep their path, so there it's the kernel
/// id and the backend, which every cache that compiled the kernel has.
fn program_binary<B: Backend>(kernel: &str, program: &SharedProgram<'_, B>) -> String {
    use teeny_core::device::program::Program as _;
    program
        .binary_name()
        .unwrap_or_else(|| format!("{kernel}-{}", B::NAME))
}

/// Whether the plan's binaries are all in the kernel cache: a file of that name in
/// `cache` on the CPU backends; always on CUDA, whose plans name kernels, not files.
pub fn plan_binary_present(cache: &std::path::Path, binary: &str) -> bool {
    cfg!(feature = "cuda") || cache.join(binary).exists()
}

/// Whether `name` matches `pattern`, where `*` matches any run of characters (none included)
/// and every other character itself.
pub(crate) fn glob_matches(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or("");
    let Some(mut rest) = name.strip_prefix(first) else {
        return false;
    };
    let mut parts: Vec<&str> = parts.collect();
    let Some(last) = parts.pop() else {
        // No `*`: the whole name must be the pattern.
        return rest.is_empty();
    };
    for part in parts {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

struct NodeOp<'a, B: Backend> {
    /// The forward kernel's id: a hash of its source, the same on every unit.
    kernel: Arc<str>,
    /// The forward kernel compiled for each unit, unit 0 first.
    variants: Vec<(UnitId, SharedProgram<'a, B>)>,
    /// The unit this node runs on: unit 0, unless a pin or an `auto` plan placed it.
    unit: UnitId,
    /// The unit `TEENY_PLACE` pinned the node to, or unit 0: what an `auto` plan can't move.
    pinned: UnitId,
    runtime_op: Arc<dyn RuntimeOp>,
    /// The forward kernel's arguments, as its entry point declares them: which point to
    /// integers, for the tuner's check ([`crate::tune::bench_slots`]).
    entry_args: Arc<[crate::tune::KernelArg]>,
    params: Vec<Buffer<'a, B, f32>>,
    param_shapes: Vec<Vec<usize>>,
    padded: Option<Padded<'a, B>>,
    /// The backward kernel, in a model compiled for training, when the op has one.
    #[cfg(feature = "training")]
    backward: Option<SharedProgram<'a, B>>,
    /// One gradient per parameter slot, in a model compiled for training.
    #[cfg(feature = "training")]
    grads: Vec<Buffer<'a, B, f32>>,
    /// AdamW's first and second moments per parameter slot, allocated by the first
    /// [`RuntimeModel::adamw_step`].
    #[cfg(feature = "training")]
    moments: Vec<(Buffer<'a, B, f32>, Buffer<'a, B, f32>)>,
}

impl<'a, B: Backend> NodeOp<'a, B> {
    /// The forward kernel for unit 0.
    fn program(&self) -> &SharedProgram<'a, B> {
        &self.variants[0].1
    }

    /// The unit this node runs on, and its forward kernel for it.
    fn placed(&self) -> (UnitId, &SharedProgram<'a, B>) {
        let program = self
            .variants
            .iter()
            .find(|(unit, _)| *unit == self.unit)
            .map_or(&self.variants[0].1, |(_, program)| program);
        (self.unit, program)
    }
}

/// A model on the compiled-in backend ([`crate::Backend`]). For another enabled backend,
/// name it: `BackendModel::<teeny_x86::backend::X86Explicit>::compile(...)`.
pub type RuntimeModel<'a> = BackendModel<'a, crate::Backend>;

/// A lowered graph compiled for, and loaded onto, backend `B`, with every buffer
/// pre-allocated for a fixed `batch_size`. Callers name it [`RuntimeModel`].
pub struct BackendModel<'a, B: Backend> {
    nodes: Vec<Node<'a, B>>,
    parents: Vec<Vec<usize>>,
    topo: Vec<usize>,
    names: HashMap<usize, String>,
    trace: bool,
    profile: bool,
    /// What the last run cost in activation buffers.
    buffers: BufferStats,
    /// Inputs this run passes in place ([`Feed::Borrow`], [`Feed::InPlace`]): input node to
    /// the caller's memory, which the kernels read instead of the node's buffer.
    borrowed: HashMap<usize, RawPtr>,
    /// See [`Self::copied_input_words`].
    copied_input_words: usize,
    /// The `Input` nodes declared as state ([`CompileOptions::states`]).
    states: BTreeSet<usize>,
    /// [`crate::state::kv_write`], where the model has state in a device's own memory.
    state_writer: Option<SharedProgram<'a, B>>,
    /// Activation buffers, kept from one run to the next: a model step is dozens of
    /// runs, and a pool per run allocated and freed every node's buffer every time.
    pool: BufferPool<'a, B>,
    /// The row count the model was compiled for, which sized every buffer.
    max_rows: usize,
    /// The row count runs use now; see [`Self::set_rows`].
    rows: usize,
    /// The graph and its mapping onto the DAG, to re-resolve shapes for a new row
    /// count ([`concrete_dag_shapes`]).
    graph: Graph,
    graph_to_dag: Vec<usize>,
    /// The `Input` nodes a run takes a feed for, in the order `run` takes them.
    feeds: Vec<usize>,
    /// `Input` nodes whose value ops read from a parameter slot (an imported model's
    /// weights), each with the `(node, slot)` pairs it fills. These take no feed;
    /// [`Self::load_operand_f32`] fills their slots.
    operands: BTreeMap<usize, Vec<(usize, usize)>>,
    /// Slots that hold an operand's value and have not been loaded yet. A run refuses
    /// to start while any remain, since the kernel would read zeros.
    unloaded: BTreeSet<(usize, usize)>,
    /// Unique to this model, so a [`Capture`] is only ever replayed by the model that
    /// recorded it: its kernels read this model's inputs and weights.
    id: u64,
    /// How forward runs issue their launches.
    /// [`Placement::Auto`]'s decision for each row count it has run at.
    auto: HashMap<usize, AutoState>,
    /// The pins it was compiled with, for its graph hash.
    pins: Pins,
    /// The variant policy it was compiled with, for its graph hash.
    policy: VariantPolicy,
    placement: Placement,
    /// The most words a schedule's arena may take.
    arena_cap_words: Option<usize>,
    /// The schedule [`Placement::Sequential`] replays, kept while runs ask for the same
    /// outputs at the same row count.
    schedule: Option<Capture<'a, B>>,
    /// Why this model can't run as a schedule, if it can't.
    schedule_refusal: Option<String>,
    /// Compiled in [`LoweringMode::Training`], with backward kernels and gradients.
    #[cfg(feature = "training")]
    training: bool,
    /// Every activation of the last run is still held: that run was
    /// [`Self::forward_train`], so [`Self::backward`] can read them.
    #[cfg(feature = "training")]
    kept: bool,
    /// AdamW steps taken, for its bias correction.
    #[cfg(feature = "training")]
    optim_step: u32,
    /// Where backward sums gradients and copies padded ones, made on first use.
    #[cfg(feature = "training")]
    train_stream: Option<Stream<'a, B>>,
}

/// Where each model's [`RuntimeModel::id`] comes from.
static NEXT_MODEL_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A loaded program, shared by every node, model and capture that runs it.
///
/// On the CPU backends a program is a library path and an entry point, so one is shared by
/// every thread and every core group. A CUDA program is a module of one context and stays on
/// its thread; it is in an `Arc` only so both backends have one type.
pub(crate) type SharedProgram<'a, B> = Arc<Program<'a, B, PackedKernel>>;

/// How many programs this process has loaded from disk.
static PROGRAM_LOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many programs this process has loaded from disk. On the CPU backends a program is
/// loaded once however many models, threads or devices run it, so compiling a second model
/// of the same kernels leaves this unchanged; on CUDA every model loads its own.
pub fn program_loads() -> u64 {
    PROGRAM_LOADS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The program at `path` for `target`, through the backend's [`Backend::shared_program`]:
/// loaded on its first use by any thread on the CPU backends, where a model built as one graph
/// per layer has the same kernels in every layer and loading them once per model cost 8 ms a
/// node (10 s for Inkling-2-Mini); afresh for each model on CUDA, whose modules die with
/// their device.
///
/// The program records `target`, which compiled it: a path is one target's artifact, so a
/// cached program's recorded target is the one asked for.
pub(crate) fn loaded_program<'a, B: Backend>(
    path: &str,
    target: &Target<B>,
) -> Result<SharedProgram<'a, B>> {
    let (program, loaded) = B::shared_program::<PackedKernel>(path, target)
        .with_context(|| format!("loading {path}"))?;
    if loaded {
        PROGRAM_LOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(program)
}

impl<'a, B: Backend> BackendModel<'a, B> {
    /// The unit node `node` runs on: unit 0 unless a pin placed it; `None` for a node that
    /// runs no kernel.
    pub fn node_unit(&self, node: usize) -> Option<UnitId> {
        Some(self.nodes.get(node)?.op.as_ref()?.unit)
    }

    /// The units node `node`'s forward kernel was compiled for, unit 0 first; `None` for a
    /// node that runs no kernel (an input).
    pub fn variant_units(&self, node: usize) -> Option<Vec<UnitId>> {
        let op = self.nodes.get(node)?.op.as_ref()?;
        Some(op.variants.iter().map(|(unit, _)| *unit).collect())
    }

    /// The memory domain the model's buffers are in, as limits name it (`host`, `cuda:0`).
    pub fn memory_domain(&self) -> &str {
        self.pool.memory.domain()
    }

    /// The bytes the model holds in its domain, counted against the domain's memory limit:
    /// its weights and inputs, and the activation buffers its runs have grown its pool to.
    /// Captures, schedules among them, count their own ([`Capture::memory_bytes`]).
    pub fn memory_bytes(&self) -> u64 {
        self.pool.memory.bytes()
    }

    /// Which DAG node each graph node lowered to, as the lowering reported it.
    pub fn graph_to_dag(&self) -> &[usize] {
        &self.graph_to_dag
    }

    /// Reserves, against `device`'s memory domain's limit in `limits`, the memory a model of
    /// `op_dag` allocates at load: its weights (and their gradients and moments, to train),
    /// its input buffers, and the staging rows of padded outputs. Fails before anything is
    /// allocated, naming the domain, the limit and the need, if they don't fit.
    #[allow(clippy::too_many_arguments)]
    fn reserve_load(
        device: &Device<'a, B>,
        op_dag: &teeny_core::utils::dag::Dag<Box<dyn teeny_core::model::ExecutableOp>>,
        topo: &[usize],
        parents: &[Vec<usize>],
        dag_shapes: &HashMap<usize, Vec<usize>>,
        states: &BTreeSet<usize>,
        batch_size: usize,
        mode: LoweringMode,
        limits: &MemoryLimits,
    ) -> Result<Reservation> {
        let domain = device
            .units()
            .ok()
            .and_then(|units| units.first().map(|u| u.domain))
            .unwrap_or(teeny_core::device::topology::MemoryDomain::Host);
        let domain = crate::memory::domain_name(B::NAME, domain);
        let mut memory = Reservation::new(&domain, limits.limit(&domain));
        let bytes = |elems: usize, dtype| buffer_words(elems, dtype) as u64 * 4;
        let (mut weights, mut inputs, mut staging) = (0u64, 0u64, 0u64);
        let mut shapes: Vec<Vec<usize>> = vec![Vec::new(); op_dag.len()];
        for &idx in topo {
            let op = op_dag.node(idx).value.as_ref();
            let raw = node_shape(op.output_shape(), dag_shapes.get(&idx), batch_size);
            let dtype = op.output_dtype();
            let Some(runtime_op) = op.runtime_op().filter(|_| !op.is_input()) else {
                if !states.contains(&idx) {
                    inputs += bytes(raw.iter().product(), dtype);
                }
                shapes[idx] = raw;
                continue;
            };
            let parent_shapes: Vec<&[usize]> =
                parents[idx].iter().map(|&p| shapes[p].as_slice()).collect();
            let out = runtime_op.compute_concrete_output_shape(&parent_shapes, &raw);
            for ps in runtime_op.param_shapes(&parent_shapes, &out) {
                weights += bytes(ps.iter().product(), dtype);
            }
            let natural = runtime_op.forward_output_row_elems(&out);
            let required = runtime_op.forward_output_row_stride(&out);
            if required > natural {
                let rows = out.iter().product::<usize>() / natural.max(1);
                staging += bytes(rows * required, dtype);
            }
            shapes[idx] = out;
        }
        // Training keeps a gradient and two AdamW moments per weight.
        let training = if matches!(mode, LoweringMode::Training) {
            3 * weights
        } else {
            0
        };
        memory
            .reserve(&[
                ("weights", weights),
                ("gradients and moments", training),
                ("inputs", inputs),
                ("padded outputs", staging),
            ])
            .with_context(|| format!("loading a model of {} nodes", op_dag.len()))?;
        Ok(memory)
    }

    /// Lowers `graph`, compiles every op's forward kernel for `target`, and allocates all
    /// parameter and activation buffers on `device` for `batch_size`.
    pub fn compile<'l, L: Lowering<'l> + ?Sized>(
        device: &Device<'a, B>,
        graph: &Graph,
        lowering: &L,
        mode: LoweringMode,
        target: &Target<B>,
        batch_size: usize,
        force: bool,
    ) -> Result<Self> {
        Self::compile_with(
            device,
            graph,
            lowering,
            mode,
            target,
            batch_size,
            force,
            &CompileOptions::from_env()?,
        )
    }

    /// As [`Self::compile`], with `options` in place of `TEENY_PLACE`: each op's forward
    /// kernel is compiled for unit 0 on `target`, with [`VariantPolicy::All`] for every
    /// other unit of `device` on its own target, and for the unit a pin places it on.
    /// Backward kernels are compiled for `target` only.
    ///
    /// Fails if a pin names a unit `device` doesn't have, listing the ones it has.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with<'l, L: Lowering<'l> + ?Sized>(
        device: &Device<'a, B>,
        graph: &Graph,
        lowering: &L,
        mode: LoweringMode,
        target: &Target<B>,
        batch_size: usize,
        force: bool,
        options: &CompileOptions,
    ) -> Result<Self> {
        teeny_core::device::Device::make_current(device)?;
        let needs_units = options.policy == VariantPolicy::All || !options.pins.is_empty();
        let (units, other_targets) = if needs_units {
            let units = teeny_core::device::Device::units(device)
                .context("listing the device's units to compile variants for")?;
            let targets: Vec<(UnitId, Target<B>)> = B::unit_targets(device)
                .context("listing the device's units to compile variants for")?
                .into_iter()
                .filter(|(unit, _)| *unit != UnitId::WHOLE_DEVICE)
                .collect();
            (units, targets)
        } else {
            (Vec::new(), Vec::new())
        };
        // Each pin's unit, checked now so a misspelt unit fails the load, not a run.
        let pin_units: HashMap<&str, UnitId> = options
            .pins
            .0
            .iter()
            .map(|(_, name)| {
                let unit = units.iter().find(|u| u.name == *name).ok_or_else(|| {
                    let known: Vec<&str> = units.iter().map(|u| u.name.as_str()).collect();
                    anyhow!(
                        "TEENY_PLACE pins nodes to unit `{name}`, which this device doesn't \
                         have; its units are {}",
                        known.join(", ")
                    )
                })?;
                Ok((name.as_str(), unit.id))
            })
            .collect::<Result<_>>()?;
        let target_for = |unit: UnitId| -> &Target<B> {
            other_targets
                .iter()
                .find(|(u, _)| *u == unit)
                .map_or(target, |(_, t)| t)
        };
        let policy_units: Vec<UnitId> = match options.policy {
            VariantPolicy::Single => vec![UnitId::WHOLE_DEVICE],
            VariantPolicy::All => std::iter::once(UnitId::WHOLE_DEVICE)
                .chain(other_targets.iter().map(|(unit, _)| *unit))
                .collect(),
        };
        let t_compile = Instant::now();
        let (op_dag, graph_to_dag) = lowering.lower_with_mapping(graph, mode)?;
        Self::profile_add("\0compile:lowering", t_compile.elapsed());
        let n = op_dag.len();
        let topo = op_dag.topological_sort();
        let parents: Vec<Vec<usize>> = (0..n).map(|i| op_dag.node(i).parents.clone()).collect();

        let mut names: HashMap<usize, String> = graph
            .names
            .iter()
            .filter_map(|(&graph_idx, name)| Some((*graph_to_dag.get(graph_idx)?, name.clone())))
            .collect();
        for (dag_idx, name) in lowering.extra_dag_names(graph, &graph_to_dag) {
            names.entry(dag_idx).or_insert(name);
        }

        let dag_shapes =
            concrete_dag_shapes(graph, &graph_to_dag, batch_size, &options.input_shapes);
        // `options.input_shapes`, by DAG index.
        let input_shapes: HashMap<usize, Vec<usize>> = options
            .input_shapes
            .iter()
            .filter_map(|(&g, shape)| Some((*graph_to_dag.get(g)?, shape.clone())))
            .collect();
        let states: BTreeSet<usize> = options
            .states
            .iter()
            .filter_map(|&g| graph_to_dag.get(g).copied())
            .collect();
        let memory = Self::reserve_load(
            device,
            &op_dag,
            &topo,
            &parents,
            &dag_shapes,
            &states,
            batch_size,
            mode,
            &options.memory,
        )?;
        let state_writer = if states.is_empty() || memory.domain() == "host" {
            None
        } else {
            let path = B::compile_kernel(&KvWrite::new(KV_WRITE_BLOCK), target, force, false)
                .context("compiling the kernel that writes state")?;
            Some(loaded_program::<B>(&path, target)?)
        };
        let mut shapes: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut nodes: Vec<Option<Node<'a, B>>> = (0..n).map(|_| None).collect();

        for &idx in &topo {
            let op = op_dag.node(idx).value.as_ref();
            let raw_output_shape = node_shape(op.output_shape(), dag_shapes.get(&idx), batch_size);
            let dtype = op.output_dtype();

            let Some(runtime_op) = op.runtime_op().filter(|_| !op.is_input()) else {
                let raw_output_shape = input_shapes.get(&idx).cloned().unwrap_or(raw_output_shape);
                let n_elems: usize = raw_output_shape.iter().product();
                let words = buffer_words(n_elems, dtype);
                // An input holds its buffer for the whole run: the feed is written
                // before the first launch and read whenever its consumers come up.
                let output = if states.contains(&idx) {
                    None
                } else {
                    Some(zeroed_buffer::<B>(device, n_elems, dtype)?)
                };
                shapes[idx] = raw_output_shape.clone();
                nodes[idx] = Some(Node {
                    op: None,
                    output_shape: raw_output_shape,
                    graph_shape: op.output_shape().clone(),
                    max_words: words,
                    output,
                    words,
                    // An input's buffer is its own, never from the pool.
                    capacity: words,
                    last_reader: None,
                    dtype,
                });
                continue;
            };

            let parent_shapes: Vec<&[usize]> =
                parents[idx].iter().map(|&p| shapes[p].as_slice()).collect();
            let output_shape =
                runtime_op.compute_concrete_output_shape(&parent_shapes, &raw_output_shape);

            ensure!(
                !op.forward_kernel_source().is_empty(),
                "no forward kernel source for op {}",
                op.name()
            );
            let name = names
                .get(&idx)
                .cloned()
                .unwrap_or_else(|| format!("#{idx}"));
            let placed_unit = options
                .pins
                .unit_for(&name)
                .map_or(UnitId::WHOLE_DEVICE, |unit| pin_units[unit]);
            let mut node_units = policy_units.clone();
            if !node_units.contains(&placed_unit) {
                node_units.push(placed_unit);
            }
            let kernel: Arc<str> = ExecKernel(op).id().into();
            let mut variants = Vec::with_capacity(node_units.len());
            for unit in node_units {
                let unit_target = target_for(unit);
                let t_lookup = Instant::now();
                let compiled = B::compile_kernel(&ExecKernel(op), unit_target, force, false)
                    .with_context(|| format!("compiling node {idx} ({}) for {unit}", op.name()));
                // Under `auto`, a variant only the policy asked for (not unit 0's, not a pin's)
                // may be missing: a package built from a board's plans keeps only the placed
                // variants, and a board has no compiler. The node runs where it has one.
                let path = match compiled {
                    Err(e)
                        if options.placement == Placement::Auto
                            && unit != UnitId::WHOLE_DEVICE
                            && unit != placed_unit =>
                    {
                        note_missing_variant_once(&e);
                        continue;
                    }
                    other => other?,
                };
                Self::profile_add("\0compile:lookup", t_lookup.elapsed());
                let t_program = Instant::now();
                variants.push((unit, loaded_program::<B>(&path, unit_target)?));
                Self::profile_add("\0compile:program", t_program.elapsed());
            }

            let param_shapes = runtime_op.param_shapes(&parent_shapes, &output_shape);
            runtime_op
                .check_shapes(&parent_shapes, &param_shapes, &output_shape)
                .with_context(|| format!("node {idx} ({})", op.name()))?;
            let mut params = Vec::with_capacity(param_shapes.len());
            for (pi, ps) in param_shapes.iter().enumerate() {
                let mut buf = zeroed_buffer::<B>(device, ps.iter().product(), dtype)?;
                if let Some(bytes) = runtime_op.param_init_data(pi) {
                    let words: Vec<f32> = bytes
                        .chunks(4)
                        .map(|c| {
                            let mut w = [0u8; 4];
                            w[..c.len()].copy_from_slice(c);
                            f32::from_ne_bytes(w)
                        })
                        .collect();
                    buf.to_device(&words)?;
                }
                params.push(buf);
            }

            let n_elems: usize = output_shape.iter().product();
            let words = buffer_words(n_elems, dtype);

            let natural_stride = runtime_op.forward_output_row_elems(&output_shape);
            let required_stride = runtime_op.forward_output_row_stride(&output_shape);
            let padded = if required_stride > natural_stride {
                let n_rows = n_elems / natural_stride.max(1);
                Some(Padded {
                    buf: zeroed_buffer::<B>(device, n_rows * required_stride, dtype)?,
                    natural_stride,
                    required_stride,
                    n_rows,
                })
            } else {
                None
            };

            #[cfg(feature = "training")]
            let (backward, grads) = if matches!(mode, LoweringMode::Training) {
                let backward = if op.backward_kernel_source().is_empty() {
                    None
                } else {
                    let path =
                        B::compile_kernel(&crate::ExecBackwardKernel(op), target, force, false)
                            .with_context(|| {
                                format!("compiling node {idx}'s backward ({})", op.name())
                            })?;
                    Some(loaded_program::<B>(&path, target)?)
                };
                let grads = param_shapes
                    .iter()
                    .map(|ps| zeroed_buffer::<B>(device, ps.iter().product(), dtype))
                    .collect::<Result<Vec<_>>>()?;
                (backward, grads)
            } else {
                (None, Vec::new())
            };

            shapes[idx] = output_shape.clone();
            nodes[idx] = Some(Node {
                op: Some(NodeOp {
                    kernel,
                    variants,
                    unit: placed_unit,
                    pinned: placed_unit,
                    runtime_op,
                    entry_args: crate::tune::entry_args(
                        op.forward_kernel_source(),
                        op.forward_kernel_entry_point(),
                    )
                    .into(),
                    params,
                    param_shapes,
                    padded,
                    #[cfg(feature = "training")]
                    backward,
                    #[cfg(feature = "training")]
                    grads,
                    #[cfg(feature = "training")]
                    moments: Vec::new(),
                }),
                output_shape,
                graph_shape: op.output_shape().clone(),
                max_words: words,
                output: None,
                words,
                // Set when the pool hands this node a buffer.
                capacity: 0,
                last_reader: None,
                dtype,
            });
        }

        // When each node is read for the last time, so a buffer can go back in the pool
        // as soon as nothing needs it. A node nobody reads keeps its buffer, which is
        // what makes a terminal output readable after the run.
        let mut nodes: Vec<Node<'a, B>> = nodes
            .into_iter()
            .map(|n| n.expect("every node visited"))
            .collect();
        for (step, &idx) in topo.iter().enumerate() {
            for &parent in &parents[idx] {
                nodes[parent].last_reader = Some(step);
            }
        }

        let bindings = lowering.param_bindings(graph, &graph_to_dag, mode);
        let (operands, mut unloaded) =
            bind_operands::<B>(&bindings, &graph_to_dag, &parents, &nodes, &names)?;
        // An operand whose value the lowering knows (a constant) is loaded here.
        for b in &bindings {
            let Some(value) = &b.value else { continue };
            let slot_dtype = nodes[b.node].dtype;
            ensure!(
                value.dtype == slot_dtype,
                "node {} reads a {:?} constant (graph node {}) into a {slot_dtype:?} \
                 parameter slot",
                b.node,
                value.dtype,
                b.operand
            );
            let Some(op) = nodes[b.node].op.as_mut() else {
                continue;
            };
            let words: Vec<f32> = value
                .bytes
                .chunks(4)
                .map(|c| {
                    let mut w = [0u8; 4];
                    w[..c.len()].copy_from_slice(c);
                    f32::from_le_bytes(w)
                })
                .collect();
            op.params[b.param].to_device(&words)?;
            unloaded.remove(&(b.node, b.param));
        }
        // An operand's buffer is never read: its consumers read their slots.
        for &idx in operands.keys() {
            nodes[idx].output = None;
        }
        let feeds: Vec<usize> = topo
            .iter()
            .copied()
            .filter(|&idx| nodes[idx].op.is_none() && !operands.contains_key(&idx))
            .collect();

        let schedule_refusal = nodes.iter().enumerate().find_map(|(idx, node)| {
            let op = node.op.as_ref()?;
            let name = names
                .get(&idx)
                .cloned()
                .unwrap_or_else(|| format!("#{idx}"));
            if !op.runtime_op.per_step_slots().is_empty() && !op.runtime_op.static_launch_shape() {
                return Some(format!(
                    "node {idx} ({name}) reads a value at launch that its grid or output \
                     shape depends on (an unpinned width), so a schedule can't fix them"
                ));
            }
            // The CPU backends run pinned nodes in a lane per unit; a recording backend
            // has only unit 0.
            (captures::<B>() && op.unit != UnitId::WHOLE_DEVICE).then(|| {
                format!(
                    "node {idx} ({name}) is pinned to {}, and a schedule on this backend runs \
                     every node on unit 0",
                    op.unit
                )
            })
        });
        if options.placement == Placement::Sequential
            && let Some(why) = &schedule_refusal
        {
            eprintln!("TEENY_PLACEMENT=sequential: running as `off`: {why}");
        }
        Ok(Self {
            nodes,
            parents,
            topo,
            names,
            // Set at load so a run can be profiled without rebuilding the caller.
            trace: std::env::var_os("TEENY_RUNTIME_TRACE").is_some(),
            profile: std::env::var_os("TEENY_RUNTIME_PROFILE").is_some(),
            buffers: BufferStats::default(),
            borrowed: HashMap::new(),
            copied_input_words: 0,
            states,
            state_writer,
            pool: BufferPool {
                memory,
                ..BufferPool::default()
            },
            max_rows: batch_size,
            rows: batch_size,
            graph: {
                Self::profile_add("\0compile:total", t_compile.elapsed());
                graph.clone()
            },
            graph_to_dag,
            feeds,
            operands,
            unloaded,
            id: NEXT_MODEL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            placement: options.placement,
            auto: HashMap::new(),
            pins: options.pins.clone(),
            policy: options.policy,
            arena_cap_words: options.arena_cap_words,
            schedule: None,
            schedule_refusal,
            #[cfg(feature = "training")]
            training: matches!(mode, LoweringMode::Training),
            #[cfg(feature = "training")]
            kept: false,
            #[cfg(feature = "training")]
            optim_step: 0,
            #[cfg(feature = "training")]
            train_stream: None,
        })
    }

    /// The `Input` nodes `run` takes a feed for, in the order it takes them.
    ///
    /// An imported model's weights are not among them: they are
    /// [`Self::operand_inputs`], loaded once with [`Self::load_operand_f32`].
    pub fn feed_nodes(&self) -> &[usize] {
        &self.feeds
    }

    /// [`Self::feed_nodes`]' names, or `#index` for an unnamed one.
    pub fn feed_names(&self) -> Vec<String> {
        self.feeds
            .iter()
            .map(|&idx| self.display_name(idx))
            .collect()
    }

    /// The `Input` nodes whose values ops read from parameter slots, such as an ONNX
    /// model's initializers. They take no feed; load each with
    /// [`Self::load_operand_f32`] before the first run.
    pub fn operand_inputs(&self) -> impl Iterator<Item = usize> + '_ {
        self.operands.keys().copied()
    }

    /// Loads `data` as the value of operand input `input_idx`, into every parameter
    /// slot that reads it.
    pub fn load_operand_f32(&mut self, input_idx: usize, data: &[f32]) -> Result<()> {
        let slots = self.operands.get(&input_idx).cloned().ok_or_else(|| {
            let name = self.display_name(input_idx);
            if self.feeds.contains(&input_idx) {
                anyhow!(
                    "node {input_idx} ({name}) is read as an activation, so it is fed to \
                     `run`, not loaded as an operand"
                )
            } else {
                anyhow!("node {input_idx} ({name}) is not an operand input")
            }
        })?;
        for (node, param) in slots {
            self.load_param_f32(node, param, data).with_context(|| {
                format!(
                    "loading operand {input_idx} ({})",
                    self.display_name(input_idx)
                )
            })?;
        }
        Ok(())
    }

    /// Node `idx`'s name, or `#idx` when it has none.
    fn display_name(&self, idx: usize) -> String {
        self.node_name(idx)
            .map_or_else(|| format!("#{idx}"), str::to_string)
    }

    /// Every node's name (or index) and current concrete shape, in run order, for
    /// comparing how two builds of a graph resolve.
    pub fn node_shapes(&self) -> Vec<(String, Vec<usize>)> {
        self.topo
            .iter()
            .map(|&i| {
                let name = self
                    .node_name(i)
                    .map_or_else(|| format!("#{i}"), str::to_string);
                (name, self.nodes[i].output_shape.clone())
            })
            .collect()
    }

    /// The row count the model was compiled for: the most [`Self::set_rows`] accepts.
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// The row count runs use now.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Makes later runs use `rows` rows, from 1 up to [`Self::max_rows`]: every
    /// dimension the graph left unknown takes `rows` instead of the compiled count.
    ///
    /// Nothing is allocated. Buffers were sized for the compiled count, and each node
    /// now asks the pool for what `rows` needs, so one compiled model, with one copy
    /// of its weights, serves any row count up to the one it was built for. Inputs are
    /// fed, and outputs read, at the new shapes.
    ///
    /// Fails, leaving the row count as it was, if `rows` is out of range, or if an op
    /// would change its parameters' shapes or writes a padded output, since neither
    /// can follow a new row count.
    pub fn set_rows(&mut self, rows: usize) -> Result<()> {
        self.set_rows_with(rows, &BTreeMap::new())
    }

    /// [`Self::set_rows`], with `inputs` giving `Input` nodes' concrete shapes at `rows`, by
    /// graph index, as [`CompileOptions::input_shapes`] gave them at the compiled row count.
    /// An input it doesn't name takes its graph shape.
    pub fn set_rows_with(
        &mut self,
        rows: usize,
        inputs: &BTreeMap<usize, Vec<usize>>,
    ) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "rows {rows} is outside 1..={} this model was compiled for",
            self.max_rows
        );
        if rows == self.rows {
            return Ok(());
        }
        let given = inputs;
        let inputs: HashMap<usize, &Vec<usize>> = inputs
            .iter()
            .filter_map(|(&g, shape)| Some((*self.graph_to_dag.get(g)?, shape)))
            .collect();
        // Resolve every node first, and commit only if all of them can follow.
        let dag_shapes = concrete_dag_shapes(&self.graph, &self.graph_to_dag, rows, given);
        let mut shapes: Vec<Vec<usize>> = vec![Vec::new(); self.nodes.len()];
        let mut words: Vec<usize> = vec![0; self.nodes.len()];
        for &idx in &self.topo {
            let node = &self.nodes[idx];
            let raw = node_shape(&node.graph_shape, dag_shapes.get(&idx), rows);
            let shape = match &node.op {
                None => inputs.get(&idx).map_or(raw, |s| (*s).clone()),
                Some(op) => {
                    let parent_shapes: Vec<&[usize]> = self.parents[idx]
                        .iter()
                        .map(|&p| shapes[p].as_slice())
                        .collect();
                    let shape = op
                        .runtime_op
                        .compute_concrete_output_shape(&parent_shapes, &raw);
                    ensure!(
                        op.runtime_op.param_shapes(&parent_shapes, &shape) == op.param_shapes,
                        "node {idx}'s parameters change shape with the row count, so it \
                         cannot run at {rows} rows"
                    );
                    op.runtime_op
                        .check_shapes(&parent_shapes, &op.param_shapes, &shape)
                        .with_context(|| format!("node {idx} at {rows} rows"))?;
                    ensure!(
                        op.padded.is_none(),
                        "node {idx} writes a padded output, which is sized for {} rows",
                        self.max_rows
                    );
                    shape
                }
            };
            let w = buffer_words(shape.iter().product(), node.dtype);
            ensure!(
                w <= node.max_words,
                "node {idx} needs {w} words at {rows} rows, more than the {} it was \
                 allocated",
                node.max_words
            );
            shapes[idx] = shape;
            words[idx] = w;
        }
        for &idx in &self.topo {
            self.nodes[idx].output_shape = std::mem::take(&mut shapes[idx]);
            self.nodes[idx].words = words[idx];
        }
        self.rows = rows;
        // The activations a forward_train kept are at the old shapes.
        #[cfg(feature = "training")]
        {
            self.kept = false;
        }
        Ok(())
    }

    /// What the last run cost in activation buffers.
    ///
    /// Zero before the first run. The weights and the model's own inputs are not
    /// counted: they are allocated once and held, where an activation's buffer is
    /// returned to the pool as soon as nothing reads it again.
    pub fn buffer_stats(&self) -> BufferStats {
        self.buffers
    }

    /// The 4-byte words of input the last run copied into the model's buffers: none for an
    /// input its kernels read in place ([`Feed::Borrow`], [`Feed::InPlace`]).
    pub fn copied_input_words(&self) -> usize {
        self.copied_input_words
    }

    /// What a run would cost in activation buffers, without running or allocating.
    ///
    /// Walks the same order `run` does and makes the same pool decisions, counting
    /// words instead of asking the device for them. That makes it an exact answer to
    /// "would this model's activations fit", which is otherwise only learnable by
    /// trying: the peak depends on the pool matching sizes exactly, not just on the
    /// graph's liveness.
    pub fn planned_buffer_stats(&self, outputs: &[usize]) -> BufferStats {
        let pinned: BTreeSet<usize> = outputs.iter().copied().collect();
        // Free capacities and how many of each, mirroring the pool's best fit.
        let mut free: BTreeMap<usize, usize> = BTreeMap::new();
        let mut held: Vec<Option<usize>> = vec![None; self.nodes.len()];
        let mut stats = BufferStats::default();
        let mut live_words = 0usize;

        for (step, &idx) in self.topo.iter().enumerate() {
            if self.nodes[idx].op.is_some() {
                let words = self.nodes[idx].words.max(1);
                stats.acquired += 1;
                let fit = free
                    .range(words..=words.saturating_mul(WASTE_FACTOR))
                    .find(|(_, n)| **n > 0)
                    .map(|(&capacity, _)| capacity);
                let capacity = match fit {
                    Some(capacity) => {
                        *free.get_mut(&capacity).expect("just found") -= 1;
                        stats.reused += 1;
                        capacity
                    }
                    None => {
                        stats.allocated_words += words;
                        words
                    }
                };
                live_words += capacity;
                stats.peak_words = stats.peak_words.max(live_words);
                held[idx] = Some(capacity);
            }
            for &parent in &self.parents[idx] {
                if self.nodes[parent].op.is_some()
                    && self.nodes[parent].last_reader == Some(step)
                    && !pinned.contains(&parent)
                    && let Some(capacity) = held[parent].take()
                {
                    live_words = live_words.saturating_sub(capacity);
                    *free.entry(capacity).or_insert(0) += 1;
                }
            }
        }
        stats
    }

    /// Prints each node's launch time to stderr as it runs -- useful under `qemu-riscv64`,
    /// where a single forward pass can take minutes.
    pub fn set_trace(&mut self, trace: bool) {
        self.trace = trace;
    }

    /// Every named parameter slot as `(safetensors key, node_idx, param_idx)`, keyed
    /// `<node name>.<slot name>`. A node with no name (ONNX node names are optional) is
    /// keyed by its index, as `#7.weight`.
    pub fn param_info_named(&self) -> impl Iterator<Item = (String, usize, usize)> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .flat_map(move |(node_idx, node)| {
                let entries: Vec<(String, usize, usize)> =
                    match (&node.op, self.display_name(node_idx)) {
                        (Some(op), node_name) => {
                            let slots = op.runtime_op.param_names();
                            (0..op.param_shapes.len())
                                .filter_map(|pi| {
                                    let slot = slots.get(pi).copied().unwrap_or("");
                                    (!slot.is_empty())
                                        .then(|| (format!("{node_name}.{slot}"), node_idx, pi))
                                })
                                .collect()
                        }
                        _ => Vec::new(),
                    };
                entries
            })
    }

    /// Every parameter slot with a slot name, as `(slot name, node_idx, param_idx)`,
    /// whether or not its node has a name. [`Self::param_info_named`] lists only named
    /// nodes, which an imported model need not have (ONNX node names are optional).
    pub fn param_slots(&self) -> impl Iterator<Item = (&'static str, usize, usize)> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .flat_map(move |(node_idx, node)| {
                let entries: Vec<(&'static str, usize, usize)> = match &node.op {
                    Some(op) => {
                        let slots = op.runtime_op.param_names();
                        (0..op.param_shapes.len())
                            .filter_map(|pi| {
                                let slot = slots.get(pi).copied().unwrap_or("");
                                (!slot.is_empty()).then_some((slot, node_idx, pi))
                            })
                            .collect()
                    }
                    None => Vec::new(),
                };
                entries
            })
    }

    /// The shape the op declared for parameter slot `param_idx` of node `node_idx`,
    /// which is what [`Self::load_param_f32`] checks a slot's data against.
    /// The bytes node `idx`'s weights take in its buffers: 0 for a node without any, or
    /// an `Input`.
    pub fn node_param_bytes(&self, idx: usize) -> u64 {
        self.nodes
            .get(idx)
            .and_then(|n| n.op.as_ref())
            .map_or(0, |op| {
                op.param_shapes
                    .iter()
                    .map(|ps| buffer_words(ps.iter().product(), self.nodes[idx].dtype) as u64 * 4)
                    .sum()
            })
    }

    /// The bytes of node `idx`'s output at the compiled row count, as f32 words: what a copy
    /// of it to another memory domain moves.
    pub fn node_out_bytes(&self, idx: usize) -> u64 {
        self.nodes.get(idx).map_or(0, |n| {
            (n.output_shape.iter().product::<usize>() * std::mem::size_of::<f32>()) as u64
        })
    }

    pub fn param_shape(&self, node_idx: usize, param_idx: usize) -> Option<&[usize]> {
        self.nodes
            .get(node_idx)?
            .op
            .as_ref()?
            .param_shapes
            .get(param_idx)
            .map(Vec::as_slice)
    }

    /// Uploads `data` into parameter slot `param_idx` of node `node_idx`.
    pub fn load_param_f32(
        &mut self,
        node_idx: usize,
        param_idx: usize,
        data: &[f32],
    ) -> Result<()> {
        let op = self.nodes[node_idx]
            .op
            .as_mut()
            .ok_or_else(|| anyhow!("node {node_idx} is an Input placeholder"))?;
        let n_elems: usize = op
            .param_shapes
            .get(param_idx)
            .ok_or_else(|| anyhow!("node {node_idx} has no param at index {param_idx}"))?
            .iter()
            .product();
        ensure!(
            data.len() == n_elems,
            "node {node_idx} param {param_idx}: expected {n_elems} values, got {}",
            data.len()
        );
        op.params[param_idx].to_device(data)?;
        self.unloaded.remove(&(node_idx, param_idx));
        Ok(())
    }

    /// Parameter slot `param_idx` of node `node_idx`, as it is now: as loaded, or as
    /// training has left it.
    pub fn read_param_f32(&self, node_idx: usize, param_idx: usize) -> Result<Vec<f32>> {
        let node = self
            .nodes
            .get(node_idx)
            .ok_or_else(|| anyhow!("node {node_idx} is not in this model"))?;
        let op = node
            .op
            .as_ref()
            .ok_or_else(|| anyhow!("node {node_idx} is an Input placeholder"))?;
        let (param, shape) = op
            .params
            .get(param_idx)
            .zip(op.param_shapes.get(param_idx))
            .ok_or_else(|| {
                anyhow!(
                    "node {node_idx} has {} parameter slot(s), not {}",
                    op.params.len(),
                    param_idx + 1
                )
            })?;
        read_words::<B>(param, data_words(shape.iter().product(), node.dtype))
    }

    /// A parameter's storage as writable host memory, when the backend keeps
    /// buffers in host memory ([`crate::host_slice`]): a loader can then fill
    /// it in place, from any thread, instead of handing values to
    /// [`Self::load_param_f32`].
    pub fn param_host_slice(
        &mut self,
        node_idx: usize,
        param_idx: usize,
    ) -> Result<Option<&mut [f32]>> {
        let op = self.nodes[node_idx]
            .op
            .as_mut()
            .ok_or_else(|| anyhow!("node {node_idx} is an Input placeholder"))?;
        let buf = op
            .params
            .get_mut(param_idx)
            .ok_or_else(|| anyhow!("node {node_idx} has no param at index {param_idx}"))?;
        let slice = buf.host_slice();
        // The caller fills the slot through the slice.
        if slice.is_some() {
            self.unloaded.remove(&(node_idx, param_idx));
        }
        Ok(slice)
    }

    /// The recorded dotted name of node `idx`, if any.
    pub fn node_name(&self, idx: usize) -> Option<&str> {
        self.names.get(&idx).map(String::as_str)
    }

    /// Number of DAG nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the model has no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Node `idx`'s concrete output shape.
    pub fn output_shape(&self, idx: usize) -> &[usize] {
        &self.nodes[idx].output_shape
    }

    /// Terminal (no-consumer) node indices, sorted by output element count (largest last).
    pub fn terminal_node_indices_sorted_by_size(&self) -> Vec<usize> {
        let mut has_child = vec![false; self.nodes.len()];
        for ps in &self.parents {
            for &p in ps {
                has_child[p] = true;
            }
        }
        let mut terminals: Vec<usize> = (0..self.nodes.len()).filter(|&i| !has_child[i]).collect();
        terminals.sort_by_key(|&i| self.nodes[i].output_shape.iter().product::<usize>());
        terminals
    }

    /// Node `idx`'s buffer, or an error saying it has been reused.
    ///
    /// A buffer goes back in the pool once the last node that reads it has run, so an
    /// intermediate is readable only while something still needs it. Anything asked for
    /// through `run`'s `outputs` is kept, which is what makes a terminal readable
    /// afterwards.
    fn buffer(&self, idx: usize) -> Result<&Buffer<'a, B, f32>> {
        self.nodes[idx].output.as_ref().ok_or_else(|| {
            anyhow!(
                "node {idx} ({}) holds no buffer: it was either released once nothing \
                 read it again or never run. Ask for it in `run`'s outputs to keep it",
                self.node_name(idx).unwrap_or("unnamed")
            )
        })
    }

    /// Copies node `idx`'s most recent output back to the host (assumes an `f32` output).
    pub fn read_output_f32(&self, idx: usize) -> Result<Vec<f32>> {
        let node = &self.nodes[idx];
        // The buffer's own size in words, which is one per element only for a 4-byte
        // dtype: a bool output of `n` elements holds `n / 4` words and an I64 one `2n`,
        // so reading `n` would overrun the first and truncate the second.
        let n: usize = node.output_shape.iter().product();
        read_words::<B>(self.buffer(idx)?, data_words(n, node.dtype))
    }

    /// Node `idx`'s most recent output, where it is in device memory.
    fn device_value(&self, idx: usize) -> Result<DeviceValue> {
        let node = &self.nodes[idx];
        let n: usize = node.output_shape.iter().product();
        Ok(DeviceValue {
            ptr: ptr::<B>(self.buffer(idx)?),
            words: data_words(n, node.dtype),
        })
    }

    /// Reads a node's output as raw bytes.
    ///
    /// This is how to read a tensor that is not four bytes wide. Buffers are allocated
    /// in `f32` words whatever the dtype, so [`Self::read_output_f32`] lines up with
    /// the elements only when they happen to be that wide: for a bool output, one byte
    /// per element, it would ask for four times the buffer's size and fail.
    pub fn read_output_bytes(&self, idx: usize) -> Result<Vec<u8>> {
        let node = &self.nodes[idx];
        let n: usize = node.output_shape.iter().product();
        let bytes = n * dtype_bytes(node.dtype);
        let mut words = vec![0.0f32; bytes.div_ceil(4).max(1)];
        self.buffer(idx)?.to_host(&mut words)?;
        let mut out: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        out.truncate(bytes);
        Ok(out)
    }

    /// Accumulates time per node name across every model in the process, for
    /// `TEENY_RUNTIME_PROFILE=<file>`: no per-launch output, so it measures what it
    /// times. Written to the file whenever a model is dropped, so the last write holds
    /// the whole run.
    fn profile_add(name: &str, elapsed: std::time::Duration) {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static PROFILE: OnceLock<Mutex<HashMap<String, (u64, std::time::Duration)>>> =
            OnceLock::new();
        let mut map = PROFILE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if name == "\0dump" {
            if let Some(path) = std::env::var_os("TEENY_RUNTIME_PROFILE") {
                let mut rows: Vec<_> = map.iter().collect();
                rows.sort_by_key(|r| std::cmp::Reverse(r.1.1));
                let text: String = rows
                    .iter()
                    .map(|(k, (n, d))| format!("{:.3}\t{}\t{}\n", d.as_secs_f64() * 1e3, n, k))
                    .collect();
                let _ = std::fs::write(path, text);
            }
            return;
        }
        let e = map.entry(name.to_string()).or_default();
        e.0 += 1;
        e.1 += elapsed;
    }

    /// [`Self::run`] with each feed given by its node's name, in any order.
    ///
    /// Every feed in [`Self::feed_names`] must be given exactly once; an unknown or
    /// missing name is an error that lists the expected ones.
    pub fn run_named(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[(&str, &[f32])],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        teeny_core::device::Device::make_current(device)?;
        let names = self.feed_names();
        let mut ordered: Vec<Option<&[f32]>> = vec![None; names.len()];
        for &(name, data) in inputs {
            let i = names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| anyhow!("no feed is named '{name}'; the feeds are {names:?}"))?;
            ensure!(ordered[i].is_none(), "feed '{name}' was given twice");
            ordered[i] = Some(data);
        }
        let missing: Vec<&String> = names
            .iter()
            .zip(&ordered)
            .filter_map(|(n, d)| d.is_none().then_some(n))
            .collect();
        ensure!(missing.is_empty(), "no value given for feed(s) {missing:?}");
        let feeds: Vec<Feed<'_>> = ordered.into_iter().flatten().map(Feed::Copy).collect();
        self.run_feeds(device, &feeds, outputs)
    }

    /// [`Self::run_feeds`] with every input copied.
    pub fn run(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[&[f32]],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let feeds: Vec<Feed<'_>> = inputs.iter().map(|d| Feed::Copy(d)).collect();
        self.run_feeds(device, &feeds, outputs)
    }

    /// Runs one forward pass. `inputs` are matched to [`Self::feed_nodes`], in that
    /// order ([`Self::run_named`] takes them by name); returns the outputs of the nodes
    /// in `outputs`, in that order.
    ///
    /// Fails before launching anything if the feeds are the wrong number or size, or
    /// if a slot that holds an operand's value was never loaded.
    ///
    /// A [`Feed::Borrow`] input is read by the kernels where it is, for this run only,
    /// when the backend's kernels can read host memory ([`crate::HOST_MEMORY`]);
    /// elsewhere it is copied like a [`Feed::Copy`]. A [`Feed::InPlace`] input is read where
    /// it is on every backend. An input that is also in `outputs` is copied either way.
    ///
    /// With [`Placement::Sequential`] the run replays a schedule laid out once for these
    /// `outputs` at this row count, recorded as a CUDA graph on CUDA.
    pub fn run_feeds(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        self.run_feeds_values(device, inputs, outputs, &[])?
            .into_iter()
            .map(Value::into_host)
            .collect()
    }

    /// [`Self::run_feeds`], leaving output `i` in device memory where `on_device[i]`, for
    /// another model of the backend to take as a [`Feed::device`] rather than reading it
    /// back: [`Value::Device`]. The rest are read back, [`Value::Host`]. A backend whose
    /// kernels read host memory ([`crate::HOST_MEMORY`]) reads every output back.
    pub fn run_feeds_values(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        on_device: &[bool],
    ) -> Result<Vec<Value>> {
        teeny_core::device::Device::make_current(device)?;
        let on_device = if B::HOST_MEMORY { &[] } else { on_device };
        if self.placement == Placement::Sequential && self.schedule_refusal.is_none() {
            return self.run_scheduled(device, inputs, outputs, on_device);
        }
        if self.placement == Placement::Auto {
            return self.run_auto(device, inputs, outputs, on_device);
        }
        self.run_inner_values(device, inputs, outputs, on_device, false)
    }

    /// `words` zeroed words of state in `device`'s memory, the device this model runs on,
    /// under the model's memory limit. Any model on the device can use it, and it outlives
    /// this one.
    pub fn alloc_state(&self, device: &Device<'a, B>, words: usize) -> Result<StateBuffer<'a>> {
        teeny_core::device::Device::make_current(device)?;
        StateBuffer::on_device::<B>(device, words, self.pool.memory.child())
    }

    /// [`Self::run_feeds`], then writes the run's new rows into the state each of `updates`
    /// names, from row `row` on. The rows stay on the device where the state is there, and
    /// are read back where it is in host memory.
    ///
    /// The state may be fed to the same run ([`Feed::State`]): every kernel has finished
    /// when the rows are written. Fails before running if the rows don't fit.
    pub fn run_updating(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        updates: &[StateUpdate<'_>],
        row: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut at = Vec::with_capacity(updates.len());
        let mut all = outputs.to_vec();
        let mut on_device = vec![false; outputs.len()];
        for update in updates {
            at.push(self.check_update(update, row)?);
            for (node, into) in update.rows.into_iter().zip(update.into) {
                all.push(node);
                on_device.push(!into.is_host());
            }
        }
        let mut values = self.run_feeds_values(device, inputs, &all, &on_device)?;
        let rows = values.split_off(outputs.len());
        for ((update, rows), at) in updates.iter().zip(rows.chunks(2)).zip(at) {
            self.write_state(device, update.into, [&rows[0], &rows[1]], at)?;
        }
        values.into_iter().map(Value::into_host).collect()
    }

    /// The word `update` starts writing at for row `row`, or why it can't be written.
    fn check_update(&self, update: &StateUpdate<'_>, row: usize) -> Result<usize> {
        let [k, v] = update.rows;
        for node in [k, v] {
            let n = self
                .nodes
                .get(node)
                .with_context(|| format!("state update: {node} isn't a node of this model"))?;
            ensure!(
                dtype_bytes(n.dtype) == 4,
                "state update: node {node} ({}) is {:?}, and state holds 4-byte elements",
                self.display_name(node),
                n.dtype
            );
        }
        let shape = &self.nodes[k].output_shape;
        ensure!(
            *shape == self.nodes[v].output_shape,
            "state update: nodes {k} and {v} have different shapes, {shape:?} and {:?}",
            self.nodes[v].output_shape
        );
        let at = row * shape.iter().skip(1).product::<usize>();
        for into in update.into {
            into.check_range(at, shape.iter().product())
                .with_context(|| format!("state update: node {k}'s rows at row {row}"))?;
            ensure!(
                into.is_host()
                    || (into.domain() == self.memory_domain() && self.state_writer.is_some()),
                "state update: the state is on {} and the model on {}, with {} state declared \
                 (CompileOptions::states)",
                into.domain(),
                self.memory_domain(),
                if self.state_writer.is_some() {
                    "its"
                } else {
                    "no"
                }
            );
        }
        ensure!(
            update.into[0].is_host() == update.into[1].is_host(),
            "state update: one buffer is in host memory and the other isn't"
        );
        Ok(at)
    }

    /// Writes the two values `rows` into the state buffers `into`, from word `at` on. Rows
    /// in host memory for state on the device are uploaded first.
    pub(crate) fn write_state(
        &self,
        device: &Device<'a, B>,
        into: [&StateBuffer<'_>; 2],
        rows: [&Value; 2],
        at: usize,
    ) -> Result<()> {
        if into[0].is_host() {
            for (into, rows) in into.into_iter().zip(rows) {
                match rows {
                    Value::Host(data) => into.write(at, data)?,
                    Value::Device(_) => bail!("the rows of state in host memory weren't read back"),
                }
            }
            return Ok(());
        }
        let program = self
            .state_writer
            .as_ref()
            .context("the model has no kernel to write state with")?;
        let started = Instant::now();
        // Holds an uploaded value until the kernel has read it.
        let mut uploads: Vec<Buffer<'a, B, f32>> = Vec::new();
        let mut on_device = |value: &Value| -> Result<DeviceValue> {
            match value {
                Value::Device(value) => Ok(*value),
                Value::Host(data) => {
                    let mut buffer = device.buffer::<f32>(data.len().max(1))?;
                    buffer.to_device(data)?;
                    let value = DeviceValue::of(&buffer, data.len());
                    uploads.push(buffer);
                    Ok(value)
                }
            }
        };
        let [k, v] = [on_device(rows[0])?, on_device(rows[1])?];
        ensure!(
            k.words == v.words,
            "a state update's rows are {} and {} words",
            k.words,
            v.words
        );
        let blocks = u32::try_from(k.words.div_ceil(KV_WRITE_BLOCK as usize))?;
        if blocks == 0 {
            return Ok(());
        }
        let into = into.map(StateBuffer::raw);
        let mut args = PackedArgs::default();
        pack_kv_write([k.ptr, v.ptr], into, at, k.words, &mut args)?;
        let cfg = program.launch_config([blocks, 1, 1]);
        device
            .launch(program, &cfg, args)
            .context("writing a step's rows into its state")?;
        if self.profile {
            Self::profile_add("(run) state writes", started.elapsed());
        }
        Ok(())
    }

    /// [`Self::run_feeds`] for [`Placement::Auto`]: decides this row count's placement the
    /// first time ([`Self::resolve_auto`]), puts the nodes on its units, and runs.
    fn run_auto(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        on_device: &[bool],
    ) -> Result<Vec<Value>> {
        if !self.auto.contains_key(&self.rows) {
            let state = self.resolve_auto(device);
            if let AutoState::Off(why) = &state {
                explain_auto_once(why);
            }
            let id = self
                .plan_id(device)
                .unwrap_or_else(|_| format!("rows={}", self.rows));
            record_placement(
                id,
                match &state {
                    AutoState::Placed(_) => "placed",
                    AutoState::Sequential => "sequential",
                    AutoState::Off(_) => "off",
                },
            );
            self.auto.insert(self.rows, state);
        }
        let units: Option<Vec<(usize, UnitId)>> = match &self.auto[&self.rows] {
            AutoState::Placed(units) => Some(units.clone()),
            AutoState::Sequential => Some(Vec::new()),
            AutoState::Off(_) => None,
        };
        let Some(units) = units else {
            return self.run_inner_values(device, inputs, outputs, on_device, false);
        };
        let mut changed = false;
        for &idx in &self.topo {
            let planned = units.iter().find(|(n, _)| *n == idx).map(|(_, u)| *u);
            if let Some(op) = self.nodes[idx].op.as_mut() {
                // A pin wins over the plan, and a node neither places runs on unit 0.
                let want = if op.pinned != UnitId::WHOLE_DEVICE {
                    op.pinned
                } else {
                    planned.unwrap_or(UnitId::WHOLE_DEVICE)
                };
                if op.unit != want {
                    op.unit = want;
                    changed = true;
                }
            }
        }
        if changed {
            self.schedule = None;
        }
        if self.schedule_refusal.is_some() {
            return self.run_inner_values(device, inputs, outputs, on_device, false);
        }
        self.run_scheduled(device, inputs, outputs, on_device)
    }

    /// The placement [`Placement::Auto`] runs this row count with: the plan for this graph
    /// and row count if one was written and its binaries are in the kernel cache; else,
    /// tuning what the Tune DB lacks and placing, inside `TEENY_TUNE_BUDGET`, what
    /// [`crate::place::keep_gate`] decided; else `off`, and why.
    fn resolve_auto(&mut self, device: &Device<'a, B>) -> AutoState {
        match self.resolve_auto_inner(device) {
            Ok(state) => state,
            Err(e) => AutoState::Off(format!("{e:#}")),
        }
    }

    /// This graph's plan id at its row count: the graph hash's first eight digits and the
    /// bucket, as `0123abcd/rows=16`.
    fn plan_id(&self, device: &Device<'a, B>) -> Result<String> {
        use teeny_core::device::Device as _;
        let units: Vec<String> = device.units()?.into_iter().map(|u| u.name).collect();
        let hash = self.graph_identity(&units).hash();
        Ok(format!("{}/rows={}", &hash[..8.min(hash.len())], self.rows))
    }

    fn resolve_auto_inner(&mut self, device: &Device<'a, B>) -> Result<AutoState> {
        use crate::place::{Decision, Plan, PlanBody};
        use teeny_core::device::Device as _;
        let started = Instant::now();
        let budget = tune_budget()?;
        let cache = crate::tune::cache_dir();
        let infos = device.units()?;
        let units: Vec<String> = infos.iter().map(|u| u.name.clone()).collect();
        let id_of = |name: &str| infos.iter().find(|u| u.name == name).map(|u| u.id);
        let bucket = format!("rows={}", self.rows);
        let graph = self.graph_identity(&units).hash();
        let to_state = |plan: &Plan| -> Result<AutoState> {
            plan.check_binaries(|b| plan_binary_present(&cache, b))?;
            Ok(match &plan.body {
                PlanBody::Sequential => AutoState::Sequential,
                PlanBody::Placed { nodes, .. } => AutoState::Placed(
                    nodes
                        .iter()
                        .map(|n| {
                            let unit = id_of(&n.unit).with_context(|| {
                                format!(
                                    "the plan places node {} on `{}`, not a unit here",
                                    n.node, n.unit
                                )
                            })?;
                            Ok((n.node, unit))
                        })
                        .collect::<Result<_>>()?,
                ),
            })
        };
        if let Some(plan) = Plan::read(&cache, &graph, &bucket)? {
            return to_state(&plan);
        }
        if units.len() < 2 {
            bail!("the device has one unit, so there's nothing to place");
        }
        let fingerprint = crate::tune::Fingerprint::of_device::<B>(device)?;
        let mut db = crate::tune::TuneDb::open(&cache, &fingerprint)?;
        AUTO_TUNES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tuned = self.tune_into_until(
            device,
            &mut db,
            &mut crate::tune::Rng::new(0x7e11_7e11),
            &crate::tune::TuneOptions::default(),
            Some(started + budget),
        )?;
        if tuned.stopped {
            bail!(
                "TEENY_TUNE_BUDGET ({budget:?}) ran out tuning {bucket}; the Tune DB keeps the \
                 {} launches measured, and the next load continues",
                tuned.written
            );
        }
        let keep = crate::place::KeepOptions {
            budget: budget.saturating_sub(started.elapsed()),
            ..Default::default()
        };
        let (decision, _) = self.plan_auto(device, &db, &bucket, &cache, &keep, 20_000.0)?;
        match &decision {
            Decision::NoPlan(why) => bail!("{why}"),
            _ => match Plan::read(&cache, &graph, &bucket)? {
                Some(plan) => to_state(&plan),
                None => bail!("the plan for {bucket} wasn't written"),
            },
        }
    }

    /// [`Self::run_feeds`] for [`Placement::Sequential`]: lays out the schedule if the one
    /// held is for other outputs or another row count, then replays it.
    fn run_scheduled(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        on_device: &[bool],
    ) -> Result<Vec<Value>> {
        let fits = |s: &Capture<'a, B>| s.outputs == outputs && s.rows == self.rows;
        let schedule = match self.schedule.take() {
            Some(schedule) if fits(&schedule) => schedule,
            _ => {
                self.check_runnable(inputs)?;
                self.capture(device, outputs)
                    .context("laying out the sequential schedule")?
            }
        };
        let result = self.run_captured_feeds_values(device, &schedule, inputs, on_device);
        self.buffers = schedule.buffer_stats();
        self.schedule = Some(schedule);
        result
    }

    /// How forward runs issue their launches.
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// Sets how forward runs issue their launches, dropping any schedule held.
    pub fn set_placement(&mut self, placement: Placement) {
        self.placement = placement;
        self.schedule = None;
    }

    /// Why this model runs as [`Placement::Off`] even when asked for a schedule: an op whose
    /// arguments change between steps, or a pinned node. `None` when it can run as one.
    pub fn schedule_refusal(&self) -> Option<&str> {
        self.schedule_refusal.as_deref()
    }

    /// The units the held schedule runs on at once, unit 0's lane first, and when each of
    /// its launches ran in the last replay ([`Capture::units`], [`Capture::unit_timings`]).
    /// `None` before a [`Placement::Sequential`] run.
    pub fn schedule_units(&self) -> Option<(Vec<UnitId>, Vec<UnitTiming>)> {
        let schedule = self.schedule.as_ref()?;
        Some((schedule.units(), schedule.unit_timings()))
    }

    /// Inputs a tuner can time node `node`'s kernel on, a vector per input slot
    /// (activation inputs, then parameters), each at least as many words as the slot
    /// holds: a parameter's init data where its op has some, else drawn as its op asks
    /// ([`crate::tune::bench_slots`]). Fails naming the op and the kernel argument when a
    /// slot feeding a pointer to integers would get random floats ([`Self::index_args`]);
    /// `None` for a node without a kernel.
    pub fn bench_inputs(
        &self,
        node: usize,
        rng: &mut crate::tune::Rng,
    ) -> Option<Result<Vec<Vec<f32>>>> {
        let op = self.nodes.get(node)?.op.as_ref()?;
        let n_inputs = self.parents[node].len();
        let mut words: Vec<usize> = self.parents[node]
            .iter()
            .map(|&p| self.nodes[p].words.max(1))
            .collect();
        words.extend(op.param_shapes.iter().map(|s| s.iter().product::<usize>()));
        let name = format!("node {node} ({})", self.display_name(node));
        Some(crate::tune::bench_slots(
            op.runtime_op.as_ref(),
            &name,
            n_inputs,
            &words,
            &self.index_args(node),
            rng,
        ))
    }

    /// The input slots of node `node` (activation inputs, then parameters) that feed a
    /// kernel argument pointing to integers. Found by packing each launch's arguments with
    /// a marker address per slot and lining them up with the arguments the kernel's entry
    /// point declares. A launch whose packed arguments don't line up with the declared
    /// ones (a count that differs) is skipped.
    pub fn index_args(&self, node: usize) -> Vec<crate::tune::IndexArg> {
        let Some(op) = self.nodes.get(node).and_then(|n| n.op.as_ref()) else {
            return Vec::new();
        };
        if !op.entry_args.iter().any(|a| a.reads_integers()) {
            return Vec::new();
        }
        // Slot `s`'s marker is `(s + 1) << 40`, so an address a little past it (an offset
        // into the slot) still names it; the output's lies past every slot's.
        const SHIFT: u32 = 40;
        let n_inputs = self.parents[node].len();
        let n_slots = n_inputs + op.param_shapes.len();
        let marker = |slot: usize| ((slot + 1) << SHIFT) as RawPtr;
        let inputs: Vec<RawPtr> = (0..n_inputs).map(marker).collect();
        let params: Vec<RawPtr> = (n_inputs..n_slots).map(marker).collect();
        let output = marker(n_slots + 1);
        let mut found: Vec<crate::tune::IndexArg> = Vec::new();
        for launch in self.node_launches_with(node, &inputs, &params, output) {
            if launch.args.0.len() != op.entry_args.len() {
                continue;
            }
            for (arg, packed) in op.entry_args.iter().zip(&launch.args.0) {
                let (Arg::Ptr(ptr), Some(pointee)) = (packed, &arg.pointee) else {
                    continue;
                };
                if !arg.reads_integers() {
                    continue;
                }
                let Some(slot) = ((*ptr as usize) >> SHIFT).checked_sub(1) else {
                    continue;
                };
                if slot < n_slots && !found.iter().any(|f| f.slot == slot) {
                    found.push(crate::tune::IndexArg {
                        slot,
                        arg: arg.name.clone(),
                        pointee: pointee.clone(),
                    });
                }
            }
        }
        found
    }

    /// Times every variant of node `node`'s kernel on its unit, launch by launch, on random
    /// inputs ([`Self::bench_inputs`]), and checks each against the reference unit's
    /// output ([`crate::tune::TuneOptions::reference`], else the node's first variant).
    ///
    /// The inputs are allocated and filled once, and every unit's variant reads the same
    /// buffers: a weight-sized operand isn't copied per unit. On the CPU backends the caches
    /// are flushed before each timed launch ([`crate::tune::flush_caches`]), so weights come
    /// from memory as in a decode step. Each launch is `launch_on` then `synchronize`, the
    /// other units idle. A variant whose output disagrees with the reference's is returned
    /// invalid, naming the kernel, the unit and the worst error.
    pub fn tune_node(
        &self,
        device: &Device<'a, B>,
        node: usize,
        rng: &mut crate::tune::Rng,
        options: &crate::tune::TuneOptions,
    ) -> Result<Vec<crate::tune::Measured>> {
        teeny_core::device::Device::make_current(device)?;
        use crate::tune::{Measured, Verdict, compare, time_runs};
        let Some(op) = self.nodes.get(node).and_then(|n| n.op.as_ref()) else {
            bail!("node {node} has no kernel to tune");
        };
        let slots = match self.bench_inputs(node, rng) {
            Some(slots) => slots?,
            None => bail!("node {node} has no kernel to tune"),
        };
        let mut buffers: Vec<Buffer<'a, B, f32>> = Vec::with_capacity(slots.len());
        for values in &slots {
            let mut buffer = device.buffer::<f32>(values.len().max(1))?;
            buffer.to_device(values)?;
            buffers.push(buffer);
        }
        crate::tune::count_bench_words(slots.iter().map(Vec::len).sum());
        let n_inputs = self.parents[node].len();
        let inputs: Vec<RawPtr> = buffers[..n_inputs].iter().map(ptr::<B>).collect();
        let params: Vec<RawPtr> = buffers[n_inputs..].iter().map(ptr::<B>).collect();
        let out_words = match &op.padded {
            Some(p) => p.n_rows * p.required_stride,
            None => self.nodes[node].words.max(1),
        };
        let mut output = device.buffer::<f32>(out_words)?;
        let out_ptr = ptr::<B>(&output);
        let launches = self.node_launches_with(node, &inputs, &params, out_ptr);
        let keys: Vec<crate::tune::KernelKey> = self
            .kernel_keys()
            .nodes
            .into_iter()
            .find(|(n, _)| *n == node)
            .map(|(_, k)| k)
            .unwrap_or_default();
        let name = format!("node {node} ({})", self.display_name(node));
        let zeros = vec![0.0f32; out_words];

        // Each unit's output from one run, from a zeroed buffer, every launch in order.
        let mut outputs: Vec<(UnitId, Result<Vec<f32>>)> = Vec::new();
        for (unit, program) in &op.variants {
            let mut run = || -> Result<Vec<f32>> {
                output.to_device(&zeros)?;
                for launch in &launches {
                    let cfg = program.launch_config(launch.grid);
                    let event = device.launch_on(*unit, program, &cfg, launch.args.clone(), &[])?;
                    device.synchronize(&event)?;
                }
                let mut got = vec![0.0f32; out_words];
                output.to_host(&mut got)?;
                Ok(got)
            };
            outputs.push((*unit, run()));
        }
        let reference = options
            .reference
            .filter(|r| op.variants.iter().any(|(u, _)| u == r))
            .unwrap_or(op.variants[0].0);
        let exact = matches!(
            self.nodes[node].dtype,
            DtypeRepr::Bool
                | DtypeRepr::I8
                | DtypeRepr::I16
                | DtypeRepr::I32
                | DtypeRepr::I64
                | DtypeRepr::U8
                | DtypeRepr::U16
                | DtypeRepr::U32
        );
        let want = match outputs.iter().find(|(u, _)| *u == reference) {
            Some((_, Ok(want))) => want.clone(),
            Some((_, Err(e))) => {
                bail!("{name}: the reference variant on {reference} failed: {e:#}")
            }
            None => bail!("{name}: no variant for the reference unit {reference}"),
        };

        let mut measured = Vec::new();
        for ((unit, program), (_, got)) in op.variants.iter().zip(outputs) {
            let verdict = match got {
                Err(e) => Verdict::Invalid(format!("{name} failed on {unit}: {e:#}")),
                Ok(mut got) if *unit != reference => {
                    if options.corrupt == Some(*unit)
                        && let Some(first) = got.first_mut()
                    {
                        *first += 1.0;
                    }
                    match compare(&got, &want, exact) {
                        Ok(()) => Verdict::Valid,
                        Err(worst) => Verdict::Invalid(format!(
                            "{name}'s kernel {} on {unit} disagrees with {reference}: {worst}",
                            op.kernel
                        )),
                    }
                }
                Ok(_) => Verdict::Valid,
            };
            for (launch, key) in launches.iter().zip(&keys) {
                let timing = match &verdict {
                    Verdict::Valid => Some(time_runs(options, || {
                        if !captures::<B>() {
                            crate::tune::flush_caches();
                        }
                        let cfg = program.launch_config(launch.grid);
                        let started = Instant::now();
                        let event =
                            device.launch_on(*unit, program, &cfg, launch.args.clone(), &[])?;
                        device.synchronize(&event)?;
                        Ok(started.elapsed())
                    })?),
                    Verdict::Invalid(_) => None,
                };
                measured.push(Measured {
                    node,
                    unit: *unit,
                    key: key.clone(),
                    timing,
                    verdict: verdict.clone(),
                });
            }
        }
        drop(buffers);
        Ok(measured)
    }

    /// Tunes every node whose launch keys aren't all in `db` on every one of its units,
    /// appending each node's lines as it finishes ([`crate::tune::TuneDb`]), at the
    /// model's current row count. A key already measured, by an earlier tune or by an
    /// earlier node of this one (a repeated layer), isn't timed again.
    pub fn tune_into(
        &self,
        device: &Device<'a, B>,
        db: &mut crate::tune::TuneDb,
        rng: &mut crate::tune::Rng,
        options: &crate::tune::TuneOptions,
    ) -> Result<crate::tune::TuneReport> {
        self.tune_into_until(device, db, rng, options, None)
    }

    /// [`Self::tune_into`], stopping before a node once `deadline` has passed
    /// ([`crate::tune::TuneReport::stopped`]); the lines written so far stay.
    pub fn tune_into_until(
        &self,
        device: &Device<'a, B>,
        db: &mut crate::tune::TuneDb,
        rng: &mut crate::tune::Rng,
        options: &crate::tune::TuneOptions,
        deadline: Option<Instant>,
    ) -> Result<crate::tune::TuneReport> {
        teeny_core::device::Device::make_current(device)?;
        use teeny_core::device::Device as _;
        let names: std::collections::HashMap<UnitId, String> = device
            .units()?
            .into_iter()
            .map(|u| (u.id, u.name))
            .collect();
        let name = |unit: UnitId| {
            names
                .get(&unit)
                .cloned()
                .unwrap_or_else(|| format!("unit{}", unit.0))
        };
        let mut report = crate::tune::TuneReport::default();
        for (node, keys) in self.kernel_keys().nodes {
            let units = self.variant_units(node).unwrap_or_default();
            let known = units.iter().all(|&unit| {
                let unit = name(unit);
                keys.iter().all(|key| db.get(&unit, key).is_some())
            });
            if known {
                report.skipped += 1;
                continue;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                report.stopped = true;
                break;
            }
            let measured = self.tune_node(device, node, rng, options)?;
            let records: Vec<crate::tune::Record> = measured
                .iter()
                .map(|m| crate::tune::Record::of(m, &name(m.unit)))
                .collect();
            db.append(&records)?;
            report.tuned += 1;
            report.written += records.len();
        }
        Ok(report)
    }

    /// What a plan for this model, at its row count, on `units` (by name, unit 0 first) is
    /// filed under ([`crate::place::GraphIdentity`]): every node's kernel id, shapes and
    /// inputs, the units, the pins and the variant policy.
    pub fn graph_identity(&self, units: &[String]) -> crate::place::GraphIdentity {
        let nodes = (0..self.nodes.len())
            .map(|idx| {
                let kernel = self.nodes[idx]
                    .op
                    .as_ref()
                    .map_or_else(String::new, |op| op.kernel.to_string());
                let mut shapes: Vec<Vec<usize>> = self.parents[idx]
                    .iter()
                    .map(|&p| self.nodes[p].output_shape.clone())
                    .collect();
                shapes.push(self.nodes[idx].output_shape.clone());
                (kernel, shapes, self.parents[idx].clone())
            })
            .collect();
        crate::place::GraphIdentity {
            nodes,
            units: units.to_vec(),
            pins: self.pins.0.clone(),
            policy: format!("{:?}", self.policy),
            memory: self
                .pool
                .memory
                .limit()
                .map(|bytes| (self.memory_domain().to_string(), bytes))
                .into_iter()
                .collect(),
        }
    }

    /// The HEFT problem for this model on `device`'s units: tasks in run order, and each
    /// task's cost on each unit from `db` (`None` where it has no variant, or its variant
    /// isn't measured or valid there). Also every (node, unit) with a variant whose launch
    /// keys `db` hasn't measured at all, by name.
    fn placement_inputs(
        &self,
        device: &Device<'a, B>,
        db: &crate::tune::TuneDb,
        cross_unit_ns: f64,
    ) -> Result<PlacementInputs> {
        use crate::place::{Constraint, Problem, Task};
        use teeny_core::device::Device as _;
        let infos = device.units()?;
        let units: Vec<String> = infos.iter().map(|u| u.name.clone()).collect();
        let ids: Vec<UnitId> = infos.iter().map(|u| u.id).collect();
        let keys: HashMap<usize, Vec<crate::tune::KernelKey>> =
            self.kernel_keys().nodes.into_iter().collect();
        // Tasks in run order, so every task follows its inputs.
        let position: HashMap<usize, usize> = self
            .topo
            .iter()
            .enumerate()
            .map(|(t, &idx)| (idx, t))
            .collect();
        let mut missing = Vec::new();
        let mut costs = Vec::with_capacity(self.topo.len());
        let mut tasks = Vec::with_capacity(self.topo.len());
        for &idx in &self.topo {
            let name = format!("node {idx} ({})", self.display_name(idx));
            let node_keys = keys.get(&idx).cloned().unwrap_or_default();
            let constraint = match &self.nodes[idx].op {
                None => Constraint::Owner,
                Some(_) => match self
                    .pins
                    .unit_for(self.names.get(&idx).map_or("", String::as_str))
                {
                    Some(unit) => Constraint::Pinned(unit.to_string()),
                    None => Constraint::Free,
                },
            };
            let row: Vec<Option<f64>> = (0..units.len())
                .map(|u| {
                    let op = self.nodes[idx].op.as_ref()?;
                    op.variants
                        .iter()
                        .any(|(unit, _)| *unit == ids[u])
                        .then_some(())?;
                    if node_keys.iter().any(|k| db.get(&units[u], k).is_none()) {
                        missing.push(format!("{name} on {}", units[u]));
                    }
                    crate::place::node_cost(db, &units[u], &node_keys)
                })
                .collect();
            costs.push(row);
            tasks.push(Task {
                name,
                keys: node_keys,
                preds: self.parents[idx]
                    .iter()
                    .filter_map(|p| position.get(p).copied())
                    .collect(),
                constraint,
                out_bytes: (self.nodes[idx].output_shape.iter().product::<usize>()
                    * std::mem::size_of::<f32>()) as u64,
                param_bytes: self.nodes[idx].op.as_ref().map_or(0, |op| {
                    op.param_shapes
                        .iter()
                        .map(|ps| {
                            buffer_words(ps.iter().product(), self.nodes[idx].dtype) as u64 * 4
                        })
                        .sum()
                }),
            });
        }
        Ok(PlacementInputs {
            problem: Problem {
                units,
                tasks,
                cross_unit_ns,
                // One device's units share its memory.
                domains: Vec::new(),
                link: crate::place::Link::default(),
                links: Vec::new(),
                // The weights are loaded already, and every unit shares them.
                domain_limits: Vec::new(),
            },
            costs,
            ids,
            missing,
        })
    }

    /// The placed nodes of `placed`, each with the binary its unit's variant runs.
    fn placed_nodes(
        &self,
        inputs: &PlacementInputs,
        placed: &crate::place::Placed,
    ) -> Vec<crate::place::PlacedNode> {
        self.topo
            .iter()
            .enumerate()
            .filter_map(|(t, &idx)| {
                let op = self.nodes[idx].op.as_ref()?;
                let unit = placed.unit[t];
                let (_, program) = op.variants.iter().find(|(u, _)| *u == inputs.ids[unit])?;
                Some(crate::place::PlacedNode {
                    node: idx,
                    unit: inputs.problem.units[unit].clone(),
                    binary: program_binary::<B>(&op.kernel, program),
                })
            })
            .collect()
    }

    /// Places this model's nodes on `device`'s units with HEFT
    /// ([`crate::place::heft`]), each node's cost on a unit the sum of its launches' medians
    /// in `db`, and where it has no variant, none. A pinned node stays on its pin's unit,
    /// and a node without a kernel on unit 0, which owns the buffers. Returns the placement
    /// and its plan, filed under `bucket`.
    ///
    /// Fails, naming the node, when one has no measured, valid variant on any unit it may
    /// run on: tune it first ([`Self::tune_into`]).
    pub fn plan_heft(
        &self,
        device: &Device<'a, B>,
        db: &crate::tune::TuneDb,
        bucket: &str,
        cross_unit_ns: f64,
    ) -> Result<(crate::place::Placed, crate::place::Plan)> {
        teeny_core::device::Device::make_current(device)?;
        let inputs = self.placement_inputs(device, db, cross_unit_ns)?;
        let placed = crate::place::heft(&inputs.problem, |t, u| inputs.costs[t][u])?;
        let plan = crate::place::Plan {
            format: crate::tune::PLAN_FORMAT,
            graph: self.graph_identity(&inputs.problem.units).hash(),
            bucket: bucket.to_string(),
            units: inputs.problem.units.clone(),
            body: crate::place::PlanBody::Placed {
                nodes: self.placed_nodes(&inputs, &placed),
                expected_ns: placed.makespan() as u64,
            },
        };
        Ok((placed, plan))
    }

    /// Places this model with HEFT and corrects for contention
    /// ([`crate::place::keep_gate`]), measuring each round's step, and the sequential step
    /// on unit 0, on zeroed inputs (a legal token id, and a legal float). Writes the plan
    /// the decision calls for under `cache` (`plans/<graph-hash>-<bucket>.json`), and
    /// returns the decision and the plan's path.
    ///
    /// No plan is written when the budget runs out or a key `db` hasn't measured is
    /// needed ([`crate::place::Decision::NoPlan`] says which); `db` keeps what it has.
    /// The model's units and placement are as they were afterwards.
    pub fn plan_auto(
        &mut self,
        device: &Device<'a, B>,
        db: &crate::tune::TuneDb,
        bucket: &str,
        cache: &std::path::Path,
        keep: &crate::place::KeepOptions,
        cross_unit_ns: f64,
    ) -> Result<(crate::place::Decision, Option<std::path::PathBuf>)> {
        teeny_core::device::Device::make_current(device)?;
        use crate::place::Decision;
        let started = Instant::now();
        let inputs = self.placement_inputs(device, db, cross_unit_ns)?;
        if let Some(first) = inputs.missing.first() {
            let why = format!(
                "{} launches the Tune DB hasn't measured, {first} first",
                inputs.missing.len()
            );
            return Ok((Decision::NoPlan(why), None));
        }
        let saved: Vec<(usize, UnitId)> = self
            .topo
            .iter()
            .filter_map(|&idx| Some((idx, self.nodes[idx].op.as_ref()?.unit)))
            .collect();
        let placement = self.placement;
        let zeros: Vec<Vec<f32>> = self
            .feeds
            .iter()
            .map(|&idx| {
                let node = &self.nodes[idx];
                let elems: usize = node.output_shape.iter().product();
                vec![0.0f32; (elems * dtype_bytes(node.dtype)).div_ceil(4)]
            })
            .collect();
        let outputs: Vec<usize> = (0..self.nodes.len())
            .filter(|&idx| !self.parents.iter().any(|ps| ps.contains(&idx)))
            .collect();
        let topo = self.topo.clone();
        let ids = inputs.ids.clone();
        let timing = crate::tune::TuneOptions {
            warmup: 1,
            min_runs: 5,
            max_runs: 21,
            budget: keep.budget / 8,
            ..Default::default()
        };
        let decision = {
            let model = std::cell::RefCell::new(&mut *self);
            let mut measure =
                |placed: Option<&crate::place::Placed>| -> Result<crate::tune::Timing> {
                    let mut model = model.borrow_mut();
                    for (t, &idx) in topo.iter().enumerate() {
                        if let Some(op) = model.nodes[idx].op.as_mut() {
                            op.unit = match placed {
                                Some(p) => ids[p.unit[t]],
                                None => UnitId::WHOLE_DEVICE,
                            };
                        }
                    }
                    model.set_placement(Placement::Sequential);
                    let feeds: Vec<Feed<'_>> = zeros.iter().map(|z| Feed::Copy(z)).collect();
                    crate::tune::time_runs(&timing, || {
                        let at = Instant::now();
                        model.run_feeds(device, &feeds, &outputs)?;
                        Ok(at.elapsed())
                    })
                };
            crate::place::keep_gate(
                &inputs.problem,
                &inputs.costs,
                keep,
                &|| started.elapsed(),
                &mut measure,
            )
        };
        for (idx, unit) in saved {
            if let Some(op) = self.nodes[idx].op.as_mut() {
                op.unit = unit;
            }
        }
        self.set_placement(placement);
        let decision = decision?;
        let graph = self.graph_identity(&inputs.problem.units).hash();
        let plan = decision.plan(&graph, bucket, &inputs.problem.units, |placed| {
            self.placed_nodes(&inputs, placed)
        });
        let path = match plan {
            Some(plan) => Some(plan.write(cache)?),
            None => None,
        };
        Ok((decision, path))
    }

    /// Every forward launch of this model at its current row count, as
    /// [`crate::tune::KernelKey`]s, node by node in the order a run launches them.
    /// Arguments that change from step to step aren't part of a key, so a key is the same
    /// at every past length; identical layers give identical keys.
    pub fn kernel_keys(&self) -> crate::tune::KernelKeys {
        let null: RawPtr = core::ptr::null_mut();
        let nodes = self
            .topo
            .iter()
            .filter_map(|&idx| {
                let op = self.nodes[idx].op.as_ref()?;
                let mut shapes: Vec<Vec<usize>> = self.parents[idx]
                    .iter()
                    .map(|&p| self.nodes[p].output_shape.clone())
                    .collect();
                shapes.push(self.nodes[idx].output_shape.clone());
                let nulls = vec![null; self.parents[idx].len()];
                let keys = self
                    .node_launches(idx, &nulls, null)
                    .into_iter()
                    .map(|launch| crate::tune::KernelKey {
                        kernel: op.kernel.to_string(),
                        launch: launch.index,
                        shapes: shapes.clone(),
                        grid: launch.grid,
                    })
                    .collect();
                Some((idx, keys))
            })
            .collect();
        crate::tune::KernelKeys { nodes }
    }

    /// [`Self::run_feeds`], holding every op's output afterwards when `keep_all`, as
    /// [`Self::backward`] needs.
    #[cfg(feature = "training")]
    fn run_inner(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        keep_all: bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.run_inner_values(device, inputs, outputs, &[], keep_all)?
            .into_iter()
            .map(Value::into_host)
            .collect()
    }

    /// Takes a run's `inputs`: notes where each one the kernels can read in place is, if
    /// `in_place`, and copies the rest into the model's input buffers. An input in `outputs`
    /// is copied, since it is read back from its buffer.
    ///
    /// State ([`CompileOptions::states`]) fed some other way than in place gets a buffer the
    /// first time, and is read from there: a schedule laid out before had none to name.
    fn take_feeds(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        in_place: bool,
    ) -> Result<()> {
        self.borrowed.clear();
        self.copied_input_words = 0;
        for (&idx, feed) in self.feeds.iter().zip(inputs) {
            let at = match *feed {
                Feed::Borrow(data) if B::HOST_MEMORY => Some(data.as_ptr() as RawPtr),
                Feed::InPlace(DeviceFeed(value)) => Some(value.ptr),
                Feed::State(state) if state.readable_by::<B>(self.memory_domain()) => {
                    Some(state.raw())
                }
                Feed::State(state) => {
                    ensure!(
                        state.is_host(),
                        "input {idx} ({}) is fed state on {}, and the model runs on {}",
                        self.display_name(idx),
                        state.domain(),
                        self.memory_domain()
                    );
                    None
                }
                _ => None,
            };
            match at {
                Some(at) if in_place && !outputs.contains(&idx) => {
                    self.borrowed.insert(idx, at);
                }
                _ => {
                    let is_state = self.states.contains(&idx);
                    let words = self.nodes[idx].max_words;
                    if is_state && self.nodes[idx].output.is_none() {
                        self.pool.memory.reserve(&[("inputs", words as u64 * 4)])?;
                        self.nodes[idx].output = Some(zeroed_words::<B>(device, words)?);
                    }
                    let buffer = self.nodes[idx]
                        .output
                        .as_mut()
                        .ok_or_else(|| anyhow!("input node {idx} holds no buffer"))?;
                    copy_feed::<B>(buffer, *feed)?;
                    self.copied_input_words += feed.words();
                    if is_state {
                        let at = ptr::<B>(buffer);
                        self.borrowed.insert(idx, at);
                    }
                }
            }
        }
        Ok(())
    }

    /// [`Self::run_inner`], leaving output `i` in device memory where `on_device[i]`.
    fn run_inner_values(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        on_device: &[bool],
        keep_all: bool,
    ) -> Result<Vec<Value>> {
        let out = self.run_nodes(device, inputs, outputs, on_device, keep_all);
        // The caller's memory is its own again.
        self.borrowed.clear();
        out
    }

    /// [`Self::run_inner_values`], leaving [`Self::borrowed`] filled.
    fn run_nodes(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
        on_device: &[bool],
        keep_all: bool,
    ) -> Result<Vec<Value>> {
        let run_started = Instant::now();
        self.check_runnable(inputs)?;
        // A backward pass reads the inputs again later, from the model's own buffers.
        self.take_feeds(device, inputs, outputs, !keep_all)?;

        if self.trace {
            eprintln!("inputs uploaded: {:.2?}", run_started.elapsed());
        }
        if self.profile {
            Self::profile_add("(run) inputs", run_started.elapsed());
        }
        // Anything the caller asks for is kept, whatever reads it; everything else goes
        // back in the pool once the last node that reads it has run.
        let pinned: BTreeSet<usize> = if keep_all {
            (0..self.nodes.len()).collect()
        } else {
            outputs.iter().copied().collect()
        };
        #[cfg(feature = "training")]
        {
            self.kept = keep_all;
        }
        #[cfg(not(feature = "training"))]
        let _ = keep_all;
        let mut pool = std::mem::take(&mut self.pool);
        pool.begin_run();
        // What the last run kept for its caller goes back first: its outputs were read
        // when it returned, and this run hands out buffers afresh.
        for idx in 0..self.nodes.len() {
            if self.nodes[idx].op.is_some()
                && let Some(buffer) = self.nodes[idx].output.take()
            {
                let capacity = self.nodes[idx].capacity;
                pool.release(capacity, buffer);
            }
        }

        let total = self.topo.len();
        for step in 0..total {
            let idx = self.topo[step];
            let started = Instant::now();
            if self.nodes[idx].op.is_some() {
                let words = self.nodes[idx].words;
                let (buffer, capacity) = pool.acquire(device, words)?;
                self.nodes[idx].output = Some(buffer);
                self.nodes[idx].capacity = capacity;
            }
            let Some(tight) = self.launch_node(device, idx)? else {
                continue;
            };
            if let Some(tight) = tight {
                let buffer = self.nodes[idx]
                    .output
                    .as_mut()
                    .ok_or_else(|| anyhow!("node {idx} holds no buffer to unpad into"))?;
                buffer.to_device(&tight)?;
            }
            if self.profile {
                let name = self.node_name(idx).unwrap_or("unnamed");
                Self::profile_add(name, started.elapsed());
            }
            if self.trace {
                eprintln!(
                    "[{}/{total}] node {idx} {} {:?}: {:.2?}",
                    step + 1,
                    self.node_name(idx).unwrap_or("unnamed"),
                    self.nodes[idx].output_shape,
                    started.elapsed()
                );
            }

            // Release what this step was the last reader of. An input keeps its buffer:
            // a second run would have nowhere to put the same feed.
            for p in self.parents[idx].clone() {
                let node = &mut self.nodes[p];
                if node.op.is_some()
                    && node.last_reader == Some(step)
                    && !pinned.contains(&p)
                    && let Some(buffer) = node.output.take()
                {
                    let capacity = node.capacity;
                    pool.release(capacity, buffer);
                }
            }
        }

        self.buffers = pool.stats();
        self.pool = pool;
        if self.trace {
            eprintln!(
                "buffers: {} handed out, {} reused, {:.2} MiB allocated, {:.2} MiB peak",
                self.buffers.acquired,
                self.buffers.reused,
                (self.buffers.allocated_words * 4) as f64 / (1 << 20) as f64,
                (self.buffers.peak_words * 4) as f64 / (1 << 20) as f64,
            );
        }

        let read_started = Instant::now();
        let out = outputs
            .iter()
            .enumerate()
            .map(|(i, &idx)| {
                if on_device.get(i).copied().unwrap_or(false) {
                    self.device_value(idx).map(Value::Device)
                } else {
                    self.read_output_f32(idx).map(Value::Host)
                }
            })
            .collect();
        if self.profile {
            Self::profile_add("(run) outputs", read_started.elapsed());
            Self::profile_add("(run) total", run_started.elapsed());
        }
        if self.trace {
            eprintln!(
                "outputs read: {:.2?}; run total: {:.2?}",
                read_started.elapsed(),
                run_started.elapsed()
            );
        }
        out
    }

    /// Fails if a run with `inputs` must not start: a slot that holds an operand's value
    /// was never loaded, or the feeds are the wrong number or size.
    fn check_runnable(&self, inputs: &[Feed<'_>]) -> Result<()> {
        if let Some(&(node, param)) = self.unloaded.iter().next() {
            let input = self
                .operands
                .iter()
                .find(|(_, slots)| slots.contains(&(node, param)))
                .map_or_else(|| "an operand".to_string(), |(&i, _)| self.display_name(i));
            return Err(anyhow!(
                "node {node} ({}) reads parameter slot {param} from {input}, which was \
                 never loaded, so the kernel would read zeros. Load it with \
                 `load_operand_f32` (or `load_param_f32`); {} slot(s) still unloaded",
                self.display_name(node),
                self.unloaded.len()
            ));
        }
        ensure!(
            inputs.len() == self.feeds.len(),
            "run takes {} feed(s), in this order: {:?}; got {}",
            self.feeds.len(),
            self.feed_names(),
            inputs.len()
        );
        for (input_cursor, (&idx, feed)) in self.feeds.iter().zip(inputs).enumerate() {
            // A feed of the wrong size is refused rather than copied in part: a short
            // one would leave the rest of the buffer holding the last run's values.
            let given = feed.words();
            // In words, as the feed is: an i64 element is two, four u8s are one.
            let node = &self.nodes[idx];
            let elems: usize = node.output_shape.iter().product();
            let words = (elems * dtype_bytes(node.dtype)).div_ceil(4);
            if given != words {
                return Err(anyhow!(
                    "feed {input_cursor} ({}): {} words, but its node holds {words} \
                     ({elems} {:?} elements, shape {:?}). Feeds go in this order: {:?}",
                    self.display_name(idx),
                    given,
                    node.dtype,
                    node.output_shape,
                    self.feed_names()
                ));
            }
        }
        Ok(())
    }

    /// Launches node `idx`'s kernel(s). Returns `None` for an `Input` node, and otherwise the
    /// de-padded output rows when the kernel wrote to a padded buffer (for the caller to copy
    /// into the node's output buffer).
    fn launch_node(&self, device: &Device<'a, B>, idx: usize) -> Result<Option<Option<Vec<f32>>>> {
        let node = &self.nodes[idx];
        let Some(op) = node.op.as_ref() else {
            return Ok(None);
        };

        let input_ptrs: Vec<RawPtr> = self.parents[idx]
            .iter()
            .map(|&p| match self.borrowed.get(&p) {
                Some(borrowed) => *borrowed,
                None => self.nodes[p]
                    .output
                    .as_ref()
                    .map_or(core::ptr::null_mut(), ptr::<B>),
            })
            .collect();
        let out_ptr =
            match &op.padded {
                Some(p) => ptr::<B>(&p.buf),
                None => ptr::<B>(node.output.as_ref().ok_or_else(|| {
                    anyhow!("node {idx} holds no buffer to write its output into")
                })?),
            };

        let launches = self.node_launches(idx, &input_ptrs, out_ptr);
        let n_launches = op.runtime_op.n_launches();
        let (unit, program) = op.placed();
        for launch in launches {
            let cfg = program.launch_config(launch.grid);
            let launched = if unit == UnitId::WHOLE_DEVICE {
                device.launch(program, &cfg, launch.args)
            } else {
                // A pinned node runs on its unit, and finishes before the next node starts.
                device
                    .launch_on(unit, program, &cfg, launch.args, &[])
                    .and_then(|event| device.synchronize(&event))
            };
            launched.with_context(|| {
                format!(
                    "launch {}/{n_launches} failed at node {idx} ({}, grid={:?}, shape={:?}, {unit})",
                    launch.index,
                    self.node_name(idx).unwrap_or("unnamed"),
                    launch.grid,
                    node.output_shape
                )
            })?;
        }

        let Some(p) = &op.padded else {
            return Ok(Some(None));
        };
        let mut padded = vec![0.0f32; p.n_rows * p.required_stride];
        p.buf.to_host(&mut padded)?;
        Ok(Some(Some(
            padded
                .chunks(p.required_stride)
                .flat_map(|row| &row[..p.natural_stride])
                .copied()
                .collect(),
        )))
    }

    /// The kernel launches op node `idx` makes when its parents' outputs are at
    /// `input_ptrs` (one per parent, in order) and it writes to `out_ptr` (its padded
    /// buffer, if it has one). Launches with nothing to do are left out.
    fn node_launches(&self, idx: usize, input_ptrs: &[RawPtr], out_ptr: RawPtr) -> Vec<Launch> {
        let Some(op) = self.nodes[idx].op.as_ref() else {
            return Vec::new();
        };
        let param_ptrs: Vec<RawPtr> = op.params.iter().map(ptr::<B>).collect();
        self.node_launches_with(idx, input_ptrs, &param_ptrs, out_ptr)
    }

    /// [`Self::node_launches`] with parameters at `param_ptrs` instead of the node's own:
    /// a tuner's random weights.
    fn node_launches_with(
        &self,
        idx: usize,
        input_ptrs: &[RawPtr],
        param_ptrs: &[RawPtr],
        out_ptr: RawPtr,
    ) -> Vec<Launch> {
        let node = &self.nodes[idx];
        let Some(op) = node.op.as_ref() else {
            return Vec::new();
        };
        let act_inputs: Vec<(RawPtr, &[usize])> = self.parents[idx]
            .iter()
            .zip(input_ptrs)
            .map(|(&p, &input)| (input, self.nodes[p].output_shape.as_slice()))
            .collect();
        let input_shapes: Vec<&[usize]> = act_inputs.iter().map(|(_, s)| *s).collect();
        let row_stride = match &op.padded {
            Some(p) => p.required_stride,
            None => op.runtime_op.forward_output_row_stride(&node.output_shape),
        };

        let n_launches = op.runtime_op.n_launches();
        let mut launches = Vec::with_capacity(n_launches);
        for launch_idx in 0..n_launches {
            let mut args = PackedArgs::default();
            let grid = if n_launches == 1 {
                op.runtime_op.pack_args(
                    &act_inputs,
                    param_ptrs,
                    out_ptr,
                    &node.output_shape,
                    row_stride as i32,
                    &mut args,
                );
                op.runtime_op.grid(&node.output_shape)
            } else {
                op.runtime_op.pack_args_for_launch(
                    launch_idx,
                    &act_inputs,
                    param_ptrs,
                    out_ptr,
                    &node.output_shape,
                    row_stride as i32,
                    &mut args,
                );
                op.runtime_op
                    .grid_for_launch(launch_idx, &input_shapes, &node.output_shape)
            };
            // A node with an empty extent asks for a grid with no blocks, which CUDA
            // refuses with "invalid argument" rather than doing nothing. An ONNX export
            // can legitimately contain one: FoundationStereo's crop-then-pad chains
            // slice an axis to zero length, pad it back and add the result, so the
            // kernel has nothing to do and its zeroed output is the right answer.
            if grid.contains(&0) || node.output_shape.contains(&0) {
                if self.trace {
                    eprintln!(
                        "skipped node {idx} ({}): empty grid {grid:?} for shape {:?}",
                        self.node_name(idx).unwrap_or("unnamed"),
                        node.output_shape
                    );
                }
                continue;
            }
            launches.push(Launch {
                index: launch_idx,
                grid,
                args,
            });
        }
        launches
    }

    /// What [`Step::Launch`] keeps to pack node `idx`'s arguments again: `None` for an op
    /// that declares no per-step arguments and reads none of the model's inputs.
    fn repack(&self, idx: usize, inputs: &[RawPtr], output: RawPtr) -> Option<Box<Repack>> {
        let op = self.nodes[idx].op.as_ref()?;
        let per_step = !op.runtime_op.per_step_slots().is_empty();
        let reads_input = self.parents[idx]
            .iter()
            .any(|&p| self.nodes[p].op.is_none());
        (per_step || reads_input).then(|| {
            Box::new(Repack {
                inputs: inputs.to_vec(),
                output,
                per_step,
            })
        })
    }

    /// `launch`'s arguments for this issue, where they differ from those packed when the
    /// schedule was laid out: an input read in place moves its pointer, and an op's per-step
    /// slots change. `None` where neither applies.
    fn issue_args(
        &self,
        idx: usize,
        launch: &Launch,
        repack: Option<&Repack>,
    ) -> Result<Option<PackedArgs>> {
        let Some(repack) = repack else {
            return Ok(None);
        };
        let parents = &self.parents[idx];
        if parents.iter().any(|p| self.borrowed.contains_key(p)) {
            let inputs: Vec<RawPtr> = parents
                .iter()
                .zip(&repack.inputs)
                .map(|(p, &planned)| self.borrowed.get(p).copied().unwrap_or(planned))
                .collect();
            let fresh = self.launch_again(idx, launch, &inputs, repack.output)?;
            return Ok(Some(fresh.args));
        }
        if repack.per_step {
            return self.repacked_args(idx, launch, repack).map(Some);
        }
        Ok(None)
    }

    /// `launch` of node `idx`, packed again with its inputs at `inputs`. Fails if its grid
    /// moved, which the schedule fixed.
    fn launch_again(
        &self,
        idx: usize,
        launch: &Launch,
        inputs: &[RawPtr],
        output: RawPtr,
    ) -> Result<Launch> {
        let fresh = self
            .node_launches(idx, inputs, output)
            .into_iter()
            .find(|l| l.index == launch.index)
            .ok_or_else(|| {
                anyhow!(
                    "node {idx} ({}): launch {} has no grid at this step's past length",
                    self.node_name(idx).unwrap_or("unnamed"),
                    launch.index
                )
            })?;
        if fresh.grid != launch.grid {
            bail!(
                "node {idx} ({}): launch {}'s grid moved from {:?} to {:?} between steps, \
                 though its op declares a static launch shape",
                self.node_name(idx).unwrap_or("unnamed"),
                launch.index,
                launch.grid,
                fresh.grid
            );
        }
        Ok(fresh)
    }

    /// `launch`'s arguments, with the slots node `idx`'s op declares per step packed again
    /// now: an attention op's past length, read at this issue. Everything else stays as
    /// packed when the schedule was laid out.
    fn repacked_args(&self, idx: usize, launch: &Launch, repack: &Repack) -> Result<PackedArgs> {
        let fresh = self.launch_again(idx, launch, &repack.inputs, repack.output)?;
        let mut args = launch.args.clone();
        let op = self.nodes[idx]
            .op
            .as_ref()
            .expect("a launch's node has an op");
        for &slot in op.runtime_op.per_step_slots() {
            let (Some(to), Some(from)) = (args.0.get_mut(slot), fresh.args.0.get(slot)) else {
                bail!(
                    "node {idx} ({}): per-step slot {slot} is past the {} arguments it packs",
                    self.node_name(idx).unwrap_or("unnamed"),
                    launch.args.0.len()
                );
            };
            *to = *from;
        }
        Ok(args)
    }
}

/// Checks a layout in a debug build: two buffers that `conflict` (live at once) never
/// share a word.
#[cfg(debug_assertions)]
fn check_layout(
    layout: &crate::memplan::Plan,
    words: &[usize],
    conflict: impl Fn(usize, usize) -> bool,
) -> Result<()> {
    for i in 0..words.len() {
        for j in 0..i {
            let (a, b) = (layout.offsets[i], layout.offsets[j]);
            if a < b + words[j].max(1) && b < a + words[i].max(1) && conflict(i, j) {
                bail!("buffers {i} and {j} are live at once and share words at {a} and {b}");
            }
        }
    }
    Ok(())
}

/// Whether [`RuntimeModel::plan_forward`] reuses an activation's buffer once nothing
/// reads it again, or keeps every activation for a backward pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Activations {
    Reuse,
    #[cfg(feature = "training")]
    Keep,
}

/// The pointers a launch was packed with, kept to pack its arguments again.
struct Repack {
    inputs: Vec<RawPtr>,
    output: RawPtr,
    /// Whether the op declares per-step arguments, rather than only reading an input that a
    /// run may feed in place.
    per_step: bool,
}

/// One kernel launch of a node: which of the node's launches it is, its grid, and its
/// arguments.
struct Launch {
    index: usize,
    grid: [u32; 3],
    args: PackedArgs,
}

impl<B: Backend> Drop for BackendModel<'_, B> {
    fn drop(&mut self) {
        if self.profile {
            Self::profile_add("\0dump", std::time::Duration::ZERO);
        }
    }
}

/// One piece of device work in a [`Capture`], with every pointer fixed.
enum Step<'a, B: Backend> {
    /// Clear `bytes` bytes at `dst`: an activation before its node writes it, as a run's
    /// pool does, or a kernel's global scratch.
    Zero { dst: RawPtr, bytes: usize },
    /// One kernel launch for node `node`: `what` says which pass, for an error.
    Launch {
        what: &'static str,
        node: usize,
        program: SharedProgram<'a, B>,
        launch: Launch,
        scratch: RawPtr,
        /// For an op whose arguments can change from one issue to the next, what to pack them
        /// again with: one with per-step arguments
        /// ([`teeny_core::model::RuntimeOp::per_step_slots`]), or that reads an input of the
        /// model, which a run may feed in place.
        repack: Option<Box<Repack>>,
    },
    /// Copy rows between buffers whose rows are `src_pitch` and `dst_pitch` bytes apart:
    /// a padded output's rows into the node's own buffer, or a gradient's into the
    /// padded copy a backward kernel reads.
    Copy2d {
        src: RawPtr,
        src_pitch: usize,
        dst: RawPtr,
        dst_pitch: usize,
        width: usize,
        height: usize,
    },
    /// Add `words` `f32`s at `src` into those at `dst`: a gradient reaching a node along
    /// a second path.
    #[cfg(feature = "training")]
    Add {
        dst: RawPtr,
        src: RawPtr,
        words: usize,
    },
    /// Wait until event `event` has been signalled in this replay: a launch in this lane
    /// needs another unit's output ([`lanes`]).
    Wait { event: usize },
    /// Signal event `event`: this lane's output is ready for another's.
    Signal { event: usize },
}

/// What [`RuntimeModel::plan_forward`] laid out: the steps of a forward pass, and the
/// buffers they use.
struct ForwardPlan<'a, B: Backend> {
    steps: Vec<Step<'a, B>>,
    /// The steps split by unit, for a schedule holding pinned nodes: `steps` is then empty.
    lanes: Option<lanes::Lanes<'a, B>>,
    /// Activations and kernel scratch.
    buffers: Vec<Buffer<'a, B, f32>>,
    /// The memory `buffers` hold, against the domain's limit.
    memory: Reservation,
    /// Where each node's output is: an `Input`'s in the model's own buffer, an op's in
    /// one of `buffers`. Read by a backward pass.
    #[cfg(feature = "training")]
    at: Vec<RawPtr>,
    /// For each output asked for, its buffer in `buffers` and its offset there in words,
    /// or `None` for an `Input`.
    output_buffers: Vec<Option<(usize, usize)>>,
    stats: BufferStats,
}

/// A forward pass of a [`RuntimeModel`], recorded once by [`RuntimeModel::capture`] and
/// replayed by [`RuntimeModel::run_captured`].
///
/// The pointers a replay uses are fixed when the capture is made: the model's weights, and
/// activation buffers that the capture owns and no other run touches. What can change from
/// one replay to the next is an input read in place and an op's per-step arguments, such as
/// an attention op's past length; a recording's launches that take them are given the new
/// ones first.
/// On CUDA the pass is recorded as a CUDA graph, so a replay is one graph launch; on
/// the CPU backends nothing is recorded and a replay issues the same launches again,
/// without the per-run planning an ordinary run does.
///
/// A capture is made for the model's row count at the time ([`RuntimeModel::set_rows`])
/// and replays only at that count, and only on the model that made it.
pub struct Capture<'a, B: Backend = crate::Backend> {
    /// The [`RuntimeModel`] that made it.
    model: u64,
    /// The row count it was made at.
    rows: usize,
    /// The nodes a replay returns, in order.
    outputs: Vec<usize>,
    /// For each output, its buffer in `buffers` and its offset there in words (an arena
    /// holds several), or `None` for an `Input` node, whose buffer is the model's.
    output_buffers: Vec<Option<(usize, usize)>>,
    /// Activations and kernel scratch, held for as long as the capture is.
    buffers: Vec<Buffer<'a, B, f32>>,
    steps: Vec<Step<'a, B>>,
    /// The steps split by unit, when the pass holds pinned nodes; `steps` is then empty.
    lanes: Option<lanes::Lanes<'a, B>>,
    stream: Stream<'a, B>,
    /// What the stream recorded: `None` where the backend records nothing.
    recording: Option<Recording<'a, B>>,
    /// What each launch of `recording`, by its place among them, was last given, for those
    /// whose arguments can change ([`Step::Launch`]'s `repack`).
    set_args: std::cell::RefCell<HashMap<usize, PackedArgs>>,
    /// The activation buffers the capture holds.
    stats: BufferStats,
    /// The memory its buffers hold, against the domain's limit; released with them.
    memory: Reservation,
}

impl<B: Backend> Capture<'_, B> {
    /// The bytes its buffers hold, counted against its domain's memory limit.
    pub fn memory_bytes(&self) -> u64 {
        self.memory.bytes()
    }

    /// Whether the pass was recorded for replay, as a CUDA graph is: `false` where the
    /// backend records nothing, so a replay issues the launches again. Arguments that change
    /// from step to step are changed in the recording before each replay.
    pub fn recorded(&self) -> bool {
        self.recording.is_some()
    }

    /// The nodes [`RuntimeModel::run_captured`] returns, in that order.
    pub fn outputs(&self) -> &[usize] {
        &self.outputs
    }

    /// The row count this capture runs at.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The activation buffers this capture holds: `acquired` nodes' outputs served by
    /// `allocated_words` words in all, which is also its `peak_words`, since a capture
    /// keeps them all.
    pub fn buffer_stats(&self) -> BufferStats {
        self.stats
    }

    /// The units a replay runs on at once, unit 0's lane first: just unit 0 when no node is
    /// pinned to another.
    pub fn units(&self) -> Vec<UnitId> {
        match &self.lanes {
            Some(lanes) => lanes.lanes.iter().map(|l| l.unit).collect(),
            None => vec![UnitId::WHOLE_DEVICE],
        }
    }

    /// The events a replay's lanes signal one another with: one per node whose output
    /// another unit reads.
    pub fn unit_events(&self) -> usize {
        self.lanes.as_ref().map_or(0, |l| l.events())
    }

    /// When each launch of the last replay ran, and on which unit, for a capture that runs
    /// on several units; empty otherwise.
    pub fn unit_timings(&self) -> Vec<UnitTiming> {
        self.lanes.as_ref().map_or_else(Vec::new, |l| l.timings())
    }

    /// Kernel launches in a replay.
    pub fn launches(&self) -> usize {
        let lanes = self.lanes.iter().flat_map(|l| &l.lanes);
        self.steps
            .iter()
            .chain(lanes.flat_map(|lane| &lane.steps))
            .filter(|s| matches!(s, Step::Launch { .. }))
            .count()
    }
}

impl<'a, B: Backend> BackendModel<'a, B> {
    /// Records a forward pass that returns `outputs`, for [`Self::run_captured`] to
    /// replay.
    ///
    /// Plans the pass as [`Self::run`] would, at the current row count: the same
    /// launches in the same order, and activation buffers reused once nothing reads
    /// them again. The buffers are the capture's own, allocated here and kept, so every
    /// replay launches with the same pointers. Nothing is run: on CUDA the pass is
    /// recorded as a CUDA graph, and on the CPU backends there is nothing to record.
    ///
    /// Fails if a slot that holds an operand's value has not been loaded, as `run` does,
    /// or if an output is not a node of this model.
    pub fn capture(&mut self, device: &Device<'a, B>, outputs: &[usize]) -> Result<Capture<'a, B>> {
        teeny_core::device::Device::make_current(device)?;
        // A recording backend records one stream; the CPU backends run pinned nodes in a
        // lane per unit.
        if captures::<B>()
            && let Some((idx, unit)) = self.nodes.iter().enumerate().find_map(|(idx, node)| {
                let unit = node.op.as_ref()?.unit;
                (unit != UnitId::WHOLE_DEVICE).then_some((idx, unit))
            })
        {
            bail!(
                "node {idx} ({}) is pinned to {unit}, and a capture runs every node on unit 0; \
                 capture this model without TEENY_PLACE",
                self.display_name(idx)
            );
        }
        let plan = self.plan_forward(device, outputs, Activations::Reuse)?;
        let mut stream = <Stream<'a, B>>::new(device)?;
        let recording = self.record(device, &mut stream, &plan.steps)?;
        Ok(Capture {
            model: self.id,
            rows: self.rows,
            outputs: outputs.to_vec(),
            output_buffers: plan.output_buffers,
            buffers: plan.buffers,
            steps: plan.steps,
            lanes: plan.lanes,
            stream,
            recording,
            set_args: Default::default(),
            stats: plan.stats,
            memory: plan.memory,
        })
    }

    /// Records `steps` on `stream`, on a backend that records; `None` on one that
    /// doesn't, where a replay issues them again.
    fn record(
        &self,
        device: &Device<'a, B>,
        stream: &mut Stream<'a, B>,
        steps: &[Step<'a, B>],
    ) -> Result<Option<Recording<'a, B>>> {
        if !captures::<B>() {
            return Ok(None);
        }
        stream.begin()?;
        if let Err(e) = self.issue(device, stream, steps) {
            stream.abandon();
            return Err(e.context("capture: recording the pass failed"));
        }
        Ok(Some(stream.end()?))
    }

    /// Lays out a forward pass that returns `outputs`, at the current row count, with
    /// buffers of its own: the launches [`Self::run`] makes, in its order. With
    /// [`Activations::Reuse`] an activation's buffer is reused once nothing reads it
    /// again; with [`Activations::Keep`] every activation keeps its own, for a backward
    /// pass to read.
    ///
    /// Fails if a slot that holds an operand's value has not been loaded, as `run` does,
    /// or if an output is not a node of this model.
    fn plan_forward(
        &self,
        device: &Device<'a, B>,
        outputs: &[usize],
        activations: Activations,
    ) -> Result<ForwardPlan<'a, B>> {
        if let Some(&bad) = outputs.iter().find(|&&o| o >= self.nodes.len()) {
            return Err(anyhow!(
                "capture: output {bad} is not a node of this model, which has {}",
                self.nodes.len()
            ));
        }
        // The feeds are checked at each replay, so check the rest here with feeds of the
        // right shape.
        let words: Vec<Vec<f32>> = self
            .feeds
            .iter()
            .map(|&idx| {
                let node = &self.nodes[idx];
                vec![0.0; data_words(node.output_shape.iter().product(), node.dtype)]
            })
            .collect();
        let feeds: Vec<Feed<'_>> = words.iter().map(|w| Feed::Copy(w)).collect();
        self.check_runnable(&feeds)?;
        if activations == Activations::Reuse {
            return self.plan_forward_arena(device, outputs);
        }

        let pinned: BTreeSet<usize> = outputs.iter().copied().collect();
        let mut pool = BufferPool::<B> {
            memory: self.pool.memory.child(),
            ..BufferPool::default()
        };
        let mut held: Vec<Option<(Buffer<'a, B, f32>, usize)>> =
            (0..self.nodes.len()).map(|_| None).collect();
        // Where each node's output is: an input's in the model's own buffer, and an op's
        // in the one this capture gives it.
        let mut at: Vec<RawPtr> = self
            .nodes
            .iter()
            .map(|n| match (&n.op, &n.output) {
                (None, Some(buffer)) => ptr::<B>(buffer),
                _ => core::ptr::null_mut(),
            })
            .collect();
        let mut scratch: Vec<Buffer<'a, B, f32>> = Vec::new();
        let mut steps = Vec::new();

        for (step, &idx) in self.topo.iter().enumerate() {
            let node = &self.nodes[idx];
            let Some(op) = node.op.as_ref() else {
                continue;
            };
            let words = node.words.max(1);
            let (buffer, capacity) = pool.acquire(device, words)?;
            at[idx] = ptr::<B>(&buffer);
            held[idx] = Some((buffer, capacity));
            // Cleared as a run's pool clears it, unless every word is written anyway: by
            // a kernel that stores its whole output, or by the unpad copy.
            if !op.runtime_op.overwrites_output() && op.padded.is_none() {
                steps.push(Step::Zero {
                    dst: at[idx],
                    bytes: words * 4,
                });
            }

            let input_ptrs: Vec<RawPtr> = self.parents[idx].iter().map(|&p| at[p]).collect();
            let out_ptr = op.padded.as_ref().map_or(at[idx], |p| ptr::<B>(&p.buf));
            for launch in self.node_launches(idx, &input_ptrs, out_ptr) {
                let cfg = op.program().launch_config(launch.grid);
                let bytes = op.program().scratch_bytes(&cfg);
                let scratch_ptr = if bytes == 0 {
                    core::ptr::null_mut()
                } else {
                    pool.memory
                        .reserve(&[("scratch", bytes.div_ceil(4) as u64 * 4)])?;
                    let buffer = device.buffer::<f32>(bytes.div_ceil(4))?;
                    let p = ptr::<B>(&buffer);
                    scratch.push(buffer);
                    // Triton's TMA descriptors expect clean scratch on every launch.
                    steps.push(Step::Zero { dst: p, bytes });
                    p
                };
                steps.push(Step::Launch {
                    what: "forward",
                    node: idx,
                    program: Arc::clone(op.program()),
                    launch,
                    scratch: scratch_ptr,
                    repack: self.repack(idx, &input_ptrs, out_ptr),
                });
            }
            if let Some(p) = &op.padded {
                steps.push(Step::Copy2d {
                    src: ptr::<B>(&p.buf),
                    src_pitch: p.required_stride * 4,
                    dst: at[idx],
                    dst_pitch: p.natural_stride * 4,
                    width: p.natural_stride * 4,
                    height: p.n_rows,
                });
            }

            for &p in &self.parents[idx] {
                if activations == Activations::Reuse
                    && self.nodes[p].op.is_some()
                    && self.nodes[p].last_reader == Some(step)
                    && !pinned.contains(&p)
                    && let Some((buffer, capacity)) = held[p].take()
                {
                    pool.release(capacity, buffer);
                }
            }
        }

        let stats = pool.stats();
        let mut buffers: Vec<Buffer<'a, B, f32>> = Vec::new();
        let mut index_of: HashMap<usize, usize> = HashMap::new();
        for (idx, slot) in held.into_iter().enumerate() {
            if let Some((buffer, _)) = slot {
                index_of.insert(idx, buffers.len());
                buffers.push(buffer);
            }
        }
        buffers.extend(pool.free.into_values().flatten());
        buffers.extend(scratch);
        let output_buffers = outputs
            .iter()
            .map(|o| index_of.get(o).map(|&b| (b, 0)))
            .collect();

        Ok(ForwardPlan {
            steps,
            lanes: None,
            buffers,
            memory: pool.memory,
            #[cfg(feature = "training")]
            at,
            output_buffers,
            stats: BufferStats {
                acquired: stats.acquired,
                reused: stats.reused,
                allocated_words: stats.allocated_words,
                peak_words: stats.allocated_words,
            },
        })
    }

    /// [`Self::plan_forward`] for [`Activations::Reuse`]: every activation, every padded output's staging rows, and every kernel's scratch live in one
    /// arena, each at an offset [`crate::memplan::plan`] chose from the steps it is live
    /// over. An output asked for stays live past the last step, and a replay reads it back
    /// at its offset.
    /// Parameters and the model's input buffers are never arena memory.
    fn plan_forward_arena(
        &self,
        device: &Device<'a, B>,
        outputs: &[usize],
    ) -> Result<ForwardPlan<'a, B>> {
        use crate::memplan::{Request, plan};
        /// Offsets are multiples of 64 words: 256 bytes, enough for any kernel's loads.
        const ALIGN: usize = 64;

        let pinned: BTreeSet<usize> = outputs.iter().copied().collect();
        let null: RawPtr = core::ptr::null_mut();
        // Nodes pinned to units other than 0 run in lanes, at the same time as other units'
        // (`lanes`), so the order of the steps no longer says when a buffer is free:
        // until happens-before lifetimes (#373), every buffer keeps bytes of its own.
        let in_lanes = self.topo.iter().any(|&idx| {
            self.nodes[idx]
                .op
                .as_ref()
                .is_some_and(|op| op.unit != UnitId::WHOLE_DEVICE)
        });
        // What each node needs from the arena: its output (unless asked for), its padded
        // staging rows, and each launch's scratch, as indices into `requests`.
        let mut requests: Vec<Request> = Vec::new();
        let mut output_at: HashMap<usize, usize> = HashMap::new();
        let mut padded_at: HashMap<usize, usize> = HashMap::new();
        let mut scratch_at: HashMap<(usize, usize), usize> = HashMap::new();
        // For a schedule in lanes: each request's writer, and every node that uses it
        // (`None` for an output read back after the replay).
        let mut uses: Vec<(usize, Vec<Option<usize>>)> = Vec::new();
        let mut readers: HashMap<usize, Vec<usize>> = HashMap::new();
        for &idx in &self.topo {
            for &p in &self.parents[idx] {
                readers.entry(p).or_default().push(idx);
            }
        }
        for (step, &idx) in self.topo.iter().enumerate() {
            let node = &self.nodes[idx];
            let Some(op) = node.op.as_ref() else {
                continue;
            };
            {
                // An output asked for is read back after the last step.
                let last = if pinned.contains(&idx) {
                    usize::MAX
                } else {
                    node.last_reader.unwrap_or(step).max(step)
                };
                output_at.insert(idx, requests.len());
                requests.push(Request {
                    words: node.words.max(1),
                    first: step,
                    last,
                });
                let mut users: Vec<Option<usize>> = std::iter::once(idx)
                    .chain(readers.get(&idx).into_iter().flatten().copied())
                    .map(Some)
                    .collect();
                if pinned.contains(&idx) {
                    users.push(None);
                }
                uses.push((idx, users));
            }
            if let Some(p) = &op.padded {
                padded_at.insert(idx, requests.len());
                requests.push(Request {
                    words: p.n_rows * p.required_stride,
                    first: step,
                    last: step,
                });
                uses.push((idx, vec![Some(idx)]));
            }
            let nulls = vec![null; self.parents[idx].len()];
            for launch in self.node_launches(idx, &nulls, null) {
                let cfg = op.placed().1.launch_config(launch.grid);
                let bytes = op.placed().1.scratch_bytes(&cfg);
                if bytes > 0 {
                    scratch_at.insert((idx, launch.index), requests.len());
                    requests.push(Request {
                        words: bytes.div_ceil(4),
                        first: step,
                        last: step,
                    });
                    uses.push((idx, vec![Some(idx)]));
                }
            }
        }
        let layout = if in_lanes {
            let hb = self.lanes_happen_before();
            let words: Vec<usize> = requests.iter().map(|r| r.words).collect();
            let order: Vec<usize> = requests.iter().map(|r| r.first).collect();
            let conflict =
                |i: usize, j: usize| !hb.disjoint((uses[i].0, &uses[i].1), (uses[j].0, &uses[j].1));
            let layout = crate::memplan::plan_with(&words, &order, ALIGN, conflict);
            #[cfg(debug_assertions)]
            check_layout(&layout, &words, conflict)?;
            layout
        } else {
            let layout = plan(&requests, ALIGN);
            #[cfg(debug_assertions)]
            {
                let words: Vec<usize> = requests.iter().map(|r| r.words).collect();
                check_layout(&layout, &words, |i, j| {
                    requests[i].first <= requests[j].last && requests[j].first <= requests[i].last
                })?;
            }
            layout
        };
        if let Some(cap) = self.arena_cap_words
            && layout.words > cap
        {
            bail!(
                "the schedule's arena needs {} words, over the {cap}-word cap \
                 (TEENY_ARENA_CAP_WORDS)",
                layout.words
            );
        }
        let mut memory = self.pool.memory.child();
        memory.reserve(&[("arena", layout.words.max(1) as u64 * 4)])?;
        let arena = device.buffer::<f32>(layout.words.max(1))?;
        let base = ptr::<B>(&arena);
        let in_arena = |request: usize| -> RawPtr {
            base.cast::<u8>()
                .wrapping_add(layout.offsets[request] * 4)
                .cast()
        };

        #[cfg(debug_assertions)]
        for (idx, n) in self.nodes.iter().enumerate() {
            if let (None, Some(buffer)) = (&n.op, &n.output) {
                let p = ptr::<B>(buffer) as usize;
                let (lo, hi) = (base as usize, base as usize + layout.words * 4);
                ensure!(
                    !(lo..hi).contains(&p),
                    "input node {idx}'s buffer lies in the schedule's arena"
                );
            }
        }
        let at: Vec<RawPtr> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(idx, n)| match (&n.op, &n.output) {
                (None, Some(buffer)) => ptr::<B>(buffer),
                (Some(_), _) => output_at.get(&idx).map_or(null, |&r| in_arena(r)),
                _ => null,
            })
            .collect();

        // Each node's steps, with the unit it runs on.
        let mut per_node: Vec<(usize, UnitId, Vec<Step<'a, B>>)> = Vec::new();
        for &idx in &self.topo {
            let node = &self.nodes[idx];
            let Some(op) = node.op.as_ref() else {
                continue;
            };
            let (unit, program) = op.placed();
            let mut steps = Vec::new();
            let words = node.words.max(1);
            // Cleared as a run's pool clears it, unless every word is written anyway: by
            // a kernel that stores its whole output, or by the unpad copy.
            if !op.runtime_op.overwrites_output() && op.padded.is_none() {
                steps.push(Step::Zero {
                    dst: at[idx],
                    bytes: words * 4,
                });
            }
            let input_ptrs: Vec<RawPtr> = self.parents[idx].iter().map(|&p| at[p]).collect();
            let staging = padded_at.get(&idx).map(|&r| in_arena(r));
            let out_ptr = staging.unwrap_or(at[idx]);
            for launch in self.node_launches(idx, &input_ptrs, out_ptr) {
                let cfg = op.placed().1.launch_config(launch.grid);
                let bytes = op.placed().1.scratch_bytes(&cfg);
                let scratch = match scratch_at.get(&(idx, launch.index)) {
                    Some(&r) => {
                        let p = in_arena(r);
                        // Triton's TMA descriptors expect clean scratch on every launch.
                        steps.push(Step::Zero { dst: p, bytes });
                        p
                    }
                    None => null,
                };
                steps.push(Step::Launch {
                    what: "forward",
                    node: idx,
                    program: Arc::clone(program),
                    launch,
                    scratch,
                    repack: self.repack(idx, &input_ptrs, out_ptr),
                });
            }
            if let (Some(p), Some(src)) = (&op.padded, staging) {
                steps.push(Step::Copy2d {
                    src,
                    src_pitch: p.required_stride * 4,
                    dst: at[idx],
                    dst_pitch: p.natural_stride * 4,
                    width: p.natural_stride * 4,
                    height: p.n_rows,
                });
            }
            per_node.push((idx, unit, steps));
        }
        let (steps, lanes) = if in_lanes {
            let lanes = lanes::Lanes::partition(per_node, &self.parents);
            (Vec::new(), Some(lanes))
        } else {
            let steps = per_node.into_iter().flat_map(|(_, _, s)| s).collect();
            (steps, None)
        };

        let reused = (0..requests.len())
            .filter(|&i| {
                let (lo, hi) = (layout.offsets[i], layout.offsets[i] + requests[i].words);
                (0..requests.len()).any(|j| {
                    requests[j].last < requests[i].first
                        && layout.offsets[j] < hi
                        && lo < layout.offsets[j] + requests[j].words
                })
            })
            .count();
        let acquired = output_at.len();
        let allocated_words = layout.words.max(1);
        // The most words live at one step, before alignment and fragmentation.
        let mut changes: Vec<(usize, isize)> = Vec::with_capacity(2 * requests.len());
        for request in &requests {
            changes.push((request.first, request.words as isize));
            if let Some(end) = request.last.checked_add(1) {
                changes.push((end, -(request.words as isize)));
            }
        }
        changes.sort_unstable_by_key(|&(at, delta)| (at, delta));
        let (mut live, mut peak_words) = (0isize, 0usize);
        for (_, delta) in changes {
            live += delta;
            peak_words = peak_words.max(live as usize);
        }
        let mut reused = reused;
        if in_lanes {
            // Steps in different lanes have no common order to count live words along, or
            // to say which buffer came first: count each buffer sharing bytes with another.
            peak_words = layout.words;
            reused = (0..requests.len())
                .filter(|&i| {
                    let (lo, hi) = (layout.offsets[i], layout.offsets[i] + requests[i].words);
                    (0..requests.len()).any(|j| {
                        j != i
                            && layout.offsets[j] < hi
                            && lo < layout.offsets[j] + requests[j].words
                    })
                })
                .count();
        }
        let output_buffers = outputs
            .iter()
            .map(|o| {
                let &r = output_at.get(o)?;
                Some((0, layout.offsets[r]))
            })
            .collect();
        let buffers = vec![arena];
        Ok(ForwardPlan {
            steps,
            lanes,
            buffers,
            memory,
            #[cfg(feature = "training")]
            at,
            output_buffers,
            stats: BufferStats {
                acquired,
                reused,
                allocated_words,
                peak_words,
            },
        })
    }

    /// Which nodes finish before which others start when the pinned nodes run in lanes:
    /// each lane's nodes in order, unit 0's first, and each node another unit reads
    /// before that unit's first reader of it, as [`lanes::Lanes::partition`] lays them out.
    fn lanes_happen_before(&self) -> crate::memplan::HappensBefore {
        let mut lane_of: BTreeMap<UnitId, usize> = BTreeMap::new();
        let ops: Vec<(usize, UnitId)> = self
            .topo
            .iter()
            .filter_map(|&idx| Some((idx, self.nodes[idx].op.as_ref()?.unit)))
            .collect();
        for (_, unit) in &ops {
            let next = lane_of.len();
            lane_of.entry(*unit).or_insert(next);
        }
        // Lanes are numbered by unit, as `partition` orders them.
        let units: Vec<UnitId> = lane_of.keys().copied().collect();
        let mut lanes: Vec<Vec<usize>> = vec![Vec::new(); units.len()];
        let unit_of: HashMap<usize, UnitId> = ops.iter().copied().collect();
        let mut waited: BTreeSet<(UnitId, usize)> = BTreeSet::new();
        let mut waits = Vec::new();
        for &(idx, unit) in &ops {
            let lane = units.binary_search(&unit).expect("a unit of the model");
            lanes[lane].push(idx);
            for &p in &self.parents[idx] {
                if unit_of.get(&p).is_some_and(|u| *u != unit) && waited.insert((unit, p)) {
                    waits.push((p, idx));
                }
            }
        }
        crate::memplan::HappensBefore::new(&lanes, &waits)
    }

    /// [`Self::run_captured_feeds`] with every input copied.
    pub fn run_captured(
        &mut self,
        device: &Device<'a, B>,
        capture: &Capture<'a, B>,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        let feeds: Vec<Feed<'_>> = inputs.iter().map(|d| Feed::Copy(d)).collect();
        self.run_captured_feeds(device, capture, &feeds)
    }

    /// Replays `capture`: takes `inputs` as [`Self::run_feeds`] does, in place where it can,
    /// runs the recorded pass, and returns the outputs it was captured for, in that order.
    ///
    /// The checks are [`Self::run_feeds`]'s, and fail before anything runs. Fails, too, if the capture was made by another model or at another row
    /// count: its shapes would be wrong, so capture again.
    pub fn run_captured_feeds(
        &mut self,
        device: &Device<'a, B>,
        capture: &Capture<'a, B>,
        inputs: &[Feed<'_>],
    ) -> Result<Vec<Vec<f32>>> {
        self.run_captured_feeds_values(device, capture, inputs, &[])?
            .into_iter()
            .map(Value::into_host)
            .collect()
    }

    /// [`Self::run_captured_feeds`], leaving output `i` in device memory where
    /// `on_device[i]`, as [`Self::run_feeds_values`] does.
    pub fn run_captured_feeds_values(
        &mut self,
        device: &Device<'a, B>,
        capture: &Capture<'a, B>,
        inputs: &[Feed<'_>],
        on_device: &[bool],
    ) -> Result<Vec<Value>> {
        teeny_core::device::Device::make_current(device)?;
        ensure!(
            capture.model == self.id,
            "this capture was recorded by another model; replay it with that one"
        );
        ensure!(
            capture.rows == self.rows,
            "this capture was recorded at {} rows and the model now runs {}; capture again, \
             or `set_rows({})` to replay it",
            capture.rows,
            self.rows,
            capture.rows
        );
        self.check_runnable(inputs)?;
        let out = self
            .take_feeds(device, inputs, &capture.outputs, true)
            .and_then(|()| self.replay(device, capture, on_device));
        // The caller's memory is its own again.
        self.borrowed.clear();
        out
    }

    /// Runs `capture`'s steps, waits for them, and reads back its outputs, leaving output
    /// `i` in device memory where `on_device[i]`.
    fn replay(
        &self,
        device: &Device<'a, B>,
        capture: &Capture<'a, B>,
        on_device: &[bool],
    ) -> Result<Vec<Value>> {
        match (&capture.lanes, &capture.recording) {
            (Some(lanes), _) => self.replay_lanes(device, lanes)?,
            (None, Some(recording)) => {
                self.update_recording(capture, recording)?;
                capture.stream.replay(recording)?
            }
            (None, None) => self.issue(device, &capture.stream, &capture.steps)?,
        }
        capture.stream.synchronize()?;

        capture
            .outputs
            .iter()
            .zip(&capture.output_buffers)
            .enumerate()
            .map(|(i, (&idx, buffer))| {
                let node = &self.nodes[idx];
                let n: usize = node.output_shape.iter().product();
                let words = data_words(n, node.dtype);
                let keep = on_device.get(i).copied().unwrap_or(false) && !B::HOST_MEMORY;
                match buffer {
                    Some((b, offset)) if keep => Ok(Value::Device(DeviceValue {
                        // An arena's part: `offset` words into the buffer.
                        ptr: ptr::<B>(&capture.buffers[*b])
                            .cast::<u8>()
                            .wrapping_add(offset * 4)
                            .cast(),
                        words,
                    })),
                    Some((b, offset)) => {
                        let mut out = vec![0.0f32; words];
                        capture.buffers[*b].to_host_at(*offset, &mut out)?;
                        Ok(Value::Host(out))
                    }
                    None if keep => self.device_value(idx).map(Value::Device),
                    None => self.read_output_f32(idx).map(Value::Host),
                }
            })
            .collect()
    }

    /// Changes the launches of `recording` whose arguments differ in this replay from the
    /// last: an op's per-step arguments, and the inputs read in place.
    fn update_recording(
        &self,
        capture: &Capture<'a, B>,
        recording: &Recording<'a, B>,
    ) -> Result<()> {
        let mut set = capture.set_args.borrow_mut();
        let launches = capture.steps.iter().filter_map(|step| match step {
            Step::Launch {
                node,
                program,
                launch,
                scratch,
                repack,
                ..
            } => Some((*node, program, launch, *scratch, repack.as_deref())),
            _ => None,
        });
        for (i, (node, program, launch, scratch, repack)) in launches.enumerate() {
            if repack.is_none() {
                continue;
            }
            let args = match self.issue_args(node, launch, repack)? {
                Some(args) => args,
                None => launch.args.clone(),
            };
            if set.get(&i) == Some(&args) {
                continue;
            }
            let cfg = program.launch_config(launch.grid);
            capture
                .stream
                .set_launch_args::<PackedKernel>(recording, i, program, &cfg, args.clone(), scratch)
                .with_context(|| {
                    format!(
                        "changing the arguments of node {node} ({}) in its recording",
                        self.node_name(node).unwrap_or("unnamed")
                    )
                })?;
            set.insert(i, args);
        }
        Ok(())
    }

    /// Runs `lanes` at once ([`lanes`]): packs the per-step arguments of their launches
    /// here, then hands every lane to a thread. With `TEENY_RUNTIME_PROFILE` each node's time
    /// is what its own unit measured, and the replay's total is the wall time it took, not
    /// the sum of the units' times.
    fn replay_lanes(&self, device: &Device<'a, B>, lanes: &lanes::Lanes<'a, B>) -> Result<()> {
        let mut repacked = HashMap::new();
        let mut names = HashMap::new();
        for (l, lane) in lanes.lanes.iter().enumerate() {
            for (i, step) in lane.steps.iter().enumerate() {
                if let Step::Launch {
                    node,
                    launch,
                    repack,
                    ..
                } = step
                {
                    names
                        .entry(*node)
                        .or_insert_with(|| self.node_name(*node).unwrap_or("unnamed").to_string());
                    if let Some(args) = self.issue_args(*node, launch, repack.as_deref())? {
                        repacked.insert((l, i), args);
                    }
                }
            }
        }
        let started = Instant::now();
        lanes.run(device, &repacked, &names)?;
        if self.profile {
            for timing in lanes.timings() {
                Self::profile_add(&names[&timing.node], timing.end - timing.start);
            }
            Self::profile_add("(replay) total", started.elapsed());
        }
        Ok(())
    }

    /// Issues `steps` on `stream`.
    fn issue(
        &self,
        device: &Device<'a, B>,
        stream: &Stream<'a, B>,
        steps: &[Step<'a, B>],
    ) -> Result<()> {
        for step in steps {
            match step {
                Step::Zero { dst, bytes } => stream.zero(*dst, *bytes)?,
                Step::Launch {
                    what,
                    node,
                    program,
                    launch,
                    scratch,
                    repack,
                } => {
                    let cfg = program.launch_config(launch.grid);
                    let args = match self.issue_args(*node, launch, repack.as_deref())? {
                        Some(args) => args,
                        None => launch.args.clone(),
                    };
                    stream
                        .launch::<PackedKernel>(device, program, &cfg, args, *scratch)
                        .with_context(|| {
                            format!(
                                "{what} launch {} failed at node {node} ({}, grid={:?}, \
                                 shape={:?})",
                                launch.index,
                                self.node_name(*node).unwrap_or("unnamed"),
                                launch.grid,
                                self.nodes[*node].output_shape
                            )
                        })?;
                }
                Step::Copy2d {
                    src,
                    src_pitch,
                    dst,
                    dst_pitch,
                    width,
                    height,
                } => stream.copy_2d(*src, *src_pitch, *dst, *dst_pitch, *width, *height)?,
                #[cfg(feature = "training")]
                Step::Add { dst, src, words } => stream.add_f32(*dst, *src, *words)?,
                // One unit issues every step in order, so nothing waits for another.
                Step::Wait { .. } | Step::Signal { .. } => {
                    bail!("a schedule for one unit holds a Wait or Signal step")
                }
            }
        }
        Ok(())
    }
}

/// A whole training step of a [`RuntimeModel`], recorded once by
/// [`RuntimeModel::capture_training_step`] and replayed by
/// [`RuntimeModel::run_training_step`]: a forward pass, clearing every parameter
/// gradient, the backward pass from the seeded nodes, and an AdamW step.
///
/// As with a [`Capture`], every pointer is fixed when it is made: the forward pass
/// keeps every activation in a buffer of its own for the backward pass to read, and the
/// gradients flowing back have theirs. What changes from step to step is written to
/// device buffers before each replay: the inputs, the seed gradients, and AdamW's
/// hyperparameters with their bias corrections, which the recorded kernels read.
#[cfg(feature = "training")]
pub struct TrainingCapture<'a, B: Backend = crate::Backend> {
    capture: Capture<'a, B>,
    /// Each seeded node, and its seed gradient's buffer in `capture.buffers`.
    seeds: Vec<(usize, usize)>,
    /// AdamW's values for the step, in `capture.buffers`.
    hyper: usize,
}

#[cfg(feature = "training")]
impl<B: Backend> TrainingCapture<'_, B> {
    /// The nodes [`RuntimeModel::run_training_step`] returns, in that order.
    pub fn outputs(&self) -> &[usize] {
        self.capture.outputs()
    }

    /// The nodes [`RuntimeModel::run_training_step`] takes a seed gradient for, in that
    /// order.
    pub fn seeds(&self) -> Vec<usize> {
        self.seeds.iter().map(|&(node, _)| node).collect()
    }

    /// The row count this capture runs at.
    pub fn rows(&self) -> usize {
        self.capture.rows()
    }

    /// Kernel launches in a replay: forward, backward and optimizer together. Where a
    /// gradient reaches a node along two paths, the sum is a launch on CUDA too, and is
    /// not counted here.
    pub fn launches(&self) -> usize {
        self.capture.launches()
    }
}

#[cfg(feature = "training")]
impl<'a, B: Backend> BackendModel<'a, B> {
    /// Records a training step, for [`Self::run_training_step`] to replay: a forward
    /// pass returning `outputs`, [`Self::zero_grad`], a [`Self::backward`] from a seed
    /// gradient on each of `seeds`, and an AdamW step on every parameter with
    /// `optimizer`. A replay does what those calls do, in that order, and updates the
    /// model's own parameters, gradients and AdamW moments, so captured and uncaptured
    /// steps can be mixed.
    ///
    /// Plans the step at the current row count, and on CUDA records it as one CUDA
    /// graph. Nothing runs. Fails where those calls would: on a model not compiled for
    /// training, on an unloaded slot, on an op with no backward kernel that a gradient
    /// must pass, or on parameters that are not `f32`; and if a seed or an output is not
    /// a node of this model, or a node is seeded twice.
    pub fn capture_training_step(
        &mut self,
        device: &Device<'a, B>,
        outputs: &[usize],
        seeds: &[usize],
        optimizer: &AdamwCaptureProgram<B>,
    ) -> Result<TrainingCapture<'a, B>> {
        teeny_core::device::Device::make_current(device)?;
        self.ensure_trainable("capture_training_step")?;
        for (i, &seed) in seeds.iter().enumerate() {
            ensure!(
                seed < self.nodes.len(),
                "capture_training_step: seed node {seed} is not a node of this model, which \
                 has {}",
                self.nodes.len()
            );
            ensure!(
                !seeds[..i].contains(&seed),
                "capture_training_step: node {seed} is seeded twice"
            );
        }
        for (idx, node) in self.nodes.iter_mut().enumerate() {
            let dtype = node.dtype;
            let Some(op) = node.op.as_mut().filter(|op| !op.params.is_empty()) else {
                continue;
            };
            ensure!(
                matches!(dtype, DtypeRepr::F32),
                "the AdamW step updates f32 parameters, and node {idx}'s are {dtype:?}"
            );
            ensure_moments::<B>(device, op, dtype)?;
        }

        let plan = self.plan_forward(device, outputs, Activations::Keep)?;
        let mut steps = plan.steps;
        let mut buffers = plan.buffers;

        // zero_grad.
        for node in &self.nodes {
            let Some(op) = node.op.as_ref() else {
                continue;
            };
            for (grad, shape) in op.grads.iter().zip(&op.param_shapes) {
                steps.push(Step::Zero {
                    dst: ptr::<B>(grad),
                    bytes: buffer_words(shape.iter().product(), node.dtype) * 4,
                });
            }
        }

        // backward, from seed buffers that each replay fills.
        let mut grads: Vec<Option<RawPtr>> = vec![None; self.nodes.len()];
        let mut seed_buffers = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            let node = &self.nodes[seed];
            let buffer =
                zeroed_buffer::<B>(device, node.output_shape.iter().product(), node.dtype)?;
            grads[seed] = Some(ptr::<B>(&buffer));
            seed_buffers.push((seed, buffers.len()));
            buffers.push(buffer);
        }
        self.plan_backward(device, &plan.at, &mut grads, &mut buffers, &mut steps)?;

        // The AdamW step, reading its values from the buffer at `hyper`.
        let hyper = buffers.len();
        let hyper_buffer = device.buffer::<f32>(adamw_values(&AdamW::default(), 1).len())?;
        let hyper_ptr = ptr::<B>(&hyper_buffer);
        buffers.push(hyper_buffer);
        for (idx, node) in self.nodes.iter().enumerate() {
            let Some(op) = node.op.as_ref() else {
                continue;
            };
            for slot in 0..op.params.len() {
                let n: usize = op.param_shapes[slot].iter().product();
                if n == 0 {
                    continue;
                }
                let mut args = PackedArgs::default();
                args.visit_ptr(ptr::<B>(&op.params[slot]));
                args.visit_ptr(ptr::<B>(&op.grads[slot]));
                args.visit_ptr(ptr::<B>(&op.moments[slot].0));
                args.visit_ptr(ptr::<B>(&op.moments[slot].1));
                args.visit_ptr(hyper_ptr);
                args.visit_i32(n as i32);
                let grid = [n.div_ceil(optimizer.block_size) as u32, 1, 1];
                let program = B::narrow_program(Arc::clone(&optimizer.program));
                let cfg = program.launch_config(grid);
                let bytes = program.scratch_bytes(&cfg);
                let scratch = if bytes == 0 {
                    core::ptr::null_mut()
                } else {
                    let buffer = device.buffer::<f32>(bytes.div_ceil(4))?;
                    let p = ptr::<B>(&buffer);
                    buffers.push(buffer);
                    steps.push(Step::Zero { dst: p, bytes });
                    p
                };
                steps.push(Step::Launch {
                    repack: None,
                    what: "AdamW",
                    node: idx,
                    program,
                    launch: Launch {
                        index: slot,
                        grid,
                        args,
                    },
                    scratch,
                });
            }
        }

        let mut stream = <Stream<'a, B>>::new(device)?;
        let recording = self.record(device, &mut stream, &steps)?;
        Ok(TrainingCapture {
            capture: Capture {
                model: self.id,
                rows: self.rows,
                outputs: outputs.to_vec(),
                output_buffers: plan.output_buffers,
                buffers,
                steps,
                lanes: None,
                stream,
                recording,
                set_args: Default::default(),
                stats: plan.stats,
                memory: plan.memory,
            },
            seeds: seed_buffers,
            hyper,
        })
    }

    /// Replays `capture`: one training step with `inputs` fed in, `seeds` as the seed
    /// gradients of [`TrainingCapture::seeds`] in order, and AdamW's `hyper` (which may
    /// change from step to step, for a learning-rate schedule). Returns the outputs it
    /// was captured for, as the forward pass computed them, before the update.
    ///
    /// Counts an AdamW step, as [`Self::adamw_step`] does, for the bias correction.
    /// Afterwards [`Self::read_param_grad_f32`] reads this step's gradients.
    ///
    /// The checks are [`Self::run_captured_feeds`]'s, and a seed must be the size of its
    /// node's output. Each fails before anything runs.
    pub fn run_training_step(
        &mut self,
        device: &Device<'a, B>,
        capture: &mut TrainingCapture<'a, B>,
        inputs: &[&[f32]],
        seeds: &[&[f32]],
        hyper: &AdamW,
    ) -> Result<Vec<Vec<f32>>> {
        teeny_core::device::Device::make_current(device)?;
        ensure!(
            capture.capture.model == self.id,
            "this capture was recorded by another model; replay it with that one"
        );
        ensure!(
            capture.capture.rows == self.rows,
            "this capture was recorded at {} rows and the model now runs {}; capture again, \
             or `set_rows({})` to replay it",
            capture.capture.rows,
            self.rows,
            capture.capture.rows
        );
        let feeds: Vec<Feed<'_>> = inputs.iter().map(|d| Feed::Copy(d)).collect();
        self.check_runnable(&feeds)?;
        ensure!(
            seeds.len() == capture.seeds.len(),
            "run_training_step takes {} seed gradient(s), for nodes {:?}; got {}",
            capture.seeds.len(),
            capture.seeds(),
            seeds.len()
        );
        for (&(node, _), data) in capture.seeds.iter().zip(seeds) {
            let n = &self.nodes[node];
            let words = data_words(n.output_shape.iter().product(), n.dtype);
            ensure!(
                data.len() == words,
                "the seed gradient for node {node} ({}) has {} words, but its output holds \
                 {words} (shape {:?})",
                self.display_name(node),
                data.len(),
                n.output_shape
            );
        }

        for (&idx, data) in self.feeds.iter().zip(inputs) {
            self.nodes[idx]
                .output
                .as_mut()
                .ok_or_else(|| anyhow!("input node {idx} holds no buffer"))?
                .to_device(data)?;
        }
        for (&(_, buffer), data) in capture.seeds.iter().zip(seeds) {
            if !data.is_empty() {
                capture.capture.buffers[buffer].to_device(data)?;
            }
        }
        self.optim_step += 1;
        capture.capture.buffers[capture.hyper].to_device(&adamw_values(hyper, self.optim_step))?;

        self.replay(device, &capture.capture, &[])?
            .into_iter()
            .map(Value::into_host)
            .collect()
    }
}

/// Running a compiled model, whatever the backend: what a caller needs to load its
/// weights, feed it, run it, and capture a run to replay.
///
/// [`RuntimeModel`] implements it. On CUDA a capture is a CUDA graph; on RISC-V and x86
/// capturing records nothing and a replay is an ordinary run with its buffers fixed.
pub trait GraphModel<'a, B: Backend = crate::Backend> {
    /// A recorded run, from [`Self::capture`].
    type Captured;

    /// The `Input` nodes [`Self::run`] takes a feed for, in that order.
    fn feed_nodes(&self) -> &[usize];
    /// [`Self::feed_nodes`]' names, for [`Self::run_named`].
    fn feed_names(&self) -> Vec<String>;
    /// The shape node `idx` produces at the current row count.
    fn output_shape(&self, idx: usize) -> &[usize];
    /// Fills parameter slot `param_idx` of node `node_idx`.
    fn load_param_f32(&mut self, node_idx: usize, param_idx: usize, data: &[f32]) -> Result<()>;
    /// Fills every slot that reads `Input` node `input_idx`, an imported weight.
    fn load_operand_f32(&mut self, input_idx: usize, data: &[f32]) -> Result<()>;
    /// Runs one forward pass and returns `outputs`, in order.
    fn run(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[&[f32]],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>>;
    /// [`Self::run`], with the feeds given by name.
    fn run_named(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[(&str, &[f32])],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>>;
    /// Records a forward pass that returns `outputs`, to replay with
    /// [`Self::run_captured`].
    fn capture(&mut self, device: &Device<'a, B>, outputs: &[usize]) -> Result<Self::Captured>;
    /// Replays `captured` with `inputs`, returning the outputs it was captured for.
    fn run_captured(
        &mut self,
        device: &Device<'a, B>,
        captured: &Self::Captured,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>>;
}

impl<'a, B: Backend> GraphModel<'a, B> for BackendModel<'a, B> {
    type Captured = Capture<'a, B>;

    fn feed_nodes(&self) -> &[usize] {
        BackendModel::feed_nodes(self)
    }
    fn feed_names(&self) -> Vec<String> {
        BackendModel::feed_names(self)
    }
    fn output_shape(&self, idx: usize) -> &[usize] {
        BackendModel::output_shape(self, idx)
    }
    fn load_param_f32(&mut self, node_idx: usize, param_idx: usize, data: &[f32]) -> Result<()> {
        BackendModel::load_param_f32(self, node_idx, param_idx, data)
    }
    fn load_operand_f32(&mut self, input_idx: usize, data: &[f32]) -> Result<()> {
        BackendModel::load_operand_f32(self, input_idx, data)
    }
    fn run(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[&[f32]],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        BackendModel::run(self, device, inputs, outputs)
    }
    fn run_named(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[(&str, &[f32])],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        BackendModel::run_named(self, device, inputs, outputs)
    }
    fn capture(&mut self, device: &Device<'a, B>, outputs: &[usize]) -> Result<Capture<'a, B>> {
        BackendModel::capture(self, device, outputs)
    }
    fn run_captured(
        &mut self,
        device: &Device<'a, B>,
        captured: &Capture<'a, B>,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        BackendModel::run_captured(self, device, captured, inputs)
    }
}

/// AdamW's hyperparameters, as PyTorch's `torch.optim.AdamW` takes them. The default
/// is PyTorch's.
#[cfg(feature = "training")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamW {
    /// Learning rate.
    pub lr: f32,
    /// Decay rate of the first moment.
    pub beta1: f32,
    /// Decay rate of the second moment.
    pub beta2: f32,
    /// Added to the second moment's square root, for stability.
    pub eps: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
}

#[cfg(feature = "training")]
impl Default for AdamW {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-2,
        }
    }
}

/// Gives `op` AdamW's two moments per parameter slot, starting at zero, unless it has
/// them already.
#[cfg(feature = "training")]
fn ensure_moments<'a, B: Backend>(
    device: &Device<'a, B>,
    op: &mut NodeOp<'a, B>,
    dtype: DtypeRepr,
) -> Result<()> {
    if op.moments.len() < op.params.len() {
        op.moments = op
            .param_shapes
            .iter()
            .map(|ps| {
                let n: usize = ps.iter().product();
                Ok((
                    zeroed_buffer::<B>(device, n, dtype)?,
                    zeroed_buffer::<B>(device, n, dtype)?,
                ))
            })
            .collect::<Result<_>>()?;
    }
    Ok(())
}

/// The values an AdamW kernel reads at step `t` (counting from 1), in the order
/// teeny-kernels' `adamw_hyper` lays out `AdamwStepFromDevice`'s buffer: the step size,
/// the square root of the second bias correction, then `beta1`, `beta2`, `eps`,
/// `weight_decay` and `lr`.
#[cfg(feature = "training")]
fn adamw_values(hyper: &AdamW, t: u32) -> [f32; 7] {
    let t = t as i32;
    let bias_correction1 = 1.0 - hyper.beta1.powi(t);
    let bias_correction2 = 1.0 - hyper.beta2.powi(t);
    [
        hyper.lr / bias_correction1,
        bias_correction2.sqrt(),
        hyper.beta1,
        hyper.beta2,
        hyper.eps,
        hyper.weight_decay,
        hyper.lr,
    ]
}

/// teeny-kernels' `AdamwStep` kernel, compiled and loaded for [`RuntimeModel::adamw_step`].
#[cfg(feature = "training")]
pub struct AdamwProgram<B: Backend = crate::Backend> {
    program: SharedProgram<'static, B>,
    block_size: usize,
}

#[cfg(feature = "training")]
impl<B: Backend> AdamwProgram<B> {
    /// Loads the kernel at `path`, as [`crate::compile_kernel`] returned it for
    /// `AdamwStep::new(block_size)`. `block_size` must be the one it was built with,
    /// since each program instance updates that many elements.
    pub fn load(path: &str, block_size: usize) -> Result<Self> {
        ensure!(block_size > 0, "an AdamW block size of 0 updates nothing");
        Ok(Self {
            program: B::load_program::<PackedKernel>(path)
                .map(Arc::new)
                .with_context(|| format!("loading the AdamW kernel at {path}"))?,
            block_size,
        })
    }
}

/// teeny-kernels' `AdamwStepFromDevice` kernel, compiled and loaded for
/// [`RuntimeModel::capture_training_step`]. It reads its hyperparameters from a device
/// buffer, so a recorded step can change them from one replay to the next.
#[cfg(feature = "training")]
pub struct AdamwCaptureProgram<B: Backend = crate::Backend> {
    program: SharedProgram<'static, B>,
    block_size: usize,
}

#[cfg(feature = "training")]
impl<B: Backend> AdamwCaptureProgram<B> {
    /// Loads the kernel at `path`, as [`crate::compile_kernel`] returned it for
    /// `AdamwStepFromDevice::new(block_size)`. `block_size` must be the one it was built
    /// with, since each program instance updates that many elements.
    pub fn load(path: &str, block_size: usize) -> Result<Self> {
        ensure!(block_size > 0, "an AdamW block size of 0 updates nothing");
        Ok(Self {
            program: B::load_program::<PackedKernel>(path)
                .map(Arc::new)
                .with_context(|| format!("loading the AdamW kernel at {path}"))?,
            block_size,
        })
    }
}

#[cfg(feature = "training")]
impl<'a, B: Backend> BackendModel<'a, B> {
    /// Whether the model was compiled for training ([`LoweringMode::Training`]), with a
    /// backward kernel per op that has one and a gradient per parameter slot.
    pub fn is_trainable(&self) -> bool {
        self.training
    }

    fn ensure_trainable(&self, what: &str) -> Result<()> {
        ensure!(
            self.training,
            "{what} needs a model compiled for training; this one was compiled for \
             inference. Compile it with `LoweringMode::Training`"
        );
        Ok(())
    }

    /// Runs one forward pass, as [`Self::run`] does, and holds every activation
    /// afterwards for [`Self::backward`]. Any other run, or [`Self::set_rows`],
    /// releases them.
    pub fn forward_train(
        &mut self,
        device: &Device<'a, B>,
        inputs: &[&[f32]],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        teeny_core::device::Device::make_current(device)?;
        self.ensure_trainable("forward_train")?;
        let feeds: Vec<Feed<'_>> = inputs.iter().map(|d| Feed::Copy(d)).collect();
        self.run_inner(device, &feeds, outputs, true)
    }

    /// Clears every parameter gradient. Call it before each [`Self::backward`]:
    /// whether a backward kernel adds into its slot or overwrites it is the kernel's
    /// to decide.
    pub fn zero_grad(&mut self) -> Result<()> {
        self.ensure_trainable("zero_grad")?;
        for node in &mut self.nodes {
            let dtype = node.dtype;
            let Some(op) = node.op.as_mut() else {
                continue;
            };
            for (grad, shape) in op.grads.iter_mut().zip(&op.param_shapes) {
                let words = buffer_words(shape.iter().product(), dtype);
                grad.to_device(&vec![0.0; words])?;
            }
        }
        Ok(())
    }

    /// The gradient of parameter slot `param_idx` of node `node_idx`, as the last
    /// [`Self::backward`] calls left it.
    pub fn read_param_grad_f32(&self, node_idx: usize, param_idx: usize) -> Result<Vec<f32>> {
        self.ensure_trainable("read_param_grad_f32")?;
        let node = self
            .nodes
            .get(node_idx)
            .ok_or_else(|| anyhow!("node {node_idx} is not in this model"))?;
        let op = node
            .op
            .as_ref()
            .ok_or_else(|| anyhow!("node {node_idx} is an Input placeholder"))?;
        let (grad, shape) = op
            .grads
            .get(param_idx)
            .zip(op.param_shapes.get(param_idx))
            .ok_or_else(|| {
                anyhow!(
                    "node {node_idx} has {} parameter slot(s), not {}",
                    op.grads.len(),
                    param_idx + 1
                )
            })?;
        read_words::<B>(grad, data_words(shape.iter().product(), node.dtype))
    }

    /// Propagates gradients back from `seeds`, each an output node and the gradient
    /// of the loss with respect to it, and writes each parameter's gradient to its
    /// slot ([`Self::read_param_grad_f32`]). A node whose output reaches the loss
    /// along several paths gets their sum.
    ///
    /// Reads the activations of the last [`Self::forward_train`], and fails if they
    /// are gone or if a seed is not the size of its node's output.
    pub fn backward(&mut self, device: &Device<'a, B>, seeds: &[(usize, &[f32])]) -> Result<()> {
        teeny_core::device::Device::make_current(device)?;
        self.ensure_trainable("backward")?;
        ensure!(
            self.kept,
            "backward reads the activations of a forward_train, and none are held: call \
             forward_train first (any other run, or set_rows, releases them)"
        );
        let mut buffers: Vec<Buffer<'a, B, f32>> = Vec::new();
        let mut grads: Vec<Option<RawPtr>> = vec![None; self.nodes.len()];
        for &(idx, data) in seeds {
            let node = self
                .nodes
                .get(idx)
                .ok_or_else(|| anyhow!("seed node {idx} is not in this model"))?;
            let elems: usize = node.output_shape.iter().product();
            let words = data_words(elems, node.dtype);
            ensure!(
                data.len() == words,
                "the seed gradient for node {idx} ({}) has {} words, but its output holds \
                 {words} (shape {:?})",
                self.display_name(idx),
                data.len(),
                node.output_shape
            );
            ensure!(grads[idx].is_none(), "node {idx} is seeded twice");
            let mut buffer = zeroed_buffer::<B>(device, elems, node.dtype)?;
            if !data.is_empty() {
                buffer.to_device(data)?;
            }
            grads[idx] = Some(ptr::<B>(&buffer));
            buffers.push(buffer);
        }

        // The activations the last forward_train kept.
        let at: Vec<RawPtr> = self
            .nodes
            .iter()
            .map(|n| n.output.as_ref().map_or(core::ptr::null_mut(), ptr::<B>))
            .collect();
        let mut steps = Vec::new();
        self.plan_backward(device, &at, &mut grads, &mut buffers, &mut steps)?;

        let stream = match self.train_stream.take() {
            Some(stream) => stream,
            None => <Stream<'a, B>>::new(device)?,
        };
        let result = self
            .issue(device, &stream, &steps)
            .and_then(|()| stream.synchronize());
        self.train_stream = Some(stream);
        // The steps read `buffers`, so they are dropped only once the stream is done.
        drop(buffers);
        result
    }

    /// Lays out the backward pass from the nodes `grads` holds a gradient for, reading
    /// each node's activation at `at`: the backward launches in reverse topological
    /// order, and the sums where a node's gradient arrives along several paths. Each
    /// parameter's gradient goes to its slot.
    ///
    /// The buffers the steps use are pushed onto `buffers`, every one cleared by a step
    /// of its own, so the same steps can be issued again.
    fn plan_backward(
        &self,
        device: &Device<'a, B>,
        at: &[RawPtr],
        grads: &mut [Option<RawPtr>],
        buffers: &mut Vec<Buffer<'a, B, f32>>,
        steps: &mut Vec<Step<'a, B>>,
    ) -> Result<()> {
        // A cleared buffer of `words` words, its pointer, and the step that clears it.
        let mut cleared = |words: usize, steps: &mut Vec<Step<'a, B>>| -> Result<RawPtr> {
            let buffer = device.buffer::<f32>(words)?;
            let p = ptr::<B>(&buffer);
            buffers.push(buffer);
            steps.push(Step::Zero {
                dst: p,
                bytes: words * 4,
            });
            Ok(p)
        };

        // Whether a node has parameters, or reaches one through its inputs: a gradient
        // arriving at such a node must go on through its backward kernel.
        let mut trains = vec![false; self.nodes.len()];
        for &idx in &self.topo {
            let own = self.nodes[idx]
                .op
                .as_ref()
                .is_some_and(|op| !op.params.is_empty());
            trains[idx] = own || self.parents[idx].iter().any(|&p| trains[p]);
        }

        for &idx in self.topo.iter().rev() {
            let Some(grad_ptr) = grads[idx] else {
                continue;
            };
            let node = &self.nodes[idx];
            let Some(op) = node.op.as_ref() else {
                continue;
            };
            let Some(backward) = op.backward.as_ref() else {
                // Dropping the gradient is right when nothing at or before this node trains,
                // when its output is a bool or an integer (a comparison, say), which no
                // gradient flows through, or when the op is a step function whose gradient
                // is zero (ceil, floor, sign). Otherwise the parameters before it would
                // silently stop training.
                let float = matches!(
                    node.dtype,
                    DtypeRepr::F16 | DtypeRepr::BF16 | DtypeRepr::F32 | DtypeRepr::F64
                );
                ensure!(
                    !(trains[idx] && float) || op.runtime_op.has_zero_gradient(),
                    "node {idx} ({}) has no backward kernel, so the parameters at or before \
                     it would get no gradient. Give its op a backward kernel in the lowering",
                    self.display_name(idx)
                );
                continue;
            };
            let output_shape = node.output_shape.as_slice();
            let out_ptr = at[idx];
            ensure!(
                !out_ptr.is_null(),
                "node {idx} holds no activation for backward to read"
            );
            let parents = &self.parents[idx];
            let act_inputs: Vec<(RawPtr, &[usize])> = parents
                .iter()
                .map(|&p| (at[p], self.nodes[p].output_shape.as_slice()))
                .collect();
            let input_shapes: Vec<&[usize]> = act_inputs.iter().map(|(_, s)| *s).collect();
            op.runtime_op
                .check_backward_shapes(&input_shapes, output_shape)
                .map_err(|e| anyhow!("node {idx} ({}) backward: {e}", self.display_name(idx)))?;

            let input_grad_ptrs: Vec<RawPtr> = parents
                .iter()
                .map(|&p| {
                    let parent = &self.nodes[p];
                    let words = buffer_words(parent.output_shape.iter().product(), parent.dtype);
                    cleared(words, steps)
                })
                .collect::<Result<_>>()?;
            let param_ptrs: Vec<RawPtr> = op.params.iter().map(ptr::<B>).collect();
            let param_grad_ptrs: Vec<RawPtr> = op.grads.iter().map(ptr::<B>).collect();

            // A kernel that reads dy through TMA needs its rows 16-byte aligned: give
            // it a padded copy when the natural stride falls short.
            let natural = output_shape.last().copied().unwrap_or(1);
            let required = op.runtime_op.backward_grad_output_row_stride(output_shape);
            let n_rows = output_shape.iter().product::<usize>() / natural.max(1);
            let dy = if required > natural && n_rows > 0 {
                let words = buffer_words(n_rows * required, node.dtype);
                let padded = cleared(words, steps)?;
                steps.push(Step::Copy2d {
                    src: grad_ptr,
                    src_pitch: natural * 4,
                    dst: padded,
                    dst_pitch: required * 4,
                    width: natural * 4,
                    height: n_rows,
                });
                padded
            } else {
                grad_ptr
            };

            // An output with no elements adds nothing to any gradient.
            if !output_shape.contains(&0) {
                let n_launches = op.runtime_op.n_backward_launches();
                for launch_idx in 0..n_launches {
                    let mut args = PackedArgs::default();
                    let grid = if n_launches == 1 {
                        op.runtime_op.pack_backward_args(
                            &act_inputs,
                            &param_ptrs,
                            out_ptr,
                            output_shape,
                            dy,
                            required as i32,
                            &input_grad_ptrs,
                            &param_grad_ptrs,
                            &mut args,
                        );
                        op.runtime_op.backward_grid(&input_shapes, output_shape)
                    } else {
                        op.runtime_op.pack_backward_args_for_launch(
                            launch_idx,
                            &act_inputs,
                            &param_ptrs,
                            out_ptr,
                            output_shape,
                            dy,
                            required as i32,
                            &input_grad_ptrs,
                            &param_grad_ptrs,
                            &mut args,
                        );
                        op.runtime_op.backward_grid_for_launch(
                            launch_idx,
                            &input_shapes,
                            output_shape,
                        )
                    };
                    // An empty input has no gradient to write; its buffer stays zero.
                    if grid.contains(&0) {
                        continue;
                    }
                    let cfg = backward.launch_config(grid);
                    let bytes = backward.scratch_bytes(&cfg);
                    let scratch = if bytes == 0 {
                        core::ptr::null_mut()
                    } else {
                        cleared(bytes.div_ceil(4), steps)?
                    };
                    steps.push(Step::Launch {
                        repack: None,
                        what: "backward",
                        node: idx,
                        program: Arc::clone(backward),
                        launch: Launch {
                            index: launch_idx,
                            grid,
                            args,
                        },
                        scratch,
                    });
                }
            }

            // Hand each parent its gradient, or add it to the one another path gave it.
            for (&p, grad) in parents.iter().zip(input_grad_ptrs) {
                match grads[p] {
                    Some(existing) => {
                        let parent = &self.nodes[p];
                        steps.push(Step::Add {
                            dst: existing,
                            src: grad,
                            words: buffer_words(parent.output_shape.iter().product(), parent.dtype),
                        });
                    }
                    None => grads[p] = Some(grad),
                }
            }
        }
        Ok(())
    }

    /// Updates every parameter by one AdamW step from its gradient, with `kernel`
    /// (teeny-kernels' `AdamwStep`). The moments start at zero on the first step, and
    /// the step count, for bias correction, is the model's.
    pub fn adamw_step(
        &mut self,
        device: &Device<'a, B>,
        kernel: &AdamwProgram<B>,
        hyper: &AdamW,
    ) -> Result<()> {
        teeny_core::device::Device::make_current(device)?;
        self.ensure_trainable("adamw_step")?;
        self.optim_step += 1;
        let [step_size, bias_corr2_sqrt, ..] = adamw_values(hyper, self.optim_step);

        for (idx, node) in self.nodes.iter_mut().enumerate() {
            let dtype = node.dtype;
            let Some(op) = node.op.as_mut() else {
                continue;
            };
            if op.params.is_empty() {
                continue;
            }
            ensure!(
                matches!(dtype, DtypeRepr::F32),
                "adamw_step updates f32 parameters, and node {idx}'s are {dtype:?}"
            );
            ensure_moments::<B>(device, op, dtype)?;
            for i in 0..op.params.len() {
                let n: usize = op.param_shapes[i].iter().product();
                if n == 0 {
                    continue;
                }
                let mut args = PackedArgs::default();
                args.visit_ptr(ptr::<B>(&op.params[i]));
                args.visit_ptr(ptr::<B>(&op.grads[i]));
                args.visit_ptr(ptr::<B>(&op.moments[i].0));
                args.visit_ptr(ptr::<B>(&op.moments[i].1));
                args.visit_i32(n as i32);
                args.visit_f32(step_size);
                args.visit_f32(bias_corr2_sqrt);
                args.visit_f32(hyper.beta1);
                args.visit_f32(hyper.beta2);
                args.visit_f32(hyper.eps);
                args.visit_f32(hyper.weight_decay);
                args.visit_f32(hyper.lr);
                let grid = [n.div_ceil(kernel.block_size) as u32, 1, 1];
                let program = B::narrow_program(Arc::clone(&kernel.program));
                let cfg = program.launch_config(grid);
                device
                    .launch(&*program, &cfg, args)
                    .with_context(|| format!("AdamW step failed at node {idx}, slot {i}"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Pins, glob_matches};

    #[test]
    fn test_glob_star_matches_any_run_of_characters() {
        assert!(glob_matches("*linear*", "layers.3.linear_q"));
        assert!(glob_matches("*linear*", "linear"));
        assert!(glob_matches("lm_head", "lm_head"));
        assert!(glob_matches("layers.*.mlp", "layers.12.mlp"));
        assert!(glob_matches("*", ""));
        assert!(!glob_matches("lm_head", "lm_head.bias"));
        assert!(!glob_matches("*linear", "linear_q"));
        assert!(!glob_matches("a*b*c", "acb"));
        // The suffix must not reuse characters the middle matched.
        assert!(!glob_matches("*ab*ba", "aba"));
    }

    #[test]
    fn test_pins_parse_pairs_and_the_first_match_wins() {
        let pins = Pins::parse(" *linear*=a100 , lm_head = x100,*=x100").unwrap();
        assert_eq!(pins.unit_for("layers.0.linear_q"), Some("a100"));
        assert_eq!(pins.unit_for("lm_head"), Some("x100"));
        assert_eq!(pins.unit_for("#7"), Some("x100"));
        assert!(Pins::parse("").unwrap().is_empty());
    }

    #[test]
    fn test_pins_without_an_equals_sign_say_how_to_write_one() {
        let err = Pins::parse("*linear*").unwrap_err().to_string();
        assert!(
            err.contains("`*linear*`") && err.contains("<node pattern>=<unit>"),
            "{err}"
        );
        assert!(Pins::parse("=a100").is_err());
    }
}
