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

//! A device-generic graph executor: runs a lowered `teeny-core` [`Graph`] on whichever backend
//! [`teeny_runtime`] was built for (`cuda`, or `riscv` under `qemu-riscv64`), so the same model
//! can be checked for numerical agreement across backends.
//!
//! Unlike `teeny_cuda::model::CudaModel` this is deliberately simple -- every node's output
//! buffer is allocated once at load time, kernels are launched one at a time through
//! [`teeny_core::device::Device::launch`], and there is no graph capture or optimisation -- since
//! its purpose is cross-backend correctness rather than speed.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use teeny_core::device::Device as _;
use teeny_core::device::buffer::Buffer as _;
use teeny_core::device::program::{ArgVisitor, Kernel, KernelArgs};
use teeny_core::graph::{DtypeRepr, Graph, Shape};
use teeny_core::model::{Lowering, LoweringMode, RawPtr, RuntimeOp};
use teeny_runtime::{Buffer, Device, Program, Target};

use crate::ExecKernel;

/// The [`teeny_runtime`] backend this module runs on, re-exported so callers can open a
/// device and resolve a target without depending on teeny-runtime directly.
pub use teeny_runtime as runtime;

/// One recorded kernel argument -- see [`PackedArgs`].
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Default)]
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

/// Every DAG node's concrete shape at `rows` rows, for the nodes the graph maps to.
///
/// Inputs take `rows` for their unknown dimensions; every other node applies its own
/// shape rule ([`teeny_core::graph::infer_output_shape`]) to its inputs' concrete
/// shapes. Filling unknowns with `rows` node by node instead would be wrong for any
/// op downstream of one whose row count is not the input's -- a linear after a
/// regroup to `rows * heads`, say, would get `rows`.
fn concrete_dag_shapes(graph: &Graph, graph_to_dag: &[usize], rows: usize) -> HashMap<usize, Vec<usize>> {
    let mut shapes: Vec<Shape> = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let shape = if node.inputs.is_empty() {
            node.shape.clone()
        } else {
            let inputs: Vec<&Shape> = node.inputs.iter().map(|&i| &shapes[i]).collect();
            teeny_core::graph::infer_output_shape(&node.op, &inputs)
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
    (n_elems * dtype_bytes(dtype)).div_ceil(4).max(1)
}

/// Allocates a zero-filled buffer of `n_elems` elements of `dtype`. Storage is always `f32`
/// words (rounded up), since kernels only ever see the raw pointer.
fn zeroed_buffer<'a>(
    device: &Device<'a>,
    n_elems: usize,
    dtype: DtypeRepr,
) -> Result<Buffer<'a, f32>> {
    let words = (n_elems * dtype_bytes(dtype)).div_ceil(4).max(1);
    let mut buf = device.buffer::<f32>(words)?;
    // A device memset where the backend has one, rather than copying zeros: every
    // parameter comes through here, gigabytes of them for a large model.
    teeny_runtime::zero_fill(&mut buf, &vec![0.0f32; words])?;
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
#[derive(Default)]
struct BufferPool<'a> {
    /// Free buffers by their real capacity in words, smallest key first, so a request
    /// can be served by the smallest buffer that already fits.
    free: BTreeMap<usize, Vec<Buffer<'a, f32>>>,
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

impl<'a> BufferPool<'a> {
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
    fn acquire(&mut self, device: &Device<'a>, words: usize, zero: bool) -> Result<(Buffer<'a, f32>, usize)> {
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
            if zero {
                teeny_runtime::zero_fill(&mut buf, self.zeros(words))?;
            }
            return Ok((buf, capacity));
        }
        self.allocated_words += words;
        self.live_words += words;
        self.peak_words = self.peak_words.max(self.live_words);
        let mut buf = device.buffer::<f32>(words)?;
        teeny_runtime::zero_fill(&mut buf, self.zeros(words))?;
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

    /// Orders the free buffers so they are handed out lowest address first, once a run
    /// has taken back everything the last one kept. A run that asks for the same sizes
    /// in the same order then gets the same buffers as the run before, where the order
    /// the last run happened to release them in moved every activation from one step to
    /// the next, and a CUDA step graph had to patch most of its nodes.
    fn settle(&mut self) {
        for bufs in self.free.values_mut() {
            bufs.sort_unstable_by_key(|b| std::cmp::Reverse(ptr(b) as usize));
        }
    }

    /// Takes a buffer back, filed under the capacity `acquire` reported for it.
    fn release(&mut self, capacity: usize, buf: Buffer<'a, f32>) {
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
    /// Device memory of this backend, `words` long, read in place: an output of another
    /// run or an engine's own buffer. Nothing crosses to the host.
    Device(*const f32, usize),
}

fn ptr(buf: &Buffer<'_, f32>) -> RawPtr {
    buf.as_device_ptr() as RawPtr
}

/// A padded output buffer, for ops whose kernel writes rows with a stride wider than the
/// tight output layout (see [`RuntimeOp::forward_output_row_stride`]).
struct Padded<'a> {
    buf: Buffer<'a, f32>,
    natural_stride: usize,
    required_stride: usize,
    n_rows: usize,
}

struct Node<'a> {
    /// `None` for `Input` placeholder nodes.
    op: Option<NodeOp<'a>>,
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
    output: Option<Buffer<'a, f32>>,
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
    /// Whether the node is a view into its first input ([`RuntimeOp::view_offset`]):
    /// no buffer, no launch.
    view: bool,
}

struct NodeOp<'a> {
    /// The op's name, for the profile.
    kind: String,
    program: Rc<Program<'static, PackedKernel>>,
    /// The op's alternate library, for launches it prefers it for.
    alternate: Option<Rc<Program<'static, PackedKernel>>>,
    runtime_op: Arc<dyn RuntimeOp>,
    params: Vec<Buffer<'a, f32>>,
    param_shapes: Vec<Vec<usize>>,
    padded: Option<Padded<'a>>,
    /// Whether the output buffer must be zeroed before the kernel runs
    /// (`!RuntimeOp::writes_whole_output`).
    zero_output: bool,
}

/// A lowered graph compiled for, and loaded onto, the [`teeny_runtime`] backend, with every
/// buffer pre-allocated for a fixed `batch_size`.
pub struct RuntimeModel<'a> {
    nodes: Vec<Node<'a>>,
    parents: Vec<Vec<usize>>,
    topo: Vec<usize>,
    names: HashMap<usize, String>,
    trace: bool,
    profile: bool,
    /// What the last run cost in activation buffers.
    buffers: BufferStats,
    /// Inputs this run passes in place ([`Feed::Borrow`]): input node to the
    /// caller's memory, which the kernels read instead of the node's buffer.
    borrowed: HashMap<usize, RawPtr>,
    /// Activation buffers, kept from one run to the next: a model step is dozens of
    /// runs, and a pool per run allocated and freed every node's buffer every time.
    /// Shared with other models by [`Self::share_pool`].
    pool: Rc<std::cell::RefCell<BufferPool<'a>>>,
    /// The row count the model was compiled for, which sized every buffer.
    max_rows: usize,
    /// The row count runs use now; see [`Self::set_rows`].
    rows: usize,
    /// The graph and its mapping onto the DAG, to re-resolve shapes for a new row
    /// count ([`concrete_dag_shapes`]).
    graph: Graph,
    graph_to_dag: Vec<usize>,
}

thread_local! {
    /// Compiled artifact path to loaded program, for every model this thread compiles:
    /// a model built as one graph per layer has the same kernels in every layer, and
    /// loading them once per model cost 8 ms a node, 10 s for Inkling-2-Mini.
    static PROGRAMS: std::cell::RefCell<HashMap<String, Rc<Program<'static, PackedKernel>>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// The program at `path`, loaded on first use by this thread.
fn loaded_program(path: &str) -> Result<Rc<Program<'static, PackedKernel>>> {
    // Per device as well as per path: a model split across two GPUs loads the same
    // kernels into each one's context, and a program cannot launch in another's.
    let key = format!("{}:{path}", teeny_runtime::current_device_key());
    if let Some(p) = PROGRAMS.with(|m| m.borrow().get(&key).cloned()) {
        return Ok(p);
    }
    let p = Rc::new(
        teeny_runtime::load_program::<PackedKernel>(path).with_context(|| format!("loading {path}"))?,
    );
    PROGRAMS.with(|m| m.borrow_mut().insert(key, Rc::clone(&p)));
    Ok(p)
}

impl<'a> RuntimeModel<'a> {
    /// Every op node in run order as `(node, name, parents, native library)`, for
    /// analysing a schedule offline: the name is the recorded one or `#<node>`, the
    /// parents are DAG node indices (inputs included), and the library is set for ops
    /// that launch a prebuilt one ([`teeny_core::model::RuntimeOp::native_library`]).
    pub fn dag(&self) -> Vec<(usize, String, Vec<usize>, Option<String>)> {
        self.topo
            .iter()
            .filter_map(|&idx| {
                let op = self.nodes[idx].op.as_ref()?;
                let name = self.names.get(&idx).cloned().unwrap_or_else(|| format!("#{idx}"));
                let lib = op.runtime_op.native_library().map(|p| p.to_string_lossy().into_owned());
                Some((idx, name, self.parents[idx].clone(), lib))
            })
            .collect()
    }

    /// Which DAG node each graph node lowered to, as the lowering reported it.
    pub fn graph_to_dag(&self) -> &[usize] {
        &self.graph_to_dag
    }

    /// Lowers `graph`, compiles every op's forward kernel for `target`, and allocates all
    /// parameter and activation buffers on `device` for `batch_size`.
    pub fn compile<'l, L: Lowering<'l>>(
        device: &Device<'a>,
        graph: &Graph,
        lowering: &L,
        mode: LoweringMode,
        target: &Target,
        batch_size: usize,
        force: bool,
    ) -> Result<Self> {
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

        let dag_shapes = concrete_dag_shapes(graph, &graph_to_dag, batch_size);
        let mut shapes: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut nodes: Vec<Option<Node<'a>>> = (0..n).map(|_| None).collect();

        for &idx in &topo {
            let op = op_dag.node(idx).value.as_ref();
            let raw_output_shape = dag_shapes
                .get(&idx)
                .cloned()
                .unwrap_or_else(|| resolve_shape(op.output_shape(), batch_size));
            let dtype = op.output_dtype();

            let Some(runtime_op) = op.runtime_op().filter(|_| !op.is_input()) else {
                let n_elems: usize = raw_output_shape.iter().product();
                let words = buffer_words(n_elems, dtype);
                // An input holds its buffer for the whole run: the feed is written
                // before the first launch and read whenever its consumers come up. It
                // is allocated at the first feed that copies, since a caller that feeds
                // device memory in place never needs it: a model passing its KV caches
                // that way held a dead copy of each, as large as the cache.
                shapes[idx] = raw_output_shape.clone();
                nodes[idx] = Some(Node {
                    op: None,
                    output_shape: raw_output_shape,
                    graph_shape: op.output_shape().clone(),
                    max_words: words,
                    output: None,
                    words,
                    // An input's buffer is its own, never from the pool.
                    capacity: words,
                    last_reader: None,
                    dtype,
                    view: false,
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
            let t_lookup = Instant::now();
            let path = match runtime_op.native_library() {
                Some(lib) => lib.to_string_lossy().into_owned(),
                None => teeny_runtime::compile_kernel(&ExecKernel(op), target, force, false)
                    .with_context(|| format!("compiling node {idx} ({})", op.name()))?,
            };
            Self::profile_add("\0compile:lookup", t_lookup.elapsed());
            let t_program = Instant::now();
            let mem_before = std::env::var_os("TEENY_RUNTIME_MEMTRACE").and(teeny_runtime::memory());
            let program = loaded_program(&path)?;
            if let (Some((b, _)), Some((a, _))) = (mem_before, teeny_runtime::memory())
                && b.saturating_sub(a) > (16 << 20)
            {
                eprintln!("memtrace: loading {} took {} MiB", op.name(), (b - a) >> 20);
            }
            let alternate = match runtime_op.alternate_native_library() {
                Some(lib) => Some(loaded_program(&lib.to_string_lossy())?),
                None => match runtime_op.alternate_kernel() {
                    Some((name, source)) => {
                        let kernel = crate::exec_kernel::SourceKernel { name, source };
                        let path = teeny_runtime::compile_kernel(&kernel, target, force, false)
                            .with_context(|| format!("compiling node {idx}'s alternate ({})", op.name()))?;
                        Some(loaded_program(&path)?)
                    }
                    None => None,
                },
            };
            Self::profile_add("\0compile:program", t_program.elapsed());

            let param_shapes = runtime_op.param_shapes(&parent_shapes, &output_shape);
            if let Some((b, _)) = std::env::var_os("TEENY_RUNTIME_MEMTRACE").and(teeny_runtime::memory()) {
                let want: usize = param_shapes.iter().map(|s| s.iter().product::<usize>() * 4).sum();
                if want > (16 << 20) {
                    eprintln!("memtrace: {} params {} MiB, {} MiB free before", op.name(), want >> 20, b >> 20);
                }
            }
            let mut params = Vec::with_capacity(param_shapes.len());
            for (pi, ps) in param_shapes.iter().enumerate() {
                let mut buf = zeroed_buffer(device, ps.iter().product(), dtype)?;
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
                    buf: zeroed_buffer(device, n_rows * required_stride, dtype)?,
                    natural_stride,
                    required_stride,
                    n_rows,
                })
            } else {
                None
            };

            let view = runtime_op.view_offset(&parent_shapes).is_some();
            shapes[idx] = output_shape.clone();
            nodes[idx] = Some(Node {
                op: Some(NodeOp {
                    zero_output: padded.is_some() || !runtime_op.writes_whole_output(),
                    kind: op.name().to_string(),
                    program,
                    alternate,
                    runtime_op,
                    params,
                    param_shapes,
                    padded,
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
                view,
            });
        }

        // When each node is read for the last time, so a buffer can go back in the pool
        // as soon as nothing needs it. A node nobody reads keeps its buffer, which is
        // what makes a terminal output readable after the run.
        let mut nodes: Vec<Node<'a>> = nodes
            .into_iter()
            .map(|n| n.expect("every node visited"))
            .collect();
        for (step, &idx) in topo.iter().enumerate() {
            for &parent in &parents[idx] {
                nodes[parent].last_reader = Some(step);
            }
        }
        // A view's readers read its input's buffer, so the input lives as long as the
        // view does, and for good when nothing reads the view (a terminal output).
        // Backwards, so a view of a view passes it all the way down.
        for &idx in topo.iter().rev() {
            if !nodes[idx].view {
                continue;
            }
            let base = parents[idx][0];
            nodes[base].last_reader = match (nodes[base].last_reader, nodes[idx].last_reader) {
                (Some(b), Some(v)) => Some(b.max(v)),
                _ => None,
            };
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
            pool: Rc::new(std::cell::RefCell::new(BufferPool::default())),
            max_rows: batch_size,
            rows: batch_size,
            graph: {
                Self::profile_add("\0compile:total", t_compile.elapsed());
                graph.clone()
            },
            graph_to_dag,
        })
    }

    /// Every node's name (or index) and current concrete shape, in run order, for
    /// comparing how two builds of a graph resolve.
    pub fn node_shapes(&self) -> Vec<(String, Vec<usize>)> {
        self.topo
            .iter()
            .map(|&i| {
                let name = self.node_name(i).map_or_else(|| format!("#{i}"), str::to_string);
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
    /// Takes its activation buffers from `other`'s pool from now on, rather than a pool
    /// of its own: for models on one device that run one after another, as a model's
    /// layers do. A run's buffers go back to the pool as it finishes with them, and the
    /// outputs it keeps for its caller go back at the start of its next run, so they
    /// stay untouched however many other models run in between.
    ///
    /// Each pool keeps the most its model ever held, so 24 layers with pools of their
    /// own held 24 layers' worth of activations where one at a time is used: a 5070 Ti
    /// ran out of memory reading 128-token prompt chunks at a 96K context.
    pub fn share_pool(&mut self, other: &RuntimeModel<'a>) {
        self.pool = Rc::clone(&other.pool);
    }

    /// Stops zeroing outputs before their ops run, for a model whose every kernel
    /// stores each element of its output (padded outputs excepted, which keep
    /// their zeroing). An op declares this itself with
    /// [`RuntimeOp::writes_whole_output`]; this is for a caller that knows it of a
    /// whole model, as a model's own tests can establish, rather than op by op.
    ///
    /// A decoded token's fills were 40% of its CUDA graph's nodes and a tenth of its
    /// GPU time. An op that accumulates into its output reads whatever the buffer
    /// last held instead of zeros once this is set.
    pub fn assume_whole_outputs(&mut self) {
        for node in self.nodes.iter_mut() {
            if let Some(op) = node.op.as_mut()
                && op.padded.is_none()
            {
                op.zero_output = false;
            }
        }
    }

    /// of its weights, serves any row count up to the one it was built for. Inputs are
    /// fed, and outputs read, at the new shapes.
    ///
    /// Fails, leaving the row count as it was, if `rows` is out of range, or if an op
    /// would change its parameters' shapes or writes a padded output, since neither
    /// can follow a new row count.
    pub fn set_rows(&mut self, rows: usize) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "rows {rows} is outside 1..={} this model was compiled for",
            self.max_rows
        );
        if rows == self.rows {
            return Ok(());
        }
        // Resolve every node first, and commit only if all of them can follow.
        let dag_shapes = concrete_dag_shapes(&self.graph, &self.graph_to_dag, rows);
        let mut shapes: Vec<Vec<usize>> = vec![Vec::new(); self.nodes.len()];
        let mut words: Vec<usize> = vec![0; self.nodes.len()];
        for &idx in &self.topo {
            let node = &self.nodes[idx];
            let raw = dag_shapes
                .get(&idx)
                .cloned()
                .unwrap_or_else(|| resolve_shape(&node.graph_shape, rows));
            let shape = match &node.op {
                None => raw,
                Some(op) => {
                    let parent_shapes: Vec<&[usize]> =
                        self.parents[idx].iter().map(|&p| shapes[p].as_slice()).collect();
                    let shape = op.runtime_op.compute_concrete_output_shape(&parent_shapes, &raw);
                    ensure!(
                        op.runtime_op.param_shapes(&parent_shapes, &shape) == op.param_shapes,
                        "node {idx}'s parameters change shape with the row count, so it \
                         cannot run at {rows} rows"
                    );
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

    /// What a run would cost in activation buffers, without running or allocating.
    ///
    /// Walks the same order `run` does and makes the same pool decisions, counting
    /// words instead of asking the device for them. That makes it an exact answer to
    /// "would this model's activations fit", which is otherwise only learnable by
    /// trying: the peak depends on the pool matching sizes exactly, not just on the
    /// graph's liveness.
    pub fn planned_buffer_stats(&self, outputs: &[usize]) -> BufferStats {
        let pinned = self.pinned(outputs);
        // Free capacities and how many of each, mirroring the pool's best fit.
        let mut free: BTreeMap<usize, usize> = BTreeMap::new();
        let mut held: Vec<Option<usize>> = vec![None; self.nodes.len()];
        let mut stats = BufferStats::default();
        let mut live_words = 0usize;

        for (step, &idx) in self.topo.iter().enumerate() {
            if self.nodes[idx].op.is_some() && !self.nodes[idx].view {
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

    /// Every named parameter slot as `(safetensors key, node_idx, param_idx)` -- same naming as
    /// `teeny_cuda::model::LoadedModel::param_info_named`.
    pub fn param_info_named(&self) -> impl Iterator<Item = (String, usize, usize)> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .flat_map(move |(node_idx, node)| {
                let entries: Vec<(String, usize, usize)> =
                    match (&node.op, self.names.get(&node_idx)) {
                        (Some(op), Some(node_name)) => {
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
        Ok(())
    }

    /// A parameter's storage as writable host memory, when the backend keeps
    /// buffers in host memory ([`teeny_runtime::host_slice`]): a loader can then fill
    /// it in place, from any thread, instead of handing values to
    /// [`Self::load_param_f32`].
    pub fn param_host_slice(&mut self, node_idx: usize, param_idx: usize) -> Result<Option<&mut [f32]>> {
        let op = self.nodes[node_idx]
            .op
            .as_mut()
            .ok_or_else(|| anyhow!("node {node_idx} is an Input placeholder"))?;
        let buf = op
            .params
            .get_mut(param_idx)
            .ok_or_else(|| anyhow!("node {node_idx} has no param at index {param_idx}"))?;
        Ok(teeny_runtime::host_slice(buf))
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
    /// The nodes whose buffers a run keeps for its caller: `outputs`, and for a view
    /// among them the input it lies in.
    fn pinned(&self, outputs: &[usize]) -> BTreeSet<usize> {
        let mut pinned = BTreeSet::new();
        for &idx in outputs {
            let mut at = idx;
            pinned.insert(at);
            while self.nodes[at].view {
                at = self.parents[at][0];
                pinned.insert(at);
            }
        }
        pinned
    }

    /// Where node `idx`'s output lies: its own buffer, a borrowed feed, or for a view
    /// its input's at the view's offset.
    fn node_ptr(&self, idx: usize) -> Result<RawPtr> {
        if let Some(borrowed) = self.borrowed.get(&idx) {
            return Ok(*borrowed);
        }
        let node = &self.nodes[idx];
        if node.view {
            let base = self.parents[idx][0];
            let shapes = [self.nodes[base].output_shape.as_slice()];
            let offset = node
                .op
                .as_ref()
                .and_then(|op| op.runtime_op.view_offset(&shapes))
                .ok_or_else(|| anyhow!("view node {idx} has no offset"))?;
            let at = self.node_ptr(base)?;
            // Safety: the view lies within its input's buffer (`view_offset`'s contract).
            return Ok(unsafe { (at as *mut f32).add(offset) } as RawPtr);
        }
        Ok(ptr(self.buffer(idx)?))
    }

    fn buffer(&self, idx: usize) -> Result<&Buffer<'a, f32>> {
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
        let mut out = vec![0.0f32; buffer_words(n, node.dtype)];
        self.buffer(idx)?.to_host(&mut out)?;
        Ok(out)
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
    static PROFILE: OnceLock<Mutex<HashMap<String, (u64, std::time::Duration)>>> = OnceLock::new();
    let mut map = PROFILE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if name == "\0dump" {
        if let Some(path) = std::env::var_os("TEENY_RUNTIME_PROFILE") {
            let mut rows: Vec<_> = map.iter().collect();
            rows.sort_by(|a, b| b.1.1.cmp(&a.1.1));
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

    /// [`Self::run_feeds`] with every input copied.
    pub fn run(
        &mut self,
        device: &Device<'a>,
        inputs: &[&[f32]],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let feeds: Vec<Feed<'_>> = inputs.iter().map(|d| Feed::Copy(d)).collect();
        self.run_feeds(device, &feeds, outputs)
    }

    /// Runs one forward pass. `inputs` are matched to `Input` nodes in topological order;
    /// returns the outputs of the nodes in `outputs`, in that order.
    ///
    /// A [`Feed::Borrow`] input is read by the kernels where it is, for this run only,
    /// when the backend's kernels can read host memory ([`teeny_runtime::KERNELS_READ_HOST_MEMORY`]);
    /// elsewhere it is copied like a [`Feed::Copy`].
    pub fn run_feeds(
        &mut self,
        device: &Device<'a>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let run_started = Instant::now();
        self.launch_all(device, inputs, outputs)?;
        let read_started = Instant::now();
        let out = outputs
            .iter()
            .map(|&idx| self.read_output_f32(idx))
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

    /// [`Self::run_feeds`] without reading the outputs back: each output's device
    /// pointer and length in f32s, valid until this model runs again. The launches are
    /// only queued, so a caller reading the memory must wait for them first
    /// ([`teeny_runtime::read_words`] does).
    pub fn run_feeds_device(
        &mut self,
        device: &Device<'a>,
        inputs: &[Feed<'_>],
        outputs: &[usize],
    ) -> Result<Vec<(*const f32, usize)>> {
        let run_started = Instant::now();
        self.launch_all(device, inputs, outputs)?;
        if self.profile {
            Self::profile_add("(run) total", run_started.elapsed());
        }
        outputs
            .iter()
            .map(|&idx| {
                let node = &self.nodes[idx];
                let n: usize = node.output_shape.iter().product();
                Ok((self.node_ptr(idx)? as *const f32, n))
            })
            .collect()
    }

    /// Uploads `inputs` and queues every node's kernels, keeping `outputs`' buffers.
    fn launch_all(&mut self, device: &Device<'a>, inputs: &[Feed<'_>], outputs: &[usize]) -> Result<()> {
        let run_started = Instant::now();
        let mut input_cursor = 0usize;
        self.borrowed.clear();
        for &idx in &self.topo {
            if self.nodes[idx].op.is_none() {
                let feed = inputs
                    .get(input_cursor)
                    .ok_or_else(|| anyhow!("too few inputs: needed >{input_cursor}"))?;
                match *feed {
                    Feed::Device(data, len) => {
                        let words: usize = self.nodes[idx].output_shape.iter().product();
                        ensure!(
                            len == words,
                            "input node {idx}: device feed of {len} values, expected {words}"
                        );
                        self.borrowed.insert(idx, data as RawPtr);
                    }
                    Feed::Borrow(data) if teeny_runtime::KERNELS_READ_HOST_MEMORY => {
                        let words: usize = self.nodes[idx].output_shape.iter().product();
                        ensure!(
                            data.len() == words,
                            "input node {idx}: borrowed {} values, expected {words}",
                            data.len()
                        );
                        self.borrowed.insert(idx, data.as_ptr() as RawPtr);
                    }
                    Feed::Copy(data) | Feed::Borrow(data) => {
                        let node = &mut self.nodes[idx];
                        if node.output.is_none() {
                            // Sized for the most rows the model was compiled for, not
                            // the rows this run uses: later runs may feed more.
                            let words = node.max_words.max(1);
                            let mut buf = device.buffer::<f32>(words)?;
                            teeny_runtime::zero_fill(&mut buf, &vec![0.0f32; words])?;
                            node.output = Some(buf);
                        }
                        let buffer = node
                            .output
                            .as_mut()
                            .ok_or_else(|| anyhow!("input node {idx} holds no buffer"))?;
                        buffer.to_device(data)?;
                    }
                }
                input_cursor += 1;
            }
        }

        if self.trace {
            eprintln!("inputs uploaded: {:.2?}", run_started.elapsed());
        }
        if self.profile {
            Self::profile_add("(run) inputs", run_started.elapsed());
        }
        // Anything the caller asks for is kept, whatever reads it; everything else goes
        // back in the pool once the last node that reads it has run.
        let pinned = self.pinned(outputs);
        let shared = Rc::clone(&self.pool);
        let mut pool = shared.borrow_mut();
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
        pool.settle();

        let total = self.topo.len();
        for step in 0..total {
            let idx = self.topo[step];
            let started = Instant::now();
            if self.nodes[idx].op.is_some() && !self.nodes[idx].view {
                let words = self.nodes[idx].words;
                let zero = self.nodes[idx].op.as_ref().is_none_or(|op| op.zero_output);
                let (buffer, capacity) = pool.acquire(device, words, zero)?;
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
                // The op's type too: nodes of one name can run different kernels
                // (one layer's experts in NVFP4, another's in MXFP8).
                let kind = self.nodes[idx].op.as_ref().map_or("input", |op| op.kind.as_str());
                Self::profile_add(&format!("{name} [{kind}]"), started.elapsed());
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
        drop(pool);
        if self.trace {
            eprintln!(
                "buffers: {} handed out, {} reused, {:.2} MiB allocated, {:.2} MiB peak",
                self.buffers.acquired,
                self.buffers.reused,
                (self.buffers.allocated_words * 4) as f64 / (1 << 20) as f64,
                (self.buffers.peak_words * 4) as f64 / (1 << 20) as f64,
            );
        }
        Ok(())
    }

    /// Launches node `idx`'s kernel(s). Returns `None` for an `Input` node, and otherwise the
    /// de-padded output rows when the kernel wrote to a padded buffer (for the caller to copy
    /// into the node's output buffer).
    fn launch_node(&self, device: &Device<'a>, idx: usize) -> Result<Option<Option<Vec<f32>>>> {
        let node = &self.nodes[idx];
        let Some(op) = node.op.as_ref() else {
            return Ok(None);
        };
        // A view runs nothing: its readers find its input's buffer.
        if node.view {
            return Ok(Some(None));
        }

        let act_inputs: Vec<(RawPtr, &[usize])> = self.parents[idx]
            .iter()
            .map(|&p| {
                (
                    self.node_ptr(p).unwrap_or(core::ptr::null_mut()),
                    self.nodes[p].output_shape.as_slice(),
                )
            })
            .collect();
        let input_shapes: Vec<&[usize]> = act_inputs.iter().map(|(_, s)| *s).collect();
        let param_ptrs: Vec<RawPtr> = op.params.iter().map(ptr).collect();
        let (out_ptr, row_stride) = match &op.padded {
            Some(p) => (ptr(&p.buf), p.required_stride),
            None => {
                let buffer = node.output.as_ref().ok_or_else(|| {
                    anyhow!("node {idx} holds no buffer to write its output into")
                })?;
                (
                    ptr(buffer),
                    op.runtime_op.forward_output_row_stride(&node.output_shape),
                )
            }
        };

        let program = match &op.alternate {
            Some(alt) if op.runtime_op.prefer_alternate(&node.output_shape) => alt,
            _ => &op.program,
        };
        let n_launches = op.runtime_op.n_launches();
        for launch_idx in 0..n_launches {
            let mut args = PackedArgs::default();
            let grid = if n_launches == 1 {
                op.runtime_op.pack_args(
                    &act_inputs,
                    &param_ptrs,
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
                    &param_ptrs,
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
            if grid.contains(&0) {
                if self.trace {
                    eprintln!(
                        "skipped node {idx} ({}): empty grid {grid:?} for shape {:?}",
                        self.node_name(idx).unwrap_or("unnamed"),
                        node.output_shape
                    );
                }
                continue;
            }
            let cfg = teeny_runtime::launch_config_grid(grid, program);
            let launched = Instant::now();
            let result = device.launch(program, &cfg, args);
            if self.profile {
                Self::profile_add("(launch) driver call", launched.elapsed());
            }
            result.with_context(|| {
                format!(
                    "launch {launch_idx}/{n_launches} failed at node {idx} ({}, grid={grid:?}, \
                         shape={:?})",
                    self.node_name(idx).unwrap_or("unnamed"),
                    node.output_shape
                )
            })?;
        }

        let Some(p) = &op.padded else {
            return Ok(Some(None));
        };
        let unpad = Instant::now();
        let mut padded = vec![0.0f32; p.n_rows * p.required_stride];
        p.buf.to_host(&mut padded)?;
        if self.profile {
            Self::profile_add("(unpad) read back", unpad.elapsed());
        }
        Ok(Some(Some(
            padded
                .chunks(p.required_stride)
                .flat_map(|row| &row[..p.natural_stride])
                .copied()
                .collect(),
        )))
    }
}

impl Drop for RuntimeModel<'_> {
    fn drop(&mut self) {
        if self.profile {
            Self::profile_add("\0dump", std::time::Duration::ZERO);
        }
    }
}
