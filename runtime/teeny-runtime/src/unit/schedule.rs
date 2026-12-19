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

//! Ops on units of several memory domains, with copies between them (teenygrad#391).
//!
//! [`Schedule::build`] takes [`Task`]s in a topological order, each an op on one unit, and lays
//! them out as steps:
//!
//! - Where a task reads a value from another memory domain (a feed, which is host memory, read
//!   by a GPU; a GPU's output read by a CPU), a **copy** into a buffer in the reader's domain
//!   comes first. The copy is a step of the *destination* unit, and every reader in that
//!   domain shares its buffer. The buffer is allocated when the schedule is built.
//! - A **feed** a host-domain unit reads is passed in place: its pointer goes into the packed
//!   arguments at each run. A device-domain unit never gets a host pointer; it reads a copy.
//! - Then the task's **launch**, on its own unit.
//!
//! A copy into a GPU is `cuMemcpyHtoDAsync` on the stream its kernels run on, so the kernel
//! after it waits for it on the GPU. A copy out of a GPU blocks the host in
//! `cuEventSynchronize` on an event recorded after the GPU's earlier work.
//!
//! Tasks whose ops take parameters (weights) or launch more than once, or whose outputs are
//! padded, are refused: a schedule here is for checking one domain's result against
//! another's, not yet for running a model across domains.

use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow, ensure};
use teeny_core::device::topology::MemoryDomain;
use teeny_core::model::{ExecutableOp, RawPtr, RuntimeOp};

use super::{ProgramId, Unit, UnitBuffer, Units};
use crate::model::PackedArgs;

/// Where a task reads an input from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Feed `i` of [`Schedule::run`], host memory.
    Feed(usize),
    /// The output of an earlier task.
    Task(usize),
}

/// One op of a schedule, run on one unit.
pub struct Task<'o> {
    /// The op, as a lowering produced it.
    pub op: &'o dyn ExecutableOp,
    /// The unit it runs on, as an index into the [`Units`] given to [`Schedule::build`].
    pub unit: usize,
    /// What it reads, in the op's input order.
    pub inputs: Vec<Source>,
    /// The shape of its output.
    pub output_shape: Vec<usize>,
}

/// Where a launch finds a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    /// A feed, read in place by a host-domain unit.
    Feed(usize),
    /// A buffer of the schedule.
    Buffer(usize),
}

/// One step of a schedule.
enum Step {
    /// Copy `words` from `from` into buffer `to`, a buffer of unit `unit`.
    Copy {
        unit: usize,
        from: Slot,
        to: usize,
        words: usize,
    },
    /// Launch task `task`.
    Launch { task: usize },
}

/// A task, ready to launch.
struct Planned {
    unit: usize,
    op: Arc<dyn RuntimeOp>,
    program: ProgramId,
    inputs: Vec<(Slot, Vec<usize>)>,
    output: usize,
    output_shape: Vec<usize>,
}

/// Tasks on units of several domains, with the copies between them; see the module docs.
pub struct Schedule<'u, 'a> {
    units: &'u Units<'a>,
    tasks: Vec<Planned>,
    steps: Vec<Step>,
    /// Each buffer, and the unit that owns it.
    buffers: Vec<(usize, UnitBuffer<'a>)>,
    /// The input pointers each task's launch got in the last run.
    last_inputs: Vec<Vec<RawPtr>>,
    /// The launches, as one CUDA graph, once [`Self::lower_to_cuda_graph`] made it.
    #[cfg(feature = "cuda")]
    graph: Option<cuda_graph::CudaGraph>,
}

/// Whether [`Schedule::pack`] waits for the units that wrote a task's inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    ForOtherUnits,
    /// The inputs' writers are ordered before the launch some other way (a graph's edges).
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "only a CUDA graph waits so")
    )]
    No,
}

impl<'u, 'a> Schedule<'u, 'a> {
    /// Compiles each task for its unit and lays the tasks out, with a copy before each read
    /// across domains. `feed_shapes` are the shapes of the feeds [`Self::run`] takes.
    ///
    /// Fails for a task that reads a later task, or reads across two device domains (two
    /// GPUs), or whose op takes parameters, launches more than once or pads its output.
    pub fn build(
        units: &'u Units<'a>,
        tasks: &[Task<'_>],
        feed_shapes: &[Vec<usize>],
    ) -> Result<Self> {
        let mut schedule = Self {
            units,
            tasks: Vec::with_capacity(tasks.len()),
            steps: Vec::new(),
            buffers: Vec::new(),
            last_inputs: vec![Vec::new(); tasks.len()],
            #[cfg(feature = "cuda")]
            graph: None,
        };
        // The copy of each value into each domain, made once and shared by every reader there.
        let mut copies: Vec<(Source, MemoryDomain, usize)> = Vec::new();
        for (index, task) in tasks.iter().enumerate() {
            let unit = schedule.unit(task.unit)?;
            let name = task.op.name();
            let op = task
                .op
                .runtime_op()
                .ok_or_else(|| anyhow!("task {index} ({name}) runs no kernel"))?;
            let input_shapes: Vec<Vec<usize>> = task
                .inputs
                .iter()
                .map(|source| match *source {
                    Source::Feed(i) => feed_shapes.get(i).cloned().ok_or_else(|| {
                        anyhow!(
                            "task {index} ({name}) reads feed {i}, of {}",
                            feed_shapes.len()
                        )
                    }),
                    Source::Task(t) if t < index => Ok(schedule.tasks[t].output_shape.clone()),
                    Source::Task(t) => Err(anyhow!(
                        "task {index} ({name}) reads task {t}, which doesn't come before it"
                    )),
                })
                .collect::<Result<_>>()?;
            let shapes: Vec<&[usize]> = input_shapes.iter().map(Vec::as_slice).collect();
            ensure!(
                op.param_shapes(&shapes, &task.output_shape).is_empty(),
                "task {index} ({name}) takes parameters, which a unit schedule doesn't give yet"
            );
            ensure!(
                op.n_launches() == 1,
                "task {index} ({name}) launches {} kernels; a unit schedule runs one per task",
                op.n_launches()
            );
            let words = op.forward_output_row_elems(&task.output_shape);
            ensure!(
                op.forward_output_row_stride(&task.output_shape) == words,
                "task {index} ({name}) pads its output rows, which a unit schedule doesn't yet"
            );
            let program = unit
                .compile(task.op, false)
                .with_context(|| format!("task {index} ({name})"))?;

            let domain = unit.domain();
            let mut inputs = Vec::with_capacity(task.inputs.len());
            for (source, shape) in task.inputs.iter().zip(input_shapes) {
                let (from, from_domain) = match *source {
                    Source::Feed(i) => (Slot::Feed(i), MemoryDomain::Host),
                    Source::Task(t) => {
                        let producer = &schedule.tasks[t];
                        let from_domain = schedule.unit(producer.unit)?.domain();
                        (Slot::Buffer(producer.output), from_domain)
                    }
                };
                let slot = if from_domain == domain {
                    from
                } else {
                    ensure!(
                        from_domain == MemoryDomain::Host || domain == MemoryDomain::Host,
                        "task {index} ({name}) on {domain:?} reads a value in {from_domain:?}; \
                         a copy between two devices isn't supported"
                    );
                    let existing = copies
                        .iter()
                        .find(|(s, d, _)| s == source && *d == domain)
                        .map(|(_, _, buffer)| *buffer);
                    let buffer = match existing {
                        Some(buffer) => buffer,
                        None => {
                            let words = shape.iter().product();
                            let buffer = schedule.alloc(task.unit, words)?;
                            schedule.steps.push(Step::Copy {
                                unit: task.unit,
                                from,
                                to: buffer,
                                words,
                            });
                            copies.push((*source, domain, buffer));
                            buffer
                        }
                    };
                    Slot::Buffer(buffer)
                };
                inputs.push((slot, shape));
            }
            let rows: usize = task.output_shape.iter().product::<usize>() / words.max(1);
            let output = schedule.alloc(task.unit, rows * words)?;
            schedule.tasks.push(Planned {
                unit: task.unit,
                op,
                program,
                inputs,
                output,
                output_shape: task.output_shape.clone(),
            });
            schedule.steps.push(Step::Launch { task: index });
        }
        Ok(schedule)
    }

    /// Records every launch into one CUDA graph, with a CUDA stream per unit, which
    /// [`Self::run`] then replays in place of the launches (teenygrad#392). A task waits, in
    /// the graph, for the tasks on other streams whose outputs it reads, and nothing else, so
    /// two units' tasks with no edge between them run at once.
    ///
    /// Each run still copies the feeds into the GPU first, on the legacy default stream,
    /// which the graph's streams wait for.
    ///
    /// Refused unless every task runs on a GPU unit, and every copy is a feed's into a GPU
    /// (the graph has no host steps), and for a kernel that needs scratch.
    #[cfg(feature = "cuda")]
    pub fn lower_to_cuda_graph(&mut self) -> Result<()> {
        use teeny_cuda::device::event::{CudaEvent, StreamRef, stream_wait_event};
        use teeny_cuda::device::stream::CudaStream;

        for step in &self.steps {
            match *step {
                Step::Copy { unit, from, .. } => ensure!(
                    matches!(from, Slot::Feed(_))
                        && matches!(self.unit(unit)?.domain(), MemoryDomain::Device(_)),
                    "a CUDA graph's schedule copies only feeds into the GPU, and this one copies \
                     a task's output between domains"
                ),
                Step::Launch { task } => {
                    let unit = self.unit(self.tasks[task].unit)?;
                    ensure!(
                        matches!(unit.domain(), MemoryDomain::Device(_)),
                        "task {task} runs on {} ({}), in {:?}; a CUDA graph holds GPU tasks only",
                        unit.info().id,
                        unit.info().name,
                        unit.domain()
                    );
                }
            }
        }
        ensure!(
            !self.tasks.is_empty(),
            "a schedule with no tasks has nothing to record"
        );

        // A stream per unit, in the order the units' first tasks come; the first unit's is the
        // one the graph is captured and launched on.
        let mut units: Vec<usize> = Vec::new();
        let mut lane = Vec::with_capacity(self.tasks.len());
        for task in &self.tasks {
            let at = match units.iter().position(|&u| u == task.unit) {
                Some(at) => at,
                None => {
                    units.push(task.unit);
                    units.len() - 1
                }
            };
            lane.push(at);
        }
        let mut streams = units
            .iter()
            .map(|_| CudaStream::try_new())
            .collect::<Result<Vec<_>>>()?;
        // Events are made before the capture, which can't make them: the fork, one per task
        // and one per joining stream.
        let fork = CudaEvent::new()?;
        let done = (0..self.tasks.len())
            .map(|_| CudaEvent::new())
            .collect::<Result<Vec<_>>>()?;
        let joins = (1..streams.len())
            .map(|_| CudaEvent::new())
            .collect::<Result<Vec<_>>>()?;
        let packed = (0..self.tasks.len())
            .map(|task| self.pack(task, &[], Wait::No))
            .collect::<Result<Vec<_>>>()?;

        streams[0].begin_capture()?;
        let recorded = (|| -> Result<()> {
            let (origin, others) = streams.split_first().expect("a stream per unit");
            fork.record(StreamRef::Capture(origin))?;
            for stream in others {
                stream_wait_event(StreamRef::Capture(stream), &fork)?;
            }
            for (task, (args, _)) in packed.into_iter().enumerate() {
                let planned = &self.tasks[task];
                let stream = &streams[lane[task]];
                for (slot, _) in &planned.inputs {
                    let Slot::Buffer(buffer) = *slot else {
                        continue;
                    };
                    let producer = self.tasks.iter().position(|t| t.output == buffer);
                    if let Some(producer) = producer.filter(|&p| lane[p] != lane[task]) {
                        stream_wait_event(StreamRef::Capture(stream), &done[producer])?;
                    }
                }
                self.unit(planned.unit)?
                    .launch_on_cuda_stream(
                        stream,
                        planned.program,
                        planned.op.grid(&planned.output_shape),
                        args,
                    )
                    .with_context(|| format!("recording task {task}"))?;
                done[task].record(StreamRef::Capture(stream))?;
            }
            for (stream, join) in others.iter().zip(&joins) {
                join.record(StreamRef::Capture(stream))?;
                stream_wait_event(StreamRef::Capture(origin), join)?;
            }
            Ok(())
        })();
        if let Err(err) = recorded {
            streams[0].abandon_capture();
            return Err(err);
        }
        let exec = streams[0]
            .end_capture()
            .context("instantiating the schedule's CUDA graph")?;
        self.graph = Some(cuda_graph::CudaGraph { streams, exec });
        Ok(())
    }

    /// The CUDA streams [`Self::lower_to_cuda_graph`] recorded on, or 0 before it has.
    #[cfg(feature = "cuda")]
    pub fn cuda_streams(&self) -> usize {
        self.graph.as_ref().map_or(0, |graph| graph.streams.len())
    }

    /// The copies the schedule makes each run.
    pub fn copies(&self) -> usize {
        self.steps
            .iter()
            .filter(|step| matches!(step, Step::Copy { .. }))
            .count()
    }

    /// The input pointers task `task`'s launch got in the last [`Self::run`].
    pub fn last_inputs(&self, task: usize) -> &[RawPtr] {
        &self.last_inputs[task]
    }

    /// Runs every step with `feeds`, and returns task `output`'s output.
    pub fn run(&mut self, feeds: &[&[f32]], output: usize) -> Result<Vec<f32>> {
        ensure!(
            output < self.tasks.len(),
            "the schedule has {} tasks, so no task {output}",
            self.tasks.len()
        );
        let result = self.issue(feeds);
        #[cfg(feature = "cuda")]
        if let Some(graph) = &self.graph {
            // The copies into the GPU ran on the legacy default stream, which the streams the
            // graph launches on wait for.
            let result = result.and_then(|()| graph.replay());
            for unit in self.units.iter() {
                unit.finish()?;
            }
            result?;
            return self.read(output);
        }
        // Every copy into a device reads a feed or a host buffer, which must outlive it.
        for unit in self.units.iter() {
            unit.finish()?;
        }
        result?;
        self.read(output)
    }

    /// Task `output`'s output, copied to the host.
    fn read(&self, output: usize) -> Result<Vec<f32>> {
        let task = &self.tasks[output];
        let (unit, buffer) = &self.buffers[task.output];
        let mut out = vec![0.0; task.output_shape.iter().product()];
        self.unit(*unit)?.copy_to_host(buffer, &mut out)?;
        Ok(out)
    }

    /// Issues every step; [`Self::run`] waits for them.
    fn issue(&mut self, feeds: &[&[f32]]) -> Result<()> {
        for step in 0..self.steps.len() {
            match self.steps[step] {
                Step::Copy {
                    unit,
                    from,
                    to,
                    words,
                } => self.copy(unit, from, to, words, feeds)?,
                #[cfg(feature = "cuda")]
                Step::Launch { .. } if self.graph.is_some() => {}
                Step::Launch { task } => self.launch(task, feeds)?,
            }
        }
        Ok(())
    }

    /// Copies `words` from `from` into buffer `to`, of unit `unit`, across domains.
    fn copy(
        &mut self,
        unit: usize,
        from: Slot,
        to: usize,
        words: usize,
        feeds: &[&[f32]],
    ) -> Result<()> {
        let dst_unit = self.unit(unit)?;
        match from {
            Slot::Feed(i) => {
                let feed = feeds
                    .get(i)
                    .ok_or_else(|| anyhow!("the schedule reads feed {i}, of {}", feeds.len()))?;
                ensure!(
                    feed.len() >= words,
                    "feed {i} has {} words, and the schedule copies {words}",
                    feed.len()
                );
                // SAFETY: the feed outlives `run`, which finishes every unit before returning.
                unsafe { dst_unit.copy_from_host(&mut self.buffers[to].1, &feed[..words]) }
            }
            Slot::Buffer(b) => {
                let src_unit = self.unit(self.buffers[b].0)?;
                let (src, dst) = two(&mut self.buffers, b, to);
                if src_unit.domain() == MemoryDomain::Host {
                    // The producer is a CPU unit: its work must be done before the copy reads it.
                    src_unit.finish()?;
                    let host = src
                        .1
                        .host_slice()
                        .ok_or_else(|| anyhow!("a host-domain buffer has no host memory"))?;
                    // SAFETY: the schedule's own buffer outlives `run`, which finishes every
                    // unit before returning, and nothing writes it after its producer.
                    unsafe { dst_unit.copy_from_host(&mut dst.1, &host[..words]) }
                } else {
                    let host = dst
                        .1
                        .host_slice()
                        .ok_or_else(|| anyhow!("a host-domain buffer has no host memory"))?;
                    src_unit.copy_to_host(&src.1, &mut host[..words])
                }
            }
        }
    }

    /// Packs task `task`'s arguments, its feeds' pointers patched in, and queues it.
    fn launch(&mut self, task: usize, feeds: &[&[f32]]) -> Result<()> {
        let (args, pointers) = self.pack(task, feeds, Wait::ForOtherUnits)?;
        let planned = &self.tasks[task];
        self.unit(planned.unit)?
            .queue(
                planned.program,
                planned.op.grid(&planned.output_shape),
                args,
            )
            .with_context(|| format!("task {task}"))?;
        self.last_inputs[task] = pointers;
        Ok(())
    }

    /// Task `task`'s arguments, its feeds' pointers patched in, and its input pointers.
    /// `wait` says whether to wait for the units that wrote its inputs.
    fn pack(&self, task: usize, feeds: &[&[f32]], wait: Wait) -> Result<(PackedArgs, Vec<RawPtr>)> {
        let planned = &self.tasks[task];
        let mut pointers = Vec::with_capacity(planned.inputs.len());
        for (slot, _) in &planned.inputs {
            pointers.push(match *slot {
                Slot::Feed(i) => {
                    let feed = feeds
                        .get(i)
                        .ok_or_else(|| anyhow!("task {task} reads feed {i}, of {}", feeds.len()))?;
                    feed.as_ptr().cast_mut().cast()
                }
                Slot::Buffer(b) => {
                    let (owner, buffer) = &self.buffers[b];
                    // A CPU input is complete once its unit has finished what it queued.
                    if *owner != planned.unit && wait == Wait::ForOtherUnits {
                        self.unit(*owner)?.finish()?;
                    }
                    buffer.as_raw_ptr()
                }
            });
        }
        let inputs: Vec<(RawPtr, &[usize])> = pointers
            .iter()
            .zip(&planned.inputs)
            .map(|(&pointer, (_, shape))| (pointer, shape.as_slice()))
            .collect();
        let shape = &planned.output_shape;
        let mut args = PackedArgs::default();
        planned.op.pack_args(
            &inputs,
            &[],
            self.buffers[planned.output].1.as_raw_ptr(),
            shape,
            planned.op.forward_output_row_stride(shape) as i32,
            &mut args,
        );
        Ok((args, pointers))
    }

    /// Unit `index` of the schedule's units.
    fn unit(&self, index: usize) -> Result<&'u (dyn Unit<'a> + 'a)> {
        self.units
            .get(index)
            .ok_or_else(|| anyhow!("no unit {index}; there are {}", self.units.len()))
    }

    /// A buffer of `words` words of unit `unit`, and its index.
    fn alloc(&mut self, unit: usize, words: usize) -> Result<usize> {
        let buffer = self.unit(unit)?.alloc(words)?;
        self.buffers.push((unit, buffer));
        Ok(self.buffers.len() - 1)
    }
}

/// Elements `a` and `b` of `items`, which differ, both borrowed mutably.
fn two<T>(items: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    assert_ne!(a, b, "a copy reads and writes the same buffer");
    if a < b {
        let (left, right) = items.split_at_mut(b);
        (&mut left[a], &mut right[0])
    } else {
        let (left, right) = items.split_at_mut(a);
        (&mut right[0], &mut left[b])
    }
}

#[cfg(test)]
mod tests {
    use super::two;

    #[test]
    fn test_two_borrows_either_order() {
        let mut items = [1, 2, 3];
        let (a, b) = two(&mut items, 2, 0);
        (*a, *b) = (*b, *a);
        assert_eq!(items, [3, 2, 1]);
        let (a, b) = two(&mut items, 0, 1);
        assert_eq!((*a, *b), (3, 2));
    }
}

/// A schedule's launches as a CUDA graph.
#[cfg(feature = "cuda")]
mod cuda_graph {
    use anyhow::Result;
    use teeny_core::device::stream::Stream as _;
    use teeny_cuda::device::stream::{CudaGraphExec, CudaStream};

    /// The graph, and the streams it was recorded on: one per unit, the first the one it is
    /// launched on.
    pub(super) struct CudaGraph {
        // Field order is drop order: the graph before the streams it was captured on.
        pub(super) exec: CudaGraphExec,
        pub(super) streams: Vec<CudaStream>,
    }

    impl CudaGraph {
        /// Launches the graph and waits for it.
        pub(super) fn replay(&self) -> Result<()> {
            self.exec.launch(&self.streams[0])?;
            self.streams[0].synchronize()
        }
    }
}
