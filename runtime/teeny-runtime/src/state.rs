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

//! State a model keeps from one run to the next, such as a KV cache, in the memory of the
//! device that uses it (teenygrad#215).
//!
//! A [`StateBuffer`] belongs to whoever holds the state, not to a model, since several
//! models share it: a prompt step and a decode step, say. A model declares which of its
//! inputs are state ([`crate::model::CompileOptions::states`]), reads one where it is when
//! fed [`crate::model::Feed::State`], and writes a run's new rows into it
//! ([`crate::model::BackendModel::run_updating`]): with the [`kv_write`] kernel on a device
//! with memory of its own, and with a memory copy on a CPU.

use std::collections::BTreeSet;

use anyhow::{Result, ensure};
use teeny_core::device::backend::Backend;
use teeny_core::device::buffer::Buffer as _;
use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::{AddOffsets, Comparison, Tensor};
use teeny_core::graph::{Graph, Op};
use teeny_core::model::RawPtr;
use teeny_macros::kernel;
use teeny_triton::triton::*;

use crate::memory::{MemoryLimits, Reservation};

/// The name of the memory domain a CPU's units share.
const HOST: &str = "host";

/// Elements a program of [`kv_write`] copies from each source.
pub(crate) const KV_WRITE_BLOCK: i32 = 1024;

/// Copies `N` elements of a step's new keys and values into a layer's caches, from element
/// `AT` on. Grid: `ceil(N / BLOCK)`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn kv_write<T: Triton, const BLOCK: i32>(
    k_ptr: InPtr<T::Pointer<f32>>,
    v_ptr: InPtr<T::Pointer<f32>>,
    kc_ptr: OutPtr<T::Pointer<f32>>,
    vc_ptr: OutPtr<T::Pointer<f32>>,
    AT: i32,
    N: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let offs = T::arange(0, BLOCK) + pid * BLOCK;
    let m = offs.lt(N);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let k = T::load(
        k_ptr.add_offsets(offs),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let v = T::load(
        v_ptr.add_offsets(offs),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    T::store(kc_ptr.add_offsets(offs + AT), k, Some(m), &[], None, None);
    T::store(vc_ptr.add_offsets(offs + AT), v, Some(m), &[], None, None);
}

/// Packs [`kv_write`]'s arguments: `words` from each of `rows` into each of `into`, from
/// element `at` on.
pub(crate) fn pack_kv_write(
    rows: [RawPtr; 2],
    into: [RawPtr; 2],
    at: usize,
    words: usize,
    visitor: &mut dyn ArgVisitor,
) -> Result<()> {
    for p in rows.into_iter().chain(into) {
        visitor.visit_ptr(p);
    }
    visitor.visit_i32(i32::try_from(at)?);
    visitor.visit_i32(i32::try_from(words)?);
    Ok(())
}

/// A device's buffer whose backend is erased, so state on devices of several backends has
/// one type.
trait Held {
    /// Reads `dst.len()` words from word `offset` on.
    fn read(&self, offset: usize, dst: &mut [f32]) -> Result<()>;
}

struct OnBackend<'a, B: Backend>(<B::Device<'a> as teeny_core::device::Device<'a>>::Buffer<f32>);

impl<B: Backend> Held for OnBackend<'_, B> {
    fn read(&self, offset: usize, dst: &mut [f32]) -> Result<()> {
        self.0.to_host_at(offset, dst)
    }
}

/// A block of state in one memory domain: one layer's keys, say. It lives as long as the
/// device it is on (`'a`), and its memory counts against the domain's limit
/// ([`crate::memory`]).
///
/// Writing to it takes a shared reference, as a run that reads it also writes it. It is
/// tied to the thread it was made on, so nothing else does meanwhile.
pub struct StateBuffer<'a> {
    held: Option<Box<dyn Held + 'a>>,
    /// The backend whose device allocated it; `None` for memory no device allocated.
    backend: Option<&'static str>,
    ptr: RawPtr,
    words: usize,
    memory: Reservation,
}

impl std::fmt::Debug for StateBuffer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateBuffer")
            .field("domain", &self.domain())
            .field("words", &self.words)
            .finish()
    }
}

impl<'a> StateBuffer<'a> {
    /// `words` zeroed words on `device`, whose memory `memory` counts.
    pub(crate) fn on_device<B: Backend>(
        device: &B::Device<'a>,
        words: usize,
        mut memory: Reservation,
    ) -> Result<Self> {
        memory.reserve(&[("state", words.max(1) as u64 * 4)])?;
        let buffer = crate::model::zeroed_words::<B>(device, words)?;
        Ok(Self {
            ptr: buffer.as_raw_ptr(),
            held: Some(Box::new(OnBackend::<B>(buffer))),
            backend: Some(std::any::type_name::<B>()),
            words,
            memory,
        })
    }

    /// `words` zeroed words of host memory, within `limits`. A CPU's kernels read it in
    /// place, and another device is sent a copy at each run, as are RISC-V kernels under
    /// QEMU, which run in a process of their own.
    pub fn on_host(words: usize, limits: &MemoryLimits) -> Result<Self> {
        let mut memory = Reservation::new(HOST, limits.limit(HOST));
        memory.reserve(&[("state", words.max(1) as u64 * 4)])?;
        let data: Box<[f32]> = vec![0.0; words].into_boxed_slice();
        Ok(Self {
            held: None,
            backend: None,
            ptr: Box::into_raw(data).cast(),
            words,
            memory,
        })
    }

    /// The memory domain it is in: `host`, or `cuda:0`.
    pub fn domain(&self) -> &str {
        self.memory.domain()
    }

    /// Whether it is in host memory.
    pub fn is_host(&self) -> bool {
        self.domain() == HOST
    }

    /// Whether the kernels of a `B` device in memory domain `domain` can read it where it
    /// is: in host memory, only if they can read any of it, or the memory is their device's.
    pub(crate) fn readable_by<B: Backend>(&self, domain: &str) -> bool {
        self.domain() == domain
            && (!self.is_host()
                || B::HOST_MEMORY
                || self.backend == Some(std::any::type_name::<B>()))
    }

    /// Its length in 4-byte words.
    pub fn words(&self) -> usize {
        self.words
    }

    /// Where it is, as its device sees it.
    pub(crate) fn raw(&self) -> RawPtr {
        self.ptr
    }

    /// Its contents, if it is in host memory.
    ///
    /// # Safety
    ///
    /// Nothing may write to it while the slice lives.
    pub(crate) unsafe fn host_words(&self) -> Option<&[f32]> {
        // SAFETY: a host buffer's pointer addresses `words` initialized words, and the
        // caller vouches that none is written.
        self.is_host()
            .then(|| unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.words) })
    }

    /// Copies `data` into it from word `at` on. Only for a buffer in host memory.
    pub(crate) fn write(&self, at: usize, data: &[f32]) -> Result<()> {
        ensure!(
            self.is_host(),
            "state on {} can't be written from host memory",
            self.domain()
        );
        self.check_range(at, data.len())?;
        // SAFETY: the range lies in this host buffer, checked above, and `data` is a slice
        // of other memory: `host_words`, the only way to borrow the buffer's, forbids a
        // write while its slice lives.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.cast::<f32>().add(at), data.len())
        }
        Ok(())
    }

    /// Reads `dst.len()` words from word `at` on, from whichever memory it is in.
    pub fn read(&self, at: usize, dst: &mut [f32]) -> Result<()> {
        self.check_range(at, dst.len())?;
        match &self.held {
            Some(held) => held.read(at, dst),
            None => {
                // SAFETY: no write runs while this does, on the one thread that holds it.
                let words = unsafe { self.host_words() }.unwrap_or_default();
                dst.copy_from_slice(&words[at..at + dst.len()]);
                Ok(())
            }
        }
    }

    /// Fails unless words `at .. at + n` are in the buffer.
    pub(crate) fn check_range(&self, at: usize, n: usize) -> Result<()> {
        ensure!(
            at.checked_add(n).is_some_and(|end| end <= self.words),
            "words {at} to {at} + {n} are past the end of a {}-word state buffer",
            self.words
        );
        Ok(())
    }
}

impl Drop for StateBuffer<'_> {
    fn drop(&mut self) {
        if self.held.is_none() {
            let words = std::ptr::slice_from_raw_parts_mut(self.ptr.cast::<f32>(), self.words);
            // SAFETY: `on_host`, the only maker of a buffer without `held`, got this pointer
            // and length from `Box::into_raw`, and nothing else frees it.
            drop(unsafe { Box::from_raw(words) });
        }
    }
}

/// State a graph declares, by graph index: two `Input` nodes holding it, a layer's cached
/// keys and values, and the ops whose outputs are the new rows a run adds to them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateSlots {
    /// The `Input` nodes fed the state.
    pub caches: [usize; 2],
    /// The ops computing the rows written into each.
    pub rows: [usize; 2],
}

/// The ops of `graph` that must run where the state of `slots` is: for each state, those
/// that read it and those that compute its new rows. States with an op in common are one
/// group, since they can't be apart. Fails for a slot that isn't an input or an op.
pub fn state_groups(graph: &Graph, slots: &[StateSlots]) -> Result<Vec<BTreeSet<usize>>> {
    let mut groups: Vec<BTreeSet<usize>> = Vec::new();
    for slot in slots {
        for cache in slot.caches {
            ensure!(
                matches!(graph.nodes.get(cache).map(|n| &n.op), Some(Op::Input)),
                "node {cache} is declared as state, and isn't an input of the graph"
            );
        }
        for rows in slot.rows {
            ensure!(
                graph
                    .nodes
                    .get(rows)
                    .is_some_and(|n| !matches!(n.op, Op::Input | Op::Constant { .. })),
                "node {rows} is declared as the new rows of a state, and isn't an op of the graph"
            );
        }
        let readers = graph.nodes.iter().enumerate().filter_map(|(i, node)| {
            let reads = node.inputs.iter().any(|j| slot.caches.contains(j));
            reads.then_some(i)
        });
        let mut group: BTreeSet<usize> = readers.chain(slot.rows).collect();
        // Every earlier group that shares an op joins this one.
        groups.retain(|other| {
            let apart = other.is_disjoint(&group);
            if !apart {
                group.extend(other);
            }
            apart
        });
        groups.push(group);
    }
    Ok(groups)
}

/// Two state buffers a run updates at once, a layer's keys and values: the model's outputs
/// holding their new rows, and where the rows go.
#[derive(Debug, Clone, Copy)]
pub struct StateUpdate<'s> {
    /// The outputs holding the new rows, `[rows, ...]` each, as the model numbers them.
    pub rows: [usize; 2],
    /// The buffers they are written into.
    pub into: [&'s StateBuffer<'s>; 2],
}

#[cfg(test)]
mod tests {
    use super::*;
    use teeny_core::graph::DtypeRepr;

    #[test]
    fn test_state_groups_hold_readers_and_writers_and_join_on_a_shared_op() {
        let mut g = Graph::new();
        let shape = || vec![Some(2), Some(2)];
        let input = |g: &mut Graph| g.add_node(Op::Input, vec![], DtypeRepr::F32, shape());
        let [x, ka, va, kb, vb] = [(); 5].map(|()| input(&mut g));
        let op = |g: &mut Graph, inputs: Vec<usize>| {
            g.add_node(Op::Add, inputs, DtypeRepr::F32, shape())
        };
        let (k, v) = (op(&mut g, vec![x, x]), op(&mut g, vec![x, x]));
        let read_a = op(&mut g, vec![ka, va]);
        let other = op(&mut g, vec![read_a, x]);
        let read_b = op(&mut g, vec![kb, vb]);
        let (kb_new, vb_new) = (op(&mut g, vec![other, x]), op(&mut g, vec![other, x]));
        let a = StateSlots {
            caches: [ka, va],
            rows: [k, v],
        };
        let b = StateSlots {
            caches: [kb, vb],
            rows: [kb_new, vb_new],
        };
        let groups = state_groups(&g, &[a, b]).unwrap();
        assert_eq!(
            groups,
            [
                BTreeSet::from([k, v, read_a]),
                BTreeSet::from([read_b, kb_new, vb_new])
            ]
        );
        // One op writing both layers' keys joins the two.
        let joined = StateSlots {
            caches: [kb, vb],
            rows: [k, vb_new],
        };
        let groups = state_groups(&g, &[a, joined]).unwrap();
        assert_eq!(groups, [BTreeSet::from([k, v, read_a, read_b, vb_new])]);
        let wrong = StateSlots {
            caches: [read_a, va],
            rows: [k, v],
        };
        assert!(state_groups(&g, &[wrong]).is_err());
    }

    #[test]
    fn test_host_state_keeps_what_is_written() {
        let state = StateBuffer::on_host(6, &MemoryLimits::default()).unwrap();
        state.write(2, &[1.0, 2.0]).unwrap();
        let mut got = [9.0; 4];
        state.read(1, &mut got).unwrap();
        assert_eq!(got, [0.0, 1.0, 2.0, 0.0]);
        assert!(state.is_host());
        assert_eq!(state.words(), 6);
    }

    #[test]
    fn test_host_state_refuses_a_write_past_its_end() {
        let state = StateBuffer::on_host(4, &MemoryLimits::default()).unwrap();
        let err = state.write(3, &[1.0, 2.0]).unwrap_err().to_string();
        assert!(err.contains("4-word state buffer"), "{err}");
        assert!(state.read(usize::MAX, &mut [0.0; 2]).is_err());
    }

    #[test]
    fn test_host_state_counts_against_the_limit() {
        let limits = MemoryLimits::parse("host:1B").unwrap();
        let err = StateBuffer::on_host(1024, &limits).unwrap_err();
        assert!(format!("{err:#}").contains("state"), "{err:#}");
    }
}
