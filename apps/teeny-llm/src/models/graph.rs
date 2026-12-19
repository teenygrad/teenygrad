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

//! Recording a model's step graphs: what every model's graph builder shares.
//!
//! [`StepBuilder`] creates a graph's inputs in the order they are fed, and keeps each KV
//! cache's [`StateSlots`] as the layers are built, so the runtime can keep the cache on
//! the device of its attention. The free functions record the ops every model needs.
//! Nodes are named after their checkpoint tensors with [`super::naming`].

use std::cell::RefCell;
use std::rc::Rc;

use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomData, DtypeRepr, Graph, Op, Shape, SymTensor};
use teeny_runtime::state::StateSlots;

use super::naming::RecordNamed;
use crate::kernels::linear::Linear4Op;

/// Builds one graph, its inputs created in feed order.
pub(crate) struct StepBuilder {
    graph: Rc<RefCell<Graph>>,
    first: SymTensor,
    states: Vec<StateSlots>,
}

/// A KV cache's inputs: the cached keys and values, `[rows, width]` each.
pub(crate) struct KvCacheInputs {
    pub(crate) k: SymTensor,
    pub(crate) v: SymTensor,
}

impl StepBuilder {
    /// A graph whose first input is `shape`, `None` for a dimension left to the row
    /// count: the token count, for a graph compiled to run on any number of tokens.
    pub(crate) fn new(shape: &[Option<usize>]) -> Self {
        let (first, graph) = SymTensor::input(DtypeRepr::F32, shape.to_vec());
        Self {
            graph,
            first,
            states: Vec::new(),
        }
    }

    /// The first input.
    pub(crate) fn first(&self) -> &SymTensor {
        &self.first
    }

    /// The next input, of a fixed `shape`.
    pub(crate) fn input(&self, shape: &[usize]) -> SymTensor {
        let shape: Vec<Option<usize>> = shape.iter().map(|&d| Some(d)).collect();
        self.input_dyn(&shape)
    }

    /// The next input, `None` in `shape` for a dimension left to the row count.
    pub(crate) fn input_dyn(&self, shape: &[Option<usize>]) -> SymTensor {
        let shape: Shape = shape.to_vec();
        let node_id =
            self.graph
                .borrow_mut()
                .add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
        wrap(&self.first, node_id, shape)
    }

    /// The next two inputs: a KV cache of `rows` rows of `width` keys and values. Pass
    /// them to [`Self::kv_rows`] with the ops that compute a step's own.
    pub(crate) fn kv_cache(&self, rows: usize, width: usize) -> KvCacheInputs {
        KvCacheInputs {
            k: self.input(&[rows, width]),
            v: self.input(&[rows, width]),
        }
    }

    /// Records that `k` and `v` compute the step's rows of `cache`, which the runtime
    /// writes into it at the past length. Caches are kept in the order recorded; this
    /// one's slots are returned.
    pub(crate) fn kv_rows(
        &mut self,
        cache: &KvCacheInputs,
        k: &SymTensor,
        v: &SymTensor,
    ) -> StateSlots {
        let slots = StateSlots {
            caches: [cache.k.node_id, cache.v.node_id],
            rows: [k.node_id, v.node_id],
        };
        self.states.push(slots);
        slots
    }

    /// The graph, and its KV caches in order.
    pub(crate) fn finish(self) -> (Rc<RefCell<Graph>>, Vec<StateSlots>) {
        (self.graph, self.states)
    }
}

/// `node_id` of `like`'s graph as a tensor of `shape`.
pub(crate) fn wrap(like: &SymTensor, node_id: usize, shape: Shape) -> SymTensor {
    SymTensor {
        node_id,
        graph: like.graph.clone(),
        dtype: like.dtype,
        shape,
    }
}

/// `a + b`, elementwise; the shapes must match.
pub(crate) fn add(a: &SymTensor, b: &SymTensor) -> SymTensor {
    assert_eq!(a.shape, b.shape, "add: operand shapes differ");
    let shape = a.shape.clone();
    let node_id =
        a.graph
            .borrow_mut()
            .add_node(Op::Add, vec![a.node_id, b.node_id], a.dtype, shape.clone());
    wrap(a, node_id, shape)
}

/// Lanes along `K` in the f32 linear kernel.
///
/// On RISC-V the loop's six live tensors (`x`, a weight row, four accumulators) must fit
/// in the 32 vector registers, which kernels are compiled to assume are 128 bits wide: 16
/// lanes is 4 registers per tensor. At 128 lanes every iteration spills; 16 made decode
/// on a SpacemiT K3 13% faster and prompt processing 35% faster. A GPU, whose kernels can't
/// read host memory ([`teeny_runtime::HOST_MEMORY`]), keeps 128 lanes (16 is unmeasured
/// there); the CPU backends take 16.
// Inkling-2 stores its linears quantised, so a build with only it leaves these unused.
#[cfg_attr(not(feature = "functiongemma3"), allow(dead_code))]
pub(crate) const LINEAR_BLOCK: i32 = if teeny_runtime::HOST_MEMORY { 16 } else { 128 };

/// A bias-free linear `[.., k] -> [.., n]` on f32 weights (`[n, k]`, PyTorch's layout),
/// named after the current scope.
#[cfg_attr(not(feature = "functiongemma3"), allow(dead_code))]
pub(crate) fn linear<D: FloatBytes + Send + Sync + 'static>(
    x: &SymTensor,
    k: usize,
    n: usize,
) -> SymTensor {
    let op = Linear4Op::<D>::new(k, n, LINEAR_BLOCK);
    // On a CPU, number programs down the rows so a prompt chunk's rows reuse each weight
    // from cache (1.5-1.9x faster at 16-64 rows on a K3); a GPU wants the default.
    let op = if teeny_runtime::HOST_MEMORY {
        op.with_weight_reuse()
    } else {
        op
    };
    x.record_named(CustomData::new(op), &[], None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inputs_are_created_in_feed_order() {
        let b = StepBuilder::new(&[None, Some(8)]);
        let x = b.input(&[4]);
        let cache = b.kv_cache(32, 8);
        let y = b.input_dyn(&[None]);
        let ids: Vec<usize> = [b.first(), &x, &cache.k, &cache.v, &y]
            .iter()
            .map(|t| t.node_id)
            .collect();
        assert_eq!(ids, [0, 1, 2, 3, 4]);
        let (graph, _) = b.finish();
        let g = graph.borrow();
        assert!(g.nodes.iter().all(|n| matches!(n.op, Op::Input)));
        assert_eq!(g.nodes[2].shape, vec![Some(32), Some(8)]);
        assert_eq!(g.nodes[4].shape, vec![None]);
    }

    #[test]
    fn test_kv_rows_record_each_cache_in_order() {
        let mut b = StepBuilder::new(&[Some(2), Some(8)]);
        let first = b.kv_cache(16, 8);
        let second = b.kv_cache(16, 8);
        let x = b.first().clone();
        let k1 = add(&x, &x);
        let v1 = add(&k1, &x);
        b.kv_rows(&first, &k1, &v1);
        b.kv_rows(&second, &v1, &k1);
        let (_, states) = b.finish();
        assert_eq!(states.len(), 2);
        assert_eq!(states[0].caches, [first.k.node_id, first.v.node_id]);
        assert_eq!(states[0].rows, [k1.node_id, v1.node_id]);
        assert_eq!(states[1].caches, [second.k.node_id, second.v.node_id]);
        assert_eq!(states[1].rows, [v1.node_id, k1.node_id]);
    }
}
