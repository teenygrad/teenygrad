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
