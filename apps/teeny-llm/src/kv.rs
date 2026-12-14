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

//! [`DeviceKvCache`]: a KV cache in the memory of the devices that run a model's attention.

use teeny_kvcache::{KvLayout, KvPositions, PastLen, Positions, Result};
use teeny_runtime::state::StateBuffer;

/// A KV cache whose keys and values stay where attention reads them: in a GPU's memory, or
/// in host memory for a CPU. A step reads each layer's buffers in place and its runtime
/// writes the new rows into them, so a step's cost doesn't grow with the capacity.
///
/// Every step graph of a model shares the one cache, so it belongs to the session, not to a
/// compiled step. The buffers are allocated by the first step to need them
/// ([`Self::allocate`]), which knows the device.
#[derive(Debug)]
pub struct DeviceKvCache<'d> {
    positions: Positions,
    layers: Vec<[StateBuffer<'d>; 2]>,
}

impl<'d> DeviceKvCache<'d> {
    /// An empty cache of `layout`, its memory not allocated yet.
    pub fn new(layout: KvLayout) -> Self {
        Self {
            positions: Positions::new(layout),
            layers: Vec::new(),
        }
    }

    /// Allocates each layer's keys and values with `buffer`, given the layer and the words a
    /// buffer needs, unless they already are.
    pub fn allocate(
        &mut self,
        mut buffer: impl FnMut(usize, usize) -> anyhow::Result<StateBuffer<'d>>,
    ) -> anyhow::Result<()> {
        if !self.layers.is_empty() {
            return Ok(());
        }
        let layout = self.layout();
        let words = layout.capacity * layout.row;
        self.layers = (0..layout.layers)
            .map(|l| Ok([buffer(l, words)?, buffer(l, words)?]))
            .collect::<anyhow::Result<_>>()?;
        Ok(())
    }

    /// Each layer's keys and values, `[capacity, row]` each with rows `0 .. len()` valid;
    /// empty before [`Self::allocate`].
    pub fn layers(&self) -> &[[StateBuffer<'d>; 2]] {
        &self.layers
    }

    /// Fails if `rows` more positions exceed the capacity.
    pub fn check_room(&self, rows: usize) -> Result<()> {
        self.positions.check_room(rows)
    }
}

impl KvPositions for DeviceKvCache<'_> {
    fn layout(&self) -> KvLayout {
        self.positions.layout()
    }

    fn len(&self) -> usize {
        self.positions.len()
    }

    fn past_len(&self) -> PastLen {
        self.positions.past_len()
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        self.positions.truncate(len)
    }

    fn commit(&mut self, rows: usize) -> Result<()> {
        self.positions.commit(rows)
    }
}
