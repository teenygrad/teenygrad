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

//! Position encodings.

use teeny_core::graph::SymTensor;

mod rope;

pub use rope::Rope;

/// How token positions reach attention: inputs the host feeds each step, and an op that
/// applies them to the queries and keys.
pub trait Positions: Send + Sync {
    /// The step's position inputs, as `(name, width)`: each is `[T, width]`.
    fn inputs(&self) -> Vec<(String, usize)>;

    /// The inputs' values for a step at token positions `positions`, in [`Self::inputs`]'
    /// order.
    fn values(&self, positions: &[usize]) -> Vec<Vec<f32>>;

    /// Records the position encoding of `x` (`[T, heads * head_dim]`) in layer `layer`,
    /// from the step's position inputs.
    fn apply(&self, x: &SymTensor, heads: usize, layer: usize, inputs: &[SymTensor]) -> SymTensor;
}
