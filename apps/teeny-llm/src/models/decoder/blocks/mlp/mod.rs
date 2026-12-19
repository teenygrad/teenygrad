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

//! MLPs.

use teeny_core::graph::SymTensor;

mod gated_mlp;

pub use gated_mlp::GatedMlp;

/// A layer's MLP: `[T, hidden]` to `[T, hidden]`.
pub trait Mlp: Send + Sync {
    /// Records the block on `h`, the normed input.
    fn build(&self, h: &SymTensor) -> SymTensor;
}
