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

use std::marker::PhantomData;

use crate::CpuArch;

/// Ahead-of-time kernel compilation.
pub mod aot;
/// Compiling one kernel (`teenyc` / LLVM path).
pub mod driver;
/// Compiling a `teeny-core` graph's kernels.
pub mod graph;
/// AOT compile options (`--options` on the AOT compile CLI).
pub mod options;
pub mod plans;

pub use driver::compile_kernel;

/// A compilation target for architecture `A`: a single [`CpuArch::Capability`].
///
/// Mirrors `teeny_cuda::compiler::target::Target`'s shape so call sites that are generic over
/// [`teeny_core::compiler::Target`] work the same way for every backend.
pub struct Target<A: CpuArch> {
    /// The chip or CPU level kernels are compiled for.
    pub capability: A::Capability,
    _arch: PhantomData<A>,
}

impl<A: CpuArch> Target<A> {
    /// Creates a target for `capability`.
    pub fn new(capability: A::Capability) -> Self {
        Self {
            capability,
            _arch: PhantomData,
        }
    }

    /// LLVM target features for this target, beyond what its cpu name implies.
    pub fn target_features(&self) -> Vec<&'static str> {
        A::target_features(&self.capability)
    }
}

impl<A: CpuArch> Clone for Target<A> {
    fn clone(&self) -> Self {
        Self::new(self.capability.clone())
    }
}

impl<A: CpuArch> std::fmt::Debug for Target<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Target")
            .field("arch", &A::NAME)
            .field("capability", &self.capability)
            .finish()
    }
}

impl<A: CpuArch> teeny_core::compiler::Target for Target<A> {
    fn target_cpu(&self) -> Option<String> {
        Some(self.capability.to_string())
    }
}
