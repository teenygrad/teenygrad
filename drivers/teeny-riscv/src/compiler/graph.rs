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

use crate::compiler::target::RiscvArch;

pub use teeny_elf::compiler::graph::CompiledKernel;

/// Compiles every kernel a `teeny-core` graph references for a RISC-V
/// [`Target`](crate::compiler::target::Target). It only populates the kernel cache.
pub type RiscvGraphCompiler = teeny_elf::compiler::graph::GraphCompiler<RiscvArch>;
