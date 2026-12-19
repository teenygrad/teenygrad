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

use teeny_core::device::program::Kernel;

use crate::compiler::target::Target;
use crate::errors::Result;

/// Compiles `kernel` for `target` via the LLVM backend's RISC-V path (`riscv64-generic`), using
/// the `teenyc` binary resolved by [`teeny_compiler::compiler::find_teenyc`] and the default
/// cache directory (see [`teeny_elf::compiler::compile_kernel`]). Same signature as
/// `teeny_cuda::compiler::compile_kernel`, so `teeny-runtime` can re-export whichever backend's
/// is active.
///
/// Returns the path of a RISC-V ELF shared object (`<cache>/<kernel>_<hash>.so`) with `kernel`'s
/// Triton body lowered through `teenyc`'s RISC-V backend, with the generated assembly beside it
/// as `<kernel>_<hash>.s`. `target`'s capability is passed as the target cpu, but `teenyc`
/// doesn't map chip names to LLVM cpus yet, so every capability gets generic RV64 codegen with
/// the vector extension (and its `zvl` width; see the crate README).
pub fn compile_kernel(
    kernel: &impl Kernel,
    target: &Target,
    force: bool,
    debug: bool,
) -> Result<String> {
    teeny_elf::compiler::compile_kernel(kernel, target, force, debug)
}
