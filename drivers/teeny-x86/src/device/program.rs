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

/// A kernel `K` compiled for x86_64: the shared library `compile_kernel` produced and the entry
/// point it exports. Nothing is loaded until the first launch: [`crate::device::X86Device`]'s
/// `launch` loads the library then, and keeps it loaded.
pub type X86Program<'a, K> = teeny_elf::program::ElfProgram<'a, K>;
