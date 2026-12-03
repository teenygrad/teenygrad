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

//! Compiles a real kernel through `teenyc`'s x86_64 path and checks that the output is a
//! well-formed x86_64 ELF shared library exporting the kernel's entry point, and that the cpu
//! chooses its vector instructions.

use dotenv::dotenv;
use teeny_core::device::program::Kernel;
use teeny_kernels::nn::activation::relu::ReluForward;
use teeny_x86::compiler::compile_kernel;
use teeny_x86::compiler::target::{Capability, Target};
use teeny_x86::device::program::X86Program;

const BLOCK_SIZE: i32 = 1024;

/// Compiles relu for `capability` and returns the library's path and its assembly.
fn compile_relu(capability: Capability) -> anyhow::Result<(String, String)> {
    let kernel = ReluForward::<f32>::new(BLOCK_SIZE);
    let output_path = compile_kernel(&kernel, &Target::new(capability), true, false)?;
    let asm = std::fs::read_to_string(std::path::Path::new(&output_path).with_extension("s"))?;
    Ok((output_path, asm))
}

#[test]
fn test_compiles_to_an_x86_64_elf_shared_library() -> anyhow::Result<()> {
    dotenv().ok();

    let (output_path, _) = compile_relu(Capability::X86_64V3)?;
    assert_eq!(
        std::path::Path::new(&output_path)
            .extension()
            .and_then(|e| e.to_str()),
        Some("so"),
        "{output_path} should be named for the shared object it is"
    );
    let bytes = std::fs::read(&output_path)?;
    assert_eq!(&bytes[..4], b"\x7fELF", "expected a real ELF file");
    // e_type at offset 16 (u16 LE): ET_DYN (3) for a shared object.
    assert_eq!(
        u16::from_le_bytes([bytes[16], bytes[17]]),
        3,
        "expected ET_DYN"
    );
    // e_machine at offset 18 (u16 LE): EM_X86_64 (62).
    assert_eq!(
        u16::from_le_bytes([bytes[18], bytes[19]]),
        62,
        "expected EM_X86_64"
    );

    let program = X86Program::<ReluForward<f32>>::try_new(&output_path)?;
    assert_eq!(
        program.entry_point(),
        ReluForward::<f32>::new(BLOCK_SIZE).entry_point_name()
    );
    Ok(())
}

/// The cpu decides the vector registers: 128-bit SSE at the baseline, 256-bit AVX2 at v3 and
/// 512-bit AVX-512 at v4. A cpu whose vectors teenyc ignored would compile to `xmm` throughout.
#[test]
fn test_cpu_level_chooses_the_vector_width() -> anyhow::Result<()> {
    dotenv().ok();

    let (_, v2) = compile_relu(Capability::X86_64V2)?;
    assert!(
        v2.contains("xmm") && !v2.contains("ymm"),
        "x86-64-v2:\n{v2}"
    );
    let (_, v3) = compile_relu(Capability::X86_64V3)?;
    assert!(
        v3.contains("ymm") && !v3.contains("zmm"),
        "x86-64-v3:\n{v3}"
    );
    let (_, v4) = compile_relu(Capability::X86_64V4)?;
    assert!(v4.contains("zmm"), "x86-64-v4:\n{v4}");
    let (_, znver4) = compile_relu(Capability::Cpu("znver4".to_string()))?;
    assert!(
        znver4.contains("zmm") || znver4.contains("ymm"),
        "znver4:\n{znver4}"
    );
    Ok(())
}

#[test]
fn test_unknown_cpu_is_refused() {
    dotenv().ok();
    assert!(compile_relu(Capability::Cpu("not-a-cpu".to_string())).is_err());
}
