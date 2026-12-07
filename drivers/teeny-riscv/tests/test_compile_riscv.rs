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

//! Compiles a real kernel through `teenyc`'s RISC-V path and checks that the output is a
//! well-formed RISC-V ELF shared library exporting the kernel's entry point.
//!
//! Running the kernel needs RISC-V (native, or under `qemu-riscv64`) -- see `test_qemu_relu.rs`
//! (feature `qemu`).

use dotenv::dotenv;
use teeny_core::device::program::Kernel;
use teeny_kernels::nn::activation::relu::ReluForward;
use teeny_riscv::compiler::compile_kernel;
use teeny_riscv::compiler::target::{Capability, Target};
use teeny_riscv::device::program::RiscvProgram;

const BLOCK_SIZE: i32 = 1024;

#[test]
fn test_compiles_to_a_riscv_elf_shared_library() -> anyhow::Result<()> {
    dotenv().ok();

    let kernel = ReluForward::<f32>::new(BLOCK_SIZE);
    let target = Target::new(Capability::GenericRvv1_0);

    let output_path = compile_kernel(&kernel, &target, true, false)?;
    // The file is a linked shared object, to be `dlopen`ed as is; a `.o` name sent callers off
    // trying to link it (#120).
    assert_eq!(
        std::path::Path::new(&output_path)
            .extension()
            .and_then(|e| e.to_str()),
        Some("so"),
        "{output_path} should be named for the shared object it is"
    );
    let bytes = std::fs::read(&output_path)?;

    assert_eq!(
        &bytes[..4],
        b"\x7fELF",
        "expected a real ELF file, not assembly/PTX text"
    );
    // e_type at offset 16 (u16 LE): ET_DYN (3) for a shared object.
    assert_eq!(
        u16::from_le_bytes([bytes[16], bytes[17]]),
        3,
        "expected ET_DYN (shared object)"
    );
    // e_machine at offset 18 (u16 LE): EM_RISCV (243).
    assert_eq!(
        u16::from_le_bytes([bytes[18], bytes[19]]),
        243,
        "expected EM_RISCV"
    );

    // `launch` finds the kernel in the library by this entry point.
    let program = RiscvProgram::<ReluForward<f32>>::try_new(&output_path)?;
    assert_eq!(program.entry_point(), kernel.entry_point_name());

    Ok(())
}

/// The extensions a kernel was compiled for: the ISA string LLVM records in the assembly's
/// `.attribute arch`, as names without their versions (`zvl256b`, `xsmtvdotii`, ...).
fn compiled_extensions(capability: Capability) -> anyhow::Result<Vec<String>> {
    let kernel = ReluForward::<f32>::new(BLOCK_SIZE);
    let output_path = compile_kernel(&kernel, &Target::new(capability), true, false)?;
    let asm = std::fs::read_to_string(std::path::Path::new(&output_path).with_extension("s"))?;
    let arch = asm
        .lines()
        .find_map(|l| l.trim().strip_prefix(".attribute\t5, \""))
        .ok_or_else(|| {
            anyhow::anyhow!("no `.attribute 5` (arch) line in {output_path}'s assembly")
        })?
        .trim_end_matches('"');
    Ok(arch
        .split('_')
        .map(|ext| {
            // `rv64i2p1` is the base: `i`. Every other part is a name then its version.
            let ext = ext.strip_prefix("rv64").unwrap_or(ext);
            let name = ext.trim_end_matches(|c: char| c.is_ascii_digit() || c == 'p');
            name.to_string()
        })
        .collect())
}

/// Each chip's kernels are compiled for its cores' extensions and vector width, not just the
/// target spec's base RV64GCV (teenygrad#240).
#[test]
fn test_each_capability_compiles_for_its_chips_extensions() -> anyhow::Result<()> {
    dotenv().ok();
    let has = |exts: &[String], name: &str| exts.iter().any(|e| e == name);

    let generic = compiled_extensions(Capability::GenericRvv1_0)?;
    assert!(
        has(&generic, "v") && !has(&generic, "zvl256b"),
        "{generic:?}"
    );

    let k1 = compiled_extensions(Capability::SpacemitK1)?;
    for ext in ["zba", "zbb", "zvl256b", "zfh", "zvfh", "xsmtvdot"] {
        assert!(has(&k1, ext), "spacemit-k1 lacks {ext}: {k1:?}");
    }

    // RVA23 and bf16 on both K3 capabilities, but a matrix extension only on the A100's.
    let k3 = compiled_extensions(Capability::SpacemitK3)?;
    for ext in ["zba", "zfa", "zvl256b", "zfh", "zvfh", "zvfbfwma"] {
        assert!(has(&k3, ext), "spacemit-k3 lacks {ext}: {k3:?}");
    }
    assert!(
        !has(&k3, "zvl512b") && !k3.iter().any(|e| e.starts_with("xsmt")),
        "spacemit-k3 kernels must also run on the X100 cores: {k3:?}"
    );
    // The X100's own: its vector width and IME1, never the A100's wider vectors or IME2.
    let x100 = compiled_extensions(Capability::SpacemitK3X100)?;
    for ext in ["zfa", "zvl256b", "zvfbfwma", "xsmtvdot"] {
        assert!(has(&x100, ext), "spacemit-k3-x100 lacks {ext}: {x100:?}");
    }
    assert!(
        !has(&x100, "zvl512b") && !has(&x100, "xsmtvdotii"),
        "spacemit-k3-x100 kernels must run on the X100 cores: {x100:?}"
    );
    let ai = compiled_extensions(Capability::SpacemitK3A100)?;
    for ext in ["zfa", "zvl1024b", "zvfbfwma", "xsmtvdotii"] {
        assert!(has(&ai, ext), "spacemit-k3-a100 lacks {ext}: {ai:?}");
    }
    Ok(())
}
