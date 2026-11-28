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

//! Loads teenyc's x86-64 ELF kernel libraries into a Windows process.
//!
//! A kernel is plain x86-64 code that follows the SysV calling convention and imports
//! only C math functions (`expf` in practice). Windows cannot `LoadLibrary` an ELF file,
//! but nothing in the code depends on the OS, so this maps it by hand: copy each
//! `PT_LOAD` segment into one allocation, apply the dynamic relocations, and point the
//! math imports at SysV shims. The launcher then calls the entry point as
//! `extern "sysv64"`. The kernels are compiled by teenyc in WSL; this process never
//! compiles one.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail, ensure};

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const SHT_DYNSYM: u32 = 11;

const DT_NULL: u64 = 0;
const DT_PLTRELSZ: u64 = 2;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_JMPREL: u64 = 23;

const R_X86_64_64: u32 = 1;
const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_JUMP_SLOT: u32 = 7;
const R_X86_64_RELATIVE: u32 = 8;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn VirtualFree(addr: *mut u8, size: usize, kind: u32) -> i32;
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
}

// The C math functions a kernel may import, with the SysV convention it calls them in.
// From the `libm` crate (musl's routines, which glibc shares for these): mingw's own are
// slower, and these keep results the same as on Linux.
extern "sysv64" fn expf(x: f32) -> f32 {
    libm::expf(x)
}
extern "sysv64" fn exp2f(x: f32) -> f32 {
    libm::exp2f(x)
}
extern "sysv64" fn logf(x: f32) -> f32 {
    libm::logf(x)
}
extern "sysv64" fn log2f(x: f32) -> f32 {
    libm::log2f(x)
}
extern "sysv64" fn tanhf(x: f32) -> f32 {
    libm::tanhf(x)
}
extern "sysv64" fn sinf(x: f32) -> f32 {
    libm::sinf(x)
}
extern "sysv64" fn cosf(x: f32) -> f32 {
    libm::cosf(x)
}
extern "sysv64" fn sqrtf(x: f32) -> f32 {
    libm::sqrtf(x)
}
extern "sysv64" fn powf(x: f32, y: f32) -> f32 {
    libm::powf(x, y)
}
extern "sysv64" fn fmaf(x: f32, y: f32, z: f32) -> f32 {
    libm::fmaf(x, y, z)
}

fn import(name: &str) -> Option<u64> {
    Some(match name {
        "expf" => expf as usize,
        "exp2f" => exp2f as usize,
        "logf" => logf as usize,
        "log2f" => log2f as usize,
        "tanhf" => tanhf as usize,
        "sinf" => sinf as usize,
        "cosf" => cosf as usize,
        "sqrtf" => sqrtf as usize,
        "powf" => powf as usize,
        "fmaf" => fmaf as usize,
        _ => return None,
    } as u64)
}

/// A kernel library mapped into this process. Never unloaded while the process runs
/// in practice; dropping it frees the mapping.
pub struct ElfImage {
    path: PathBuf,
    base: *mut u8,
    size: usize,
    /// Defined function symbols, by name, as addresses in the mapping.
    symbols: HashMap<String, u64>,
}

// Safety: the mapping is read-only to callers once built; kernels run on many threads.
unsafe impl Send for ElfImage {}
unsafe impl Sync for ElfImage {}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn cstr(b: &[u8], o: usize) -> &str {
    let end = b[o..].iter().position(|&c| c == 0).map_or(b.len(), |n| o + n);
    std::str::from_utf8(&b[o..end]).unwrap_or("")
}

impl ElfImage {
    /// Maps the ELF64 x86-64 shared library at `path`.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let f = std::fs::read(path).with_context(|| format!("reading {path:?}"))?;
        ensure!(
            f.len() > 64 && &f[..4] == b"\x7fELF" && f[4] == 2 && f[5] == 1 && u16_at(&f, 18) == 62,
            "{path:?} is not a little-endian x86-64 ELF64 file"
        );
        let (phoff, phentsize, phnum) =
            (u64_at(&f, 32) as usize, u16_at(&f, 54) as usize, u16_at(&f, 56) as usize);
        let (shoff, shentsize, shnum) =
            (u64_at(&f, 40) as usize, u16_at(&f, 58) as usize, u16_at(&f, 60) as usize);

        let phdrs: Vec<usize> = (0..phnum).map(|i| phoff + i * phentsize).collect();
        let size = phdrs
            .iter()
            .filter(|&&p| u32_at(&f, p) == PT_LOAD)
            .map(|&p| u64_at(&f, p + 16) + u64_at(&f, p + 40)) // vaddr + memsz
            .max()
            .context("no PT_LOAD segment")? as usize;
        let size = size.next_multiple_of(4096);

        // Safety: a fresh private allocation; written below before anything reads it.
        let base = unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        ensure!(!base.is_null(), "VirtualAlloc of {size} bytes for {path:?} failed");
        let image = Self { path: path.to_path_buf(), base, size, symbols: HashMap::new() };
        // Safety: `base` is `size` bytes, zeroed by VirtualAlloc.
        let mem = unsafe { std::slice::from_raw_parts_mut(base, size) };
        let mut dynamic = None;
        for &p in &phdrs {
            match u32_at(&f, p) {
                PT_LOAD => {
                    let (off, vaddr, filesz) =
                        (u64_at(&f, p + 8) as usize, u64_at(&f, p + 16) as usize, u64_at(&f, p + 32) as usize);
                    mem[vaddr..vaddr + filesz].copy_from_slice(&f[off..off + filesz]);
                }
                PT_DYNAMIC => dynamic = Some(u64_at(&f, p + 16) as usize),
                _ => {}
            }
        }

        // The dynamic symbol table, from the section headers: simpler than the hash
        // tables, and the file is at hand.
        let mut syms: Vec<(String, u64, bool)> = Vec::new(); // name, value, defined
        for i in 0..shnum {
            let sh = shoff + i * shentsize;
            if u32_at(&f, sh + 4) != SHT_DYNSYM {
                continue;
            }
            let (off, sz, entsize) =
                (u64_at(&f, sh + 24) as usize, u64_at(&f, sh + 32) as usize, u64_at(&f, sh + 56) as usize);
            let strtab = shoff + u32_at(&f, sh + 40) as usize * shentsize;
            let stroff = u64_at(&f, strtab + 24) as usize;
            for s in (off..off + sz).step_by(entsize.max(24)) {
                let name = cstr(&f, stroff + u32_at(&f, s) as usize).to_string();
                let shndx = u16_at(&f, s + 6);
                syms.push((name, u64_at(&f, s + 8), shndx != 0));
            }
        }

        let resolve = |index: usize| -> anyhow::Result<u64> {
            let (name, value, defined) = syms.get(index).context("relocation names no symbol")?;
            if *defined {
                Ok(base as u64 + value)
            } else {
                import(name).with_context(|| format!("{path:?} imports `{name}`, which this loader does not provide"))
            }
        };
        if let Some(d) = dynamic {
            let mut tags = HashMap::new();
            let mut at = d;
            loop {
                let tag = u64::from_le_bytes(mem[at..at + 8].try_into().unwrap());
                if tag == DT_NULL {
                    break;
                }
                tags.insert(tag, u64::from_le_bytes(mem[at + 8..at + 16].try_into().unwrap()) as usize);
                at += 16;
            }
            for (start, len) in [
                (tags.get(&DT_RELA), tags.get(&DT_RELASZ)),
                (tags.get(&DT_JMPREL), tags.get(&DT_PLTRELSZ)),
            ]
            .into_iter()
            .filter_map(|(a, b)| Some((*a?, *b?)))
            {
                for r in (start..start + len).step_by(24) {
                    let offset = u64::from_le_bytes(mem[r..r + 8].try_into().unwrap()) as usize;
                    let info = u64::from_le_bytes(mem[r + 8..r + 16].try_into().unwrap());
                    let addend = i64::from_le_bytes(mem[r + 16..r + 24].try_into().unwrap());
                    let (sym, kind) = ((info >> 32) as usize, info as u32);
                    let value = match kind {
                        R_X86_64_RELATIVE => (base as u64).wrapping_add_signed(addend),
                        R_X86_64_64 => resolve(sym)?.wrapping_add_signed(addend),
                        R_X86_64_GLOB_DAT | R_X86_64_JUMP_SLOT => resolve(sym)?,
                        other => bail!("{path:?}: unsupported relocation type {other}"),
                    };
                    mem[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
                }
            }
        }

        let symbols = syms
            .into_iter()
            .filter(|(n, _, d)| *d && !n.is_empty())
            .map(|(n, v, _)| (n, base as u64 + v))
            .collect();
        let mut old = 0;
        // Safety: the whole mapping. Writable too: kernels may keep data and a GOT in it.
        unsafe {
            ensure!(
                VirtualProtect(base, size, PAGE_EXECUTE_READWRITE, &mut old) != 0,
                "VirtualProtect for {path:?} failed"
            );
            FlushInstructionCache(GetCurrentProcess(), base, size);
        }
        let mut image = image;
        image.symbols = symbols;
        Ok(image)
    }

    /// Path this library was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The address of the defined symbol `name`.
    pub fn symbol(&self, name: &str) -> anyhow::Result<*const core::ffi::c_void> {
        self.symbols
            .get(name)
            .map(|&a| a as *const core::ffi::c_void)
            .with_context(|| format!("{:?} has no symbol `{name}`", self.path))
    }
}

impl Drop for ElfImage {
    fn drop(&mut self) {
        // Safety: the allocation made in `load`.
        unsafe { VirtualFree(self.base, 0, MEM_RELEASE) };
        let _ = self.size;
    }
}
