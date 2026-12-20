// Copyright (c) 2026 teenygrad (https://teenygrad.org).
// Licensed under the Apache License, Version 2.0.

//! Runs teenygrad WebAssembly kernels (`teeny-wasm`'s `wasm32-teeny-kernel` modules) from a Rust
//! app in the browser: the Rust counterpart of `teeny-wasm/js/teeny-wasm.mjs`, for NSH apps.
//!
//! Each kernel module imports its memory (`env.memory`), so a [`Runtime`] owns one
//! `WebAssembly.Memory` holding every tensor, and kernel pointer arguments are byte offsets into
//! it. The app's own wasm memory is separate: tensors are copied in with [`Runtime::upload_f32`]
//! and out with [`Runtime::read_f32`].
//!
//! - [`Runtime::launch`] runs a kernel's program ids one after another on the calling thread.
//! - [`Pool`] runs them on Web Workers sharing the memory, for kernels compiled with
//!   `Capability::Threads` (a shared-memory import). Shared memory only exists on cross-origin
//!   isolated pages (COOP `same-origin` + COEP `require-corp`): see [`Runtime::threads_available`].
//!
//! Memory layout, matching teenyc's WasmBackend: a kernel's 1 MiB shadow stack at address 0 and
//! its constant data after it, all below [`RESERVED_BYTES`]; pool workers' stacks above that; then
//! the tensors.

#![warn(missing_docs)]

#[cfg(target_arch = "wasm32")]
mod imports;
#[cfg(target_arch = "wasm32")]
mod pool;
#[cfg(target_arch = "wasm32")]
mod runtime;

#[cfg(target_arch = "wasm32")]
pub use pool::Pool;
#[cfg(target_arch = "wasm32")]
pub use runtime::{Arg, Kernel, MemoryView, Runtime};

/// Bytes below which kernel modules keep their stack and constant data.
pub const RESERVED_BYTES: u32 = 4 * 1024 * 1024;
/// A kernel's own shadow stack, at address 0.
pub const STACK_BYTES: u32 = 1024 * 1024;
/// An i32 in the reserved region: the next unclaimed program id of a pool launch.
pub const COUNTER_ADDR: u32 = RESERVED_BYTES - 64;
/// The stack each pool worker gives its kernel instances.
pub const WORKER_STACK_BYTES: u32 = 256 * 1024;

/// Whether the kernel module in `bytes` imports a shared memory (compiled with the threaded
/// capability). Reads the import section: the JS API does not expose the shared flag.
pub fn imports_shared_memory(bytes: &[u8]) -> bool {
    let mut at = 8usize;
    let leb = |at: &mut usize| -> Option<u32> {
        let (mut v, mut shift) = (0u32, 0u32);
        loop {
            let byte = *bytes.get(*at)?;
            *at += 1;
            v |= u32::from(byte & 0x7f).checked_shl(shift).unwrap_or(0);
            shift += 7;
            if byte & 0x80 == 0 {
                return Some(v);
            }
        }
    };
    let mut parse = || -> Option<bool> {
        while at < bytes.len() {
            let id = bytes[at];
            at += 1;
            let size = leb(&mut at)? as usize;
            let end = at + size;
            if id == 2 {
                for _ in 0..leb(&mut at)? {
                    for _ in 0..2 {
                        let n = leb(&mut at)? as usize;
                        at += n;
                    }
                    let kind = *bytes.get(at)?;
                    at += 1;
                    let limits = |at: &mut usize| -> Option<u32> {
                        let flags = leb(at)?;
                        leb(at)?;
                        if flags & 1 != 0 {
                            leb(at)?;
                        }
                        Some(flags)
                    };
                    match kind {
                        0 => {
                            leb(&mut at)?;
                        }
                        1 => {
                            at += 1;
                            limits(&mut at)?;
                        }
                        2 => return Some(limits(&mut at)? & 2 != 0),
                        3 => at += 2,
                        _ => return Some(false),
                    }
                }
                return Some(false);
            }
            at = end;
        }
        Some(false)
    };
    parse().unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::imports_shared_memory;

    /// A module importing `env.memory` with the given limits flags (min 1, max 2).
    fn module(flags: u8) -> Vec<u8> {
        let mut m = b"\0asm\x01\0\0\0".to_vec();
        let body = [&[1u8][..], &[3], b"env", &[6], b"memory", &[2, flags, 1, 2]].concat();
        m.push(2);
        m.push(body.len() as u8);
        m.extend(body);
        m
    }

    #[test]
    fn test_reads_the_shared_flag() {
        assert!(imports_shared_memory(&module(3)));
        assert!(!imports_shared_memory(&module(1)));
        assert!(!imports_shared_memory(b"\0asm\x01\0\0\0"));
    }
}
