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

//! Assigns a kernel's arguments to x86_64 System V calling-convention slots.
//!
//! A kernel's argument list is only known at run time (from [`KernelArgs::visit_args`]), so it
//! can't be called through a Rust function type written for it. Instead [`Frame::new`] lays the
//! arguments out exactly as the System V ABI would for a call to the kernel's real signature --
//! the six integer registers (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`), the eight `xmm` registers,
//! then the stack -- and the launcher (built only on `x86_64`) calls the entry point through one
//! fixed signature that fills every argument register and [`STACK_SLOTS`] stack slots from a
//! [`Frame`]. The callee reads only the slots its real signature uses; the rest are ignored,
//! which the ABI allows because the caller owns (and pops) the outgoing argument area.
//!
//! Unlike RISC-V's `lp64d` (see teeny-riscv's twin of this module), a float that finds the
//! `xmm` registers full goes on the stack, not in an integer register: the two register classes
//! run out independently, and the stack takes whatever is left, in argument order.
//!
//! The layout itself is plain data, so it is unit-tested on every host; only the call needs
//! x86_64.
//!
//! Twin of teeny-riscv's `native.rs`: the library cache and launch loop are the same code, so a
//! fix to one belongs in the other.

use teeny_core::device::program::ArgVisitor;

/// Number of integer argument registers (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`).
pub(crate) const INT_REGS: usize = 6;

/// Number of floating-point argument registers (`xmm0`-`xmm7`).
pub(crate) const FLOAT_REGS: usize = 8;

/// Stack slots the fixed call signature passes. Generous for a Triton kernel: pointers and
/// scalars past the first six integer arguments, plus the six program-id/grid arguments
/// TritonCPU appends.
pub(crate) const STACK_SLOTS: usize = 32;

/// One kernel argument, in the System V classes that decide where it goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Slot {
    /// An INTEGER-class value (pointer, bool, integer), already widened to 64 bits.
    Int(u64),
    /// An `f32` (SSE class).
    F32(f32),
    /// An `f64` (SSE class).
    F64(f64),
}

/// A kernel call's arguments, assigned to registers and stack slots.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Frame {
    /// `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`.
    pub(crate) int_regs: [u64; INT_REGS],
    /// The low 64 bits of `xmm0`-`xmm7` (an `f32` in the low 32).
    pub(crate) float_regs: [u64; FLOAT_REGS],
    /// The outgoing stack argument area, one 8-byte slot per spilled argument, the first at the
    /// lowest address.
    pub(crate) stack: [u64; STACK_SLOTS],
}

impl Frame {
    /// Lays out `args` followed by TritonCPU's program-id/grid arguments (`pid_x`, `pid_y`,
    /// `pid_z` as `i32`, then `grid_x`, `grid_y`, `grid_z` as `u32`), with the program-id slots
    /// zeroed for [`Self::set_program_id`] to fill in.
    ///
    /// Returns `None` if the arguments need more than [`STACK_SLOTS`] stack slots.
    pub(crate) fn new(args: &[Slot], grid: [u32; 3]) -> Option<(Frame, ProgramIdSlots)> {
        let mut frame = Frame {
            int_regs: [0; INT_REGS],
            float_regs: [0; FLOAT_REGS],
            stack: [0; STACK_SLOTS],
        };
        let mut next_int = 0;
        let mut next_float = 0;
        let mut next_stack = 0;

        let mut place = |slot: Slot| -> Option<Location> {
            let (bits, is_float) = match slot {
                Slot::Int(v) => (v, false),
                Slot::F32(v) => (u64::from(v.to_bits()), true),
                Slot::F64(v) => (v.to_bits(), true),
            };
            if is_float && next_float < FLOAT_REGS {
                frame.float_regs[next_float] = bits;
                next_float += 1;
                Some(Location::FloatReg(next_float - 1))
            } else if !is_float && next_int < INT_REGS {
                frame.int_regs[next_int] = bits;
                next_int += 1;
                Some(Location::IntReg(next_int - 1))
            } else if next_stack < STACK_SLOTS {
                // An `f32` on the stack takes the low 4 bytes of its 8-byte slot.
                frame.stack[next_stack] = bits;
                next_stack += 1;
                Some(Location::Stack(next_stack - 1))
            } else {
                None
            }
        };

        for &arg in args {
            place(arg)?;
        }
        let pid = [
            place(Slot::Int(0))?,
            place(Slot::Int(0))?,
            place(Slot::Int(0))?,
        ];
        for n in grid {
            place(int_u32(n))?;
        }
        Some((frame, ProgramIdSlots(pid)))
    }

    /// Sets the program id this frame calls the kernel with.
    pub(crate) fn set_program_id(&mut self, slots: &ProgramIdSlots, pid: [u32; 3]) {
        for (location, id) in slots.0.iter().zip(pid) {
            let value = int_i32(id as i32);
            match *location {
                Location::IntReg(i) => self.int_regs[i] = value,
                Location::Stack(i) => self.stack[i] = value,
                Location::FloatReg(_) => unreachable!("program ids are integer-class"),
            }
        }
    }
}

/// Where [`Frame::new`] placed the three program-id arguments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProgramIdSlots([Location; 3]);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Location {
    IntReg(usize),
    FloatReg(usize),
    Stack(usize),
}

/// System V leaves the bits of a register above a narrow argument undefined, and LLVM-compiled
/// callees widen what they read themselves; extending to 64 bits (sign-extending from 32, as
/// RISC-V requires) is a valid choice for every callee and keeps the two launchers alike.
fn int_i32(v: i32) -> u64 {
    i64::from(v) as u64
}

fn int_u32(v: u32) -> Slot {
    Slot::Int(int_i32(v as i32))
}

/// Collects a kernel's arguments as [`Slot`]s.
#[derive(Default)]
pub(crate) struct SlotCollector(pub(crate) Vec<Slot>);

impl SlotCollector {
    /// The slots for `args`.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn collect<A: teeny_core::device::program::KernelArgs>(args: &A) -> Vec<Slot> {
        let mut collector = Self::default();
        args.visit_args(&mut collector);
        collector.0
    }
}

impl ArgVisitor for SlotCollector {
    fn visit_ptr(&mut self, ptr: *mut core::ffi::c_void) {
        self.0.push(Slot::Int(ptr as u64));
    }
    fn visit_bool(&mut self, val: bool) {
        self.0.push(Slot::Int(u64::from(val)));
    }
    fn visit_i8(&mut self, val: i8) {
        self.0.push(Slot::Int(int_i32(val.into())));
    }
    fn visit_i16(&mut self, val: i16) {
        self.0.push(Slot::Int(int_i32(val.into())));
    }
    fn visit_i32(&mut self, val: i32) {
        self.0.push(Slot::Int(int_i32(val)));
    }
    fn visit_i64(&mut self, val: i64) {
        self.0.push(Slot::Int(val as u64));
    }
    fn visit_u8(&mut self, val: u8) {
        self.0.push(Slot::Int(int_i32(val.into())));
    }
    fn visit_u16(&mut self, val: u16) {
        self.0.push(Slot::Int(int_i32(val.into())));
    }
    fn visit_u32(&mut self, val: u32) {
        self.0.push(int_u32(val));
    }
    fn visit_u64(&mut self, val: u64) {
        self.0.push(Slot::Int(val));
    }
    fn visit_f32(&mut self, val: f32) {
        self.0.push(Slot::F32(val));
    }
    fn visit_f64(&mut self, val: f64) {
        self.0.push(Slot::F64(val));
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use launcher::launch;

#[cfg(target_arch = "x86_64")]
mod launcher {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};

    use anyhow::{Result, anyhow, bail};
    use teeny_core::device::program::KernelArgs;

    use std::time::Duration;

    use super::{FLOAT_REGS, Frame, INT_REGS, STACK_SLOTS, SlotCollector};
    use crate::runtime::KernelLibrary;
    use crate::spin_pool::SpinPool;

    /// Every kernel entry point, called with all six integer registers, all eight `xmm`
    /// registers and [`STACK_SLOTS`] stack slots filled from a [`Frame`].
    #[rustfmt::skip]
    type Entry = unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64,
        f64, f64, f64, f64, f64, f64, f64, f64,
        u64, u64, u64, u64, u64, u64, u64, u64,
        u64, u64, u64, u64, u64, u64, u64, u64,
        u64, u64, u64, u64, u64, u64, u64, u64,
        u64, u64, u64, u64, u64, u64, u64, u64,
    );
    const _: () = assert!(INT_REGS == 6 && FLOAT_REGS == 8 && STACK_SLOTS == 32);

    /// Calls `frame`'s entry point. The `xmm` registers are passed as `f64`s carrying the
    /// frame's raw bits: an `f32` argument is read from the low 32 bits of its register, and
    /// moving a value between registers never changes its bits.
    ///
    /// # Safety
    /// `entry` must be a kernel entry point whose arguments `frame` was laid out for.
    #[rustfmt::skip]
    unsafe fn call(entry: Entry, frame: &Frame) {
        let a = &frame.int_regs;
        let f = frame.float_regs.map(f64::from_bits);
        let s = &frame.stack;
        unsafe {
            entry(
                a[0], a[1], a[2], a[3], a[4], a[5],
                f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15],
                s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23],
                s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31],
            )
        }
    }

    /// Kernel libraries this process has loaded, by path. A library stays loaded for the rest
    /// of the process, so every launch after the first is just a lookup.
    ///
    /// Resolved entry points are cached too, so a launch after the first costs one map
    /// lookup rather than a `dlsym` string search.
    #[derive(Default)]
    pub(crate) struct Libraries(Mutex<LoadedLibraries>);

    #[derive(Default)]
    pub(crate) struct LoadedLibraries {
        libraries: HashMap<PathBuf, Arc<KernelLibrary>>,
        entries: HashMap<(PathBuf, String), Entry>,
    }

    impl Libraries {
        /// The entry point `name` of the kernel library at `path`, loading the library
        /// on first use.
        fn entry(&self, path: &Path, name: &str) -> Result<Entry> {
            let key = (path.to_path_buf(), name.to_string());
            if let Some(entry) = self
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entries
                .get(&key)
            {
                return Ok(*entry);
            }
            let library = self.get(path)?;
            // Safety: the entry point TritonCPU generated takes the kernel's own arguments,
            // then the program id and grid, which is what the launcher's frame lays out.
            // The library stays loaded for the rest of the process (it is never removed
            // from the map), so the pointer stays valid.
            let entry: Entry = unsafe { std::mem::transmute(library.symbol(name)?) };
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entries
                .insert(key, entry);
            Ok(entry)
        }

        fn get(&self, path: &Path) -> Result<Arc<KernelLibrary>> {
            let mut loaded = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(library) = loaded.libraries.get(path) {
                return Ok(Arc::clone(library));
            }
            load_libm()?;
            let library = Arc::new(KernelLibrary::load(path)?);
            loaded
                .libraries
                .insert(path.to_path_buf(), Arc::clone(&library));
            Ok(library)
        }
    }

    /// Kernels call libm (e.g. `expf`) without listing it as a dependency, so make its symbols
    /// globally available before loading one -- as the QEMU trampoline does.
    fn load_libm() -> Result<()> {
        static LIBM: OnceLock<std::result::Result<(), String>> = OnceLock::new();
        LIBM.get_or_init(|| {
            use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
            // Safety: libm's initializers are the system's own.
            let libm = unsafe { Library::open(Some("libm.so.6"), RTLD_NOW | RTLD_GLOBAL) }
                .map_err(|e| format!("dlopen(libm.so.6) failed: {e}"))?;
            std::mem::forget(libm);
            Ok(())
        })
        .clone()
        .map_err(|e| anyhow!(e))
    }

    /// The threads launches spread their program ids over, created once:
    /// `TEENY_X86_THREADS` of them counting the launching thread (default: every core the
    /// process may use).
    ///
    /// Workers spin for `TEENY_X86_SPIN_US` microseconds (default 200) after a job before
    /// sleeping, so the thousands of short launches a model step makes reach awake threads
    /// instead of paying an OS wake-up each; see [`SpinPool`]. Every worker asks for AMX
    /// first (see [`crate::host::request_amx`]), since Linux grants it per thread.
    fn pool() -> &'static SpinPool {
        static POOL: OnceLock<SpinPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let env = |name: &str| {
                std::env::var(name)
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
            };
            let threads = env("TEENY_X86_THREADS")
                .or_else(|| std::thread::available_parallelism().ok().map(Into::into))
                .unwrap_or(1)
                .max(1);
            let spin = Duration::from_micros(env("TEENY_X86_SPIN_US").unwrap_or(200) as u64);
            SpinPool::new(threads, spin, |_| crate::host::request_amx())
        })
    }

    /// Runs the kernel `entry_point` from `library` once for every program id in `grid`, with
    /// `args`, in this process.
    ///
    /// Program ids are independent (as on a GPU), so they run in parallel on the
    /// [`pool`]'s threads. Every pointer in `args` addresses host memory the kernel reads and writes
    /// directly.
    pub(crate) fn launch<A: KernelArgs>(
        libraries: &Libraries,
        library: &Path,
        entry_point: &str,
        grid: [u32; 3],
        args: &A,
    ) -> Result<()> {
        crate::host::request_amx();
        let slots = SlotCollector::collect(args);
        let Some((frame, pid_slots)) = Frame::new(&slots, grid) else {
            bail!(
                "{entry_point} takes {} arguments, more than the x86_64 launcher passes on \
                 the stack ({STACK_SLOTS} slots)",
                slots.len()
            );
        };

        let entry = libraries.entry(library, entry_point)?;

        let [gx, gy, gz] = grid.map(u64::from);
        let total = gx * gy * gz;
        let pool = pool();
        let threads = (pool.threads() as u64).min(total).max(1);
        let next = AtomicU64::new(0);
        let run = || {
            let mut frame = frame.clone();
            // Hand out program ids in small chunks so uneven per-id costs still balance.
            let chunk = (total / (threads * 8)).max(1);
            loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= total {
                    break;
                }
                for id in start..(start + chunk).min(total) {
                    let pid = [id % gx, (id / gx) % gy, id / (gx * gy)].map(|n| n as u32);
                    frame.set_program_id(&pid_slots, pid);
                    // Safety: see `entry` above.
                    unsafe { call(entry, &frame) };
                }
            }
        };
        if threads == 1 {
            run();
        } else {
            // Every pool thread pulls chunks until none are left, so slower threads (an
            // efficiency core, or one sharing its core) simply take fewer.
            pool.run(&run);
        }
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use launcher::Libraries;

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(args: &[Slot]) -> Frame {
        let (mut frame, pid) = Frame::new(args, [4, 5, 6]).unwrap();
        frame.set_program_id(&pid, [1, 2, 3]);
        frame
    }

    #[test]
    fn integers_fill_the_six_registers_then_the_stack() {
        let args: Vec<Slot> = (10..14).map(Slot::Int).collect();
        let frame = layout(&args);
        // 4 arguments, then pid x/y, and pid z and grid x/y/z on the stack.
        assert_eq!(frame.int_regs, [10, 11, 12, 13, 1, 2]);
        assert_eq!(&frame.stack[..5], &[3, 4, 5, 6, 0]);
    }

    #[test]
    fn floats_use_xmm_registers_independently_of_integers() {
        let frame = layout(&[Slot::Int(7), Slot::F32(1.5), Slot::F64(2.5), Slot::Int(8)]);
        assert_eq!(&frame.int_regs[..2], &[7, 8]);
        assert_eq!(frame.float_regs[0], u64::from(1.5f32.to_bits()));
        assert_eq!(frame.float_regs[1], 2.5f64.to_bits());
        assert_eq!(frame.int_regs[2..], [1, 2, 3, 4]);
        assert_eq!(&frame.stack[..2], &[5, 6]);
    }

    #[test]
    fn floats_past_xmm7_go_to_the_stack_not_integer_registers() {
        let mut args: Vec<Slot> = (0..FLOAT_REGS).map(|i| Slot::F32(i as f32)).collect();
        args.push(Slot::F32(9.0));
        args.push(Slot::Int(42));
        args.push(Slot::F64(10.0));
        let frame = layout(&args);
        assert_eq!(frame.float_regs[7], u64::from(7.0f32.to_bits()));
        // The integer still gets the first integer register.
        assert_eq!(frame.int_regs[0], 42);
        // The spilled floats keep their order on the stack...
        assert_eq!(frame.stack[0], u64::from(9.0f32.to_bits()));
        assert_eq!(frame.stack[1], 10.0f64.to_bits());
        // ...and the program id and grid fill the integer registers before the stack.
        assert_eq!(frame.int_regs[1..], [1, 2, 3, 4, 5]);
        assert_eq!(frame.stack[2], 6);
    }

    #[test]
    fn integers_and_floats_share_the_stack_in_argument_order() {
        let mut args: Vec<Slot> = (0..INT_REGS as u64).map(Slot::Int).collect();
        args.extend((0..FLOAT_REGS).map(|i| Slot::F64(i as f64)));
        args.push(Slot::Int(100));
        args.push(Slot::F32(0.5));
        args.push(Slot::Int(101));
        let frame = layout(&args);
        assert_eq!(&frame.stack[..3], &[100, u64::from(0.5f32.to_bits()), 101]);
        assert_eq!(&frame.stack[3..9], &[1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn narrow_integers_are_sign_extended_from_32_bits() {
        let mut collector = SlotCollector::default();
        collector.visit_i8(-1);
        collector.visit_u8(0xff);
        collector.visit_i32(-2);
        collector.visit_u32(0x8000_0000);
        collector.visit_bool(true);
        assert_eq!(
            collector.0,
            [
                Slot::Int(u64::MAX),
                Slot::Int(0xff),
                Slot::Int(-2i64 as u64),
                Slot::Int(0xffff_ffff_8000_0000),
                Slot::Int(1),
            ]
        );
    }

    #[test]
    fn too_many_arguments_is_an_error() {
        let args: Vec<Slot> = (0..(INT_REGS + STACK_SLOTS) as u64)
            .map(Slot::Int)
            .collect();
        assert!(Frame::new(&args, [1, 1, 1]).is_none());
    }
}
