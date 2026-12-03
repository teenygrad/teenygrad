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

//! Lays a kernel's arguments out in a CPU calling convention's registers and stack slots.
//!
//! A kernel's argument list is only known at run time (from
//! [`teeny_core::device::program::KernelArgs::visit_args`]), so it can't be called through a
//! Rust function type written for it. Instead [`Frame::new`] lays the arguments out exactly as
//! the ABI would for a call to the kernel's real signature -- integer registers, floating-point
//! registers, then the stack -- and the launcher calls the entry point through one fixed
//! signature that fills every argument register and [`STACK_SLOTS`] stack slots from a
//! [`Frame`]. The callee reads only the slots its real signature uses; the rest are ignored,
//! which the ABI allows because the caller owns (and pops) the outgoing argument area.
//!
//! The two conventions differ in one place: where a float goes once the float registers are
//! full. RISC-V's `lp64d` passes it like an integer (an integer register, then the stack);
//! x86_64 System V puts it on the stack, leaving the integer registers to integers. Both are
//! plain data here, so both are unit-tested on every host; only the call itself needs the
//! architecture.

use teeny_core::device::program::ArgVisitor;

/// The most integer or float argument registers any supported ABI has (RISC-V's eight).
pub(crate) const MAX_REGS: usize = 8;

/// Stack slots the fixed call signature passes. Generous for a Triton kernel: pointers and
/// scalars past the integer registers, plus the six program-id/grid arguments TritonCPU
/// appends.
pub(crate) const STACK_SLOTS: usize = 32;

/// Where a float goes once the float argument registers are full.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatOverflow {
    /// Passed like an integer of the same width: an integer register, then the stack
    /// (RISC-V psABI, "Hardware Floating-point Calling Convention").
    LikeAnInteger,
    /// Straight to the stack (x86_64 System V).
    Stack,
}

/// A calling convention's argument registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Abi {
    /// Integer argument registers, at most [`MAX_REGS`].
    pub(crate) int_regs: usize,
    /// Floating-point argument registers, at most [`MAX_REGS`].
    pub(crate) float_regs: usize,
    /// Where a float goes once the float registers are full.
    pub(crate) float_overflow: FloatOverflow,
    /// Whether an `f32` in a 64-bit float register must be NaN-boxed (upper 32 bits all
    /// ones), or a single-precision instruction reading it sees the canonical NaN.
    pub(crate) nan_box_f32: bool,
}

impl Abi {
    /// x86_64 System V: `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`, and `xmm0`-`xmm7`.
    #[cfg_attr(not(any(target_arch = "x86_64", test)), allow(dead_code))]
    pub(crate) const SYSV_X86_64: Abi = Abi {
        int_regs: 6,
        float_regs: 8,
        float_overflow: FloatOverflow::Stack,
        nan_box_f32: false,
    };

    /// RISC-V `lp64d`: `a0`-`a7`, and `fa0`-`fa7`.
    #[cfg_attr(not(any(target_arch = "riscv64", test)), allow(dead_code))]
    pub(crate) const LP64D: Abi = Abi {
        int_regs: 8,
        float_regs: 8,
        float_overflow: FloatOverflow::LikeAnInteger,
        nan_box_f32: true,
    };
}

/// One kernel argument, in the classes that decide where it goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Slot {
    /// An integer-class value (pointer, bool, integer), already widened to 64 bits.
    Int(u64),
    /// An `f32`.
    F32(f32),
    /// An `f64`.
    F64(f64),
}

/// A kernel call's arguments, assigned to registers and stack slots.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Frame {
    /// The integer argument registers, in order; those past the ABI's count stay zero.
    pub(crate) int_regs: [u64; MAX_REGS],
    /// The float argument registers as raw 64-bit contents (an `f32` in the low 32 bits,
    /// NaN-boxed where the ABI requires).
    pub(crate) float_regs: [u64; MAX_REGS],
    /// The outgoing stack argument area, one 8-byte slot per spilled argument, the first at
    /// the lowest address.
    pub(crate) stack: [u64; STACK_SLOTS],
}

impl Frame {
    /// Lays out `args` for `abi`, followed by TritonCPU's program-id/grid arguments (`pid_x`,
    /// `pid_y`, `pid_z` as `i32`, then `grid_x`, `grid_y`, `grid_z` as `u32`), with the
    /// program-id slots zeroed for [`Self::set_program_id`] to fill in.
    ///
    /// Returns `None` if the arguments need more than [`STACK_SLOTS`] stack slots.
    pub(crate) fn new(abi: &Abi, args: &[Slot], grid: [u32; 3]) -> Option<(Frame, ProgramIdSlots)> {
        let mut frame = Frame {
            int_regs: [0; MAX_REGS],
            float_regs: [0; MAX_REGS],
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
            if is_float && next_float < abi.float_regs {
                frame.float_regs[next_float] = match slot {
                    Slot::F32(_) if abi.nan_box_f32 => 0xffff_ffff_0000_0000 | bits,
                    _ => bits,
                };
                next_float += 1;
                return Some(Location::FloatReg(next_float - 1));
            }
            let int_class = !is_float || abi.float_overflow == FloatOverflow::LikeAnInteger;
            if int_class && next_int < abi.int_regs {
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

/// RISC-V's psABI widens every integer narrower than 32 bits to 32 bits according to its own
/// signedness, then sign-extends the 32-bit value to 64 bits -- so a `u32` is sign-extended
/// too. x86_64 System V leaves the upper bits undefined and LLVM-compiled callees widen what
/// they read themselves, so the same extension is valid there.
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
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "riscv64")),
        allow(dead_code)
    )]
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

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(abi: &Abi, args: &[Slot]) -> Frame {
        let (mut frame, pid) = Frame::new(abi, args, [4, 5, 6]).unwrap();
        frame.set_program_id(&pid, [1, 2, 3]);
        frame
    }

    mod lp64d {
        use super::*;

        fn layout(args: &[Slot]) -> Frame {
            super::layout(&Abi::LP64D, args)
        }

        #[test]
        fn test_integers_fill_a_registers_then_the_stack() {
            let args: Vec<Slot> = (10..14).map(Slot::Int).collect();
            let frame = layout(&args);
            // 4 arguments, then pid x/y/z and grid x/y/z.
            assert_eq!(frame.int_regs, [10, 11, 12, 13, 1, 2, 3, 4]);
            assert_eq!(&frame.stack[..3], &[5, 6, 0]);
        }

        #[test]
        fn test_floats_use_fa_registers_independently_of_integers() {
            let frame = layout(&[Slot::Int(7), Slot::F32(1.5), Slot::F64(2.5), Slot::Int(8)]);
            assert_eq!(&frame.int_regs[..2], &[7, 8]);
            assert_eq!(
                frame.float_regs[0],
                0xffff_ffff_0000_0000 | u64::from(1.5f32.to_bits())
            );
            assert_eq!(frame.float_regs[1], 2.5f64.to_bits());
            assert_eq!(frame.int_regs[2..5], [1, 2, 3]);
        }

        #[test]
        fn test_floats_past_fa7_go_to_a_registers_then_the_stack() {
            let mut args: Vec<Slot> = (0..8).map(|i| Slot::F32(i as f32)).collect();
            args.push(Slot::F32(9.0));
            args.extend((0..7).map(Slot::Int));
            args.push(Slot::F64(10.0));
            let frame = layout(&args);
            assert_eq!(frame.int_regs[0], u64::from(9.0f32.to_bits()));
            assert_eq!(frame.int_regs[1..], [0, 1, 2, 3, 4, 5, 6]);
            assert_eq!(frame.stack[0], 10.0f64.to_bits());
            // Then the program id and grid.
            assert_eq!(&frame.stack[1..7], &[1, 2, 3, 4, 5, 6]);
        }

        #[test]
        fn test_too_many_arguments_is_an_error() {
            let args: Vec<Slot> = (0..(8 + STACK_SLOTS) as u64).map(Slot::Int).collect();
            assert!(Frame::new(&Abi::LP64D, &args, [1, 1, 1]).is_none());
        }
    }

    mod sysv_x86_64 {
        use super::*;

        fn layout(args: &[Slot]) -> Frame {
            super::layout(&Abi::SYSV_X86_64, args)
        }

        #[test]
        fn test_integers_fill_the_six_registers_then_the_stack() {
            let args: Vec<Slot> = (10..14).map(Slot::Int).collect();
            let frame = layout(&args);
            // 4 arguments, then pid x/y, and pid z and grid x/y/z on the stack.
            assert_eq!(frame.int_regs, [10, 11, 12, 13, 1, 2, 0, 0]);
            assert_eq!(&frame.stack[..5], &[3, 4, 5, 6, 0]);
        }

        #[test]
        fn test_floats_use_xmm_registers_independently_of_integers() {
            let frame = layout(&[Slot::Int(7), Slot::F32(1.5), Slot::F64(2.5), Slot::Int(8)]);
            assert_eq!(&frame.int_regs[..2], &[7, 8]);
            assert_eq!(frame.float_regs[0], u64::from(1.5f32.to_bits()));
            assert_eq!(frame.float_regs[1], 2.5f64.to_bits());
            assert_eq!(frame.int_regs[2..6], [1, 2, 3, 4]);
            assert_eq!(&frame.stack[..2], &[5, 6]);
        }

        #[test]
        fn test_floats_past_xmm7_go_to_the_stack_not_integer_registers() {
            let mut args: Vec<Slot> = (0..8).map(|i| Slot::F32(i as f32)).collect();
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
            assert_eq!(frame.int_regs[1..6], [1, 2, 3, 4, 5]);
            assert_eq!(frame.stack[2], 6);
        }

        #[test]
        fn test_integers_and_floats_share_the_stack_in_argument_order() {
            let mut args: Vec<Slot> = (0..6u64).map(Slot::Int).collect();
            args.extend((0..8).map(|i| Slot::F64(i as f64)));
            args.push(Slot::Int(100));
            args.push(Slot::F32(0.5));
            args.push(Slot::Int(101));
            let frame = layout(&args);
            assert_eq!(&frame.stack[..3], &[100, u64::from(0.5f32.to_bits()), 101]);
            assert_eq!(&frame.stack[3..9], &[1, 2, 3, 4, 5, 6]);
        }

        #[test]
        fn test_too_many_arguments_is_an_error() {
            let args: Vec<Slot> = (0..(6 + STACK_SLOTS) as u64).map(Slot::Int).collect();
            assert!(Frame::new(&Abi::SYSV_X86_64, &args, [1, 1, 1]).is_none());
        }
    }

    #[test]
    fn test_narrow_integers_are_sign_extended_from_32_bits() {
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
}
