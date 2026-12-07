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

//! Units of every enabled backend behind one erased type (teenygrad#390).
//!
//! [`crate::model::BackendModel`] is typed by its backend, so one model runs on one backend.
//! A [`Unit`] erases the backend: it compiles an op's forward kernel for its own target,
//! allocates a [`UnitBuffer`], and queues a launch of [`PackedArgs`], which already erase a
//! kernel's arguments. [`Units`] holds the units of several devices, of any enabled backends,
//! side by side.
//!
//! A buffer is a [`UnitBuffer`], an enum over the enabled backends' buffer types, so a buffer
//! is typed by the backend that made it, and so by its memory domain. Every unit of one
//! device shares one variant: the K3's `x100` and `a100` groups both allocate
//! [`UnitBuffer::Riscv`], in [`MemoryDomain::Host`]. A CUDA unit allocates
//! [`UnitBuffer::Cuda`], in [`MemoryDomain::Device`].
//!
//! Nothing copies between domains yet; that is teenygrad#391. The typed model is still what
//! runs a schedule on the K3's groups.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, anyhow, ensure};
use teeny_core::device::Device as _;
use teeny_core::device::backend::Backend;
use teeny_core::device::buffer::Buffer as _;
use teeny_core::device::program::Program as _;
use teeny_core::device::topology::{MemoryDomain, UnitId, UnitInfo};
use teeny_core::model::{ExecutableOp, RawPtr};

use crate::ExecKernel;
use crate::model::{PackedArgs, PackedKernel, SharedProgram};

/// A buffer of `f32` words on backend `B`'s device.
type BufferOf<'a, B> = <<B as Backend>::Device<'a> as teeny_core::device::Device<'a>>::Buffer<f32>;

/// A buffer of `f32` words from a [`Unit`], typed by the backend that allocated it.
pub enum UnitBuffer<'a> {
    /// A CUDA device's memory.
    #[cfg(feature = "cuda")]
    Cuda(BufferOf<'a, teeny_cuda::backend::CudaBackend>),
    /// Host memory, from the RISC-V backend.
    #[cfg(any(feature = "riscv", feature = "host"))]
    Riscv(BufferOf<'a, teeny_riscv::backend::RiscvExplicit>),
    /// Host memory, from the x86 backend.
    #[cfg(any(feature = "x86", feature = "host"))]
    X86(BufferOf<'a, teeny_x86::backend::X86Explicit>),
}

/// Runs `$body` with `$b` bound to the typed buffer inside `$buffer`, whichever variant.
macro_rules! each_buffer {
    ($buffer:expr, $b:ident => $body:expr) => {
        match $buffer {
            #[cfg(feature = "cuda")]
            UnitBuffer::Cuda($b) => $body,
            #[cfg(any(feature = "riscv", feature = "host"))]
            UnitBuffer::Riscv($b) => $body,
            #[cfg(any(feature = "x86", feature = "host"))]
            UnitBuffer::X86($b) => $body,
        }
    };
}

impl UnitBuffer<'_> {
    /// The name of the backend that allocated it.
    pub fn backend(&self) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            UnitBuffer::Cuda(_) => <teeny_cuda::backend::CudaBackend as Backend>::NAME,
            #[cfg(any(feature = "riscv", feature = "host"))]
            UnitBuffer::Riscv(_) => <teeny_riscv::backend::RiscvExplicit as Backend>::NAME,
            #[cfg(any(feature = "x86", feature = "host"))]
            UnitBuffer::X86(_) => <teeny_x86::backend::X86Explicit as Backend>::NAME,
        }
    }

    /// The address a kernel argument passes for it, in its own memory domain.
    pub fn as_raw_ptr(&self) -> RawPtr {
        each_buffer!(self, b => b.as_raw_ptr())
    }

    /// Copies `src` in, from the start of the buffer.
    pub fn to_device(&mut self, src: &[f32]) -> Result<()> {
        each_buffer!(self, b => b.to_device(src))
    }

    /// Copies the buffer's first `dst.len()` words out.
    pub fn to_host(&self, dst: &mut [f32]) -> Result<()> {
        each_buffer!(self, b => b.to_host(dst))
    }
}

/// A backend whose buffers a [`UnitBuffer`] can hold: every enabled backend.
pub trait ErasedBackend: Backend {
    /// `buffer`, as a [`UnitBuffer`].
    fn wrap(buffer: BufferOf<'_, Self>) -> UnitBuffer<'_>;

    /// The typed buffer inside `buffer`, if this backend allocated it.
    fn unwrap<'b, 'a>(buffer: &'b UnitBuffer<'a>) -> Option<&'b BufferOf<'a, Self>>;
}

#[cfg(feature = "cuda")]
impl ErasedBackend for teeny_cuda::backend::CudaBackend {
    fn wrap(buffer: BufferOf<'_, Self>) -> UnitBuffer<'_> {
        UnitBuffer::Cuda(buffer)
    }

    fn unwrap<'b, 'a>(buffer: &'b UnitBuffer<'a>) -> Option<&'b BufferOf<'a, Self>> {
        #[allow(
            unreachable_patterns,
            reason = "the only variant when CUDA is the only backend"
        )]
        match buffer {
            UnitBuffer::Cuda(b) => Some(b),
            _ => None,
        }
    }
}

#[cfg(any(feature = "riscv", feature = "host"))]
impl<const HOST: bool> ErasedBackend for teeny_riscv::backend::RiscvBackend<HOST> {
    fn wrap(buffer: BufferOf<'_, Self>) -> UnitBuffer<'_> {
        UnitBuffer::Riscv(buffer)
    }

    fn unwrap<'b, 'a>(buffer: &'b UnitBuffer<'a>) -> Option<&'b BufferOf<'a, Self>> {
        #[allow(
            unreachable_patterns,
            reason = "the only variant when RISC-V is the only backend"
        )]
        match buffer {
            UnitBuffer::Riscv(b) => Some(b),
            _ => None,
        }
    }
}

#[cfg(any(feature = "x86", feature = "host"))]
impl<const HOST: bool> ErasedBackend for teeny_x86::backend::X86Backend<HOST> {
    fn wrap(buffer: BufferOf<'_, Self>) -> UnitBuffer<'_> {
        UnitBuffer::X86(buffer)
    }

    fn unwrap<'b, 'a>(buffer: &'b UnitBuffer<'a>) -> Option<&'b BufferOf<'a, Self>> {
        #[allow(
            unreachable_patterns,
            reason = "the only variant when x86 is the only backend"
        )]
        match buffer {
            UnitBuffer::X86(b) => Some(b),
            _ => None,
        }
    }
}

/// A program [`Unit::compile`] loaded, which only that unit can queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgramId {
    unit: u64,
    index: usize,
}

/// One unit of a device, of any enabled backend.
pub trait Unit<'a> {
    /// What the device says about the unit: its id on the device, name, capability and
    /// memory domain.
    fn info(&self) -> &UnitInfo;

    /// The name of the unit's backend.
    fn backend(&self) -> &'static str;

    /// The memory the unit's kernels read and write directly.
    fn domain(&self) -> MemoryDomain {
        self.info().domain
    }

    /// Compiles `op`'s forward kernel for the unit's own target, or finds it in the kernel
    /// cache, and loads it. `force` recompiles.
    fn compile(&self, op: &dyn ExecutableOp, force: bool) -> Result<ProgramId>;

    /// A zeroed buffer of `words` `f32`s in the unit's memory domain.
    fn alloc(&self, words: usize) -> Result<UnitBuffer<'a>>;

    /// Launches `program` over `grid` with `args`, whose pointers are in the unit's domain,
    /// without waiting for it. Launches queued on one unit run in order.
    fn queue(&self, program: ProgramId, grid: [u32; 3], args: PackedArgs) -> Result<()>;

    /// Waits for everything queued on the unit.
    fn finish(&self) -> Result<()>;
}

/// Where each [`BackendUnit`]'s [`ProgramId`]s get their `unit`.
static NEXT_UNIT: AtomicU64 = AtomicU64::new(0);

/// A [`Unit`] of backend `B`: unit `info.id` of `device`.
pub struct BackendUnit<'a, B: ErasedBackend> {
    device: &'a B::Device<'a>,
    info: UnitInfo,
    target: B::Target,
    /// Tells this unit's [`ProgramId`]s from any other's.
    token: u64,
    programs: RefCell<Vec<SharedProgram<'a, B>>>,
    /// The events of launches queued and not yet waited for.
    pending: RefCell<Vec<<B::Device<'a> as teeny_core::device::Device<'a>>::Event>>,
}

impl<'a, B: ErasedBackend> BackendUnit<'a, B> {
    /// Every unit of `device`, unit 0 first, each with its own target.
    pub fn all(device: &'a B::Device<'a>) -> Result<Vec<Self>> {
        let infos = device.units().context("listing the device's units")?;
        let mut targets = B::unit_targets(device).context("the device's targets")?;
        infos
            .into_iter()
            .map(|info| {
                let target = targets
                    .iter()
                    .position(|(id, _)| *id == info.id)
                    .map(|at| targets.swap_remove(at).1)
                    .ok_or_else(|| {
                        anyhow!(
                            "{} unit {} ({}) has no target to compile for",
                            B::NAME,
                            info.id,
                            info.name
                        )
                    })?;
                Ok(Self {
                    device,
                    info,
                    target,
                    token: NEXT_UNIT.fetch_add(1, Ordering::Relaxed),
                    programs: RefCell::new(Vec::new()),
                    pending: RefCell::new(Vec::new()),
                })
            })
            .collect()
    }
}

impl<'a, B: ErasedBackend> Unit<'a> for BackendUnit<'a, B> {
    fn info(&self) -> &UnitInfo {
        &self.info
    }

    fn backend(&self) -> &'static str {
        B::NAME
    }

    fn compile(&self, op: &dyn ExecutableOp, force: bool) -> Result<ProgramId> {
        let path = B::compile_kernel(&ExecKernel(op), &self.target, force, false)
            .with_context(|| format!("compiling {} for {}", op.name(), self.info.name))?;
        let program = crate::model::loaded_program::<B>(&path, &self.target)?;
        let mut programs = self.programs.borrow_mut();
        programs.push(program);
        Ok(ProgramId {
            unit: self.token,
            index: programs.len() - 1,
        })
    }

    fn alloc(&self, words: usize) -> Result<UnitBuffer<'a>> {
        let mut buffer = self
            .device
            .buffer::<f32>(words)
            .with_context(|| format!("allocating {words} words on {}", self.info.name))?;
        buffer.to_device(&vec![0.0; words])?;
        Ok(B::wrap(buffer))
    }

    fn queue(&self, program: ProgramId, grid: [u32; 3], args: PackedArgs) -> Result<()> {
        ensure!(
            program.unit == self.token,
            "{} ({}) was given a program another unit compiled",
            self.info.id,
            self.info.name
        );
        let programs = self.programs.borrow();
        let program = &programs[program.index];
        // A kernel's scratch, if it needs any (CUDA's TMA descriptors), is the device's to
        // give in `launch`, as in a model's uncaptured run.
        let cfg = program.launch_config(grid);
        if self.info.id == UnitId::WHOLE_DEVICE {
            self.device.launch::<PackedKernel>(program, &cfg, args)
        } else {
            let event =
                self.device
                    .launch_on::<PackedKernel>(self.info.id, program, &cfg, args, &[])?;
            self.pending.borrow_mut().push(event);
            Ok(())
        }
        .with_context(|| format!("launching on {} ({})", self.info.id, self.info.name))
    }

    fn finish(&self) -> Result<()> {
        for event in self.pending.borrow_mut().drain(..) {
            self.device.synchronize(&event)?;
        }
        Ok(())
    }
}

/// The units of several devices, each of any enabled backend.
#[derive(Default)]
pub struct Units<'a> {
    units: Vec<Box<dyn Unit<'a> + 'a>>,
}

impl<'a> Units<'a> {
    /// No units.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds every unit of `device`, a device of backend `B`.
    pub fn add<B: ErasedBackend>(&mut self, device: &'a B::Device<'a>) -> Result<()> {
        for unit in BackendUnit::<B>::all(device)? {
            self.units.push(Box::new(unit));
        }
        Ok(())
    }

    /// Every unit, in the order they were added.
    pub fn iter(&self) -> impl Iterator<Item = &(dyn Unit<'a> + 'a)> {
        self.units.iter().map(|unit| &**unit)
    }

    /// The unit called `name` (a core group's, such as `x100`), if one is.
    pub fn by_name(&self, name: &str) -> Option<&(dyn Unit<'a> + 'a)> {
        self.iter().find(|unit| unit.info().name == name)
    }

    /// The memory domains the units are in, each once, in the order first seen.
    pub fn domains(&self) -> Vec<MemoryDomain> {
        let mut domains = Vec::new();
        for unit in self.iter() {
            if !domains.contains(&unit.domain()) {
                domains.push(unit.domain());
            }
        }
        domains
    }
}
