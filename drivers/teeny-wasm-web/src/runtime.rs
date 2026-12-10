// Copyright (c) 2026 teenygrad (https://teenygrad.org).
// Licensed under the Apache License, Version 2.0.

use std::cell::Cell;

use js_sys::{Array, Float32Array, Function, Object, Reflect, Uint8Array, WebAssembly};
use wasm_bindgen::{JsCast, JsValue};

use crate::{RESERVED_BYTES, STACK_BYTES, imports, imports_shared_memory};

const PAGE: u32 = 65536;

/// One kernel argument, in signature order.
#[derive(Debug, Clone, Copy)]
pub enum Arg {
    /// A buffer: its byte offset in the runtime's memory (from [`Runtime::alloc`]).
    Ptr(u32),
    /// An `i32` scalar.
    I32(i32),
    /// An `f32` scalar.
    F32(f32),
}

impl Arg {
    pub(crate) fn to_js(self) -> JsValue {
        match self {
            Arg::Ptr(p) => JsValue::from(p),
            Arg::I32(v) => JsValue::from(v),
            Arg::F32(v) => JsValue::from(v),
        }
    }
}

/// A loaded kernel module.
pub struct Kernel {
    pub(crate) module: WebAssembly::Module,
    pub(crate) exports: Object,
    /// Its constant data, restored before it runs (every module's data sits at the same address).
    pub(crate) data: Vec<u8>,
    pub(crate) id: u32,
}

impl Kernel {
    /// Whether the module exports `entry`.
    pub fn has_entry(&self, entry: &str) -> bool {
        Reflect::get(&self.exports, &entry.into())
            .map(|f| f.is_function())
            .unwrap_or(false)
    }

    pub(crate) fn entry(&self, entry: &str) -> Result<Function, JsValue> {
        Reflect::get(&self.exports, &entry.into())?
            .dyn_into::<Function>()
            .map_err(|_| JsValue::from_str(&format!("kernel does not export {entry}")))
    }
}

/// A clonable handle on a [`Runtime`]'s memory (see [`Runtime::view`]).
#[derive(Clone)]
pub struct MemoryView(WebAssembly::Memory);

impl MemoryView {
    /// Reads `len` `f32`s at `ptr`.
    pub fn read_f32(&self, ptr: u32, len: usize) -> Vec<f32> {
        let mut out = vec![0f32; len];
        Float32Array::new_with_byte_offset_and_length(&self.0.buffer(), ptr, len as u32)
            .copy_to(&mut out);
        out
    }
}

/// One `WebAssembly.Memory` holding the tensors, and the kernels that run on it.
pub struct Runtime {
    pub(crate) memory: WebAssembly::Memory,
    shared: bool,
    pub(crate) base: u32,
    top: u32,
    resident: Cell<Option<u32>>,
    next_id: u32,
}

impl Runtime {
    /// A runtime with a fresh memory; `shared` for kernels built with the threaded capability.
    pub fn new(shared: bool) -> Result<Self, JsValue> {
        Self::with_base(shared, RESERVED_BYTES)
    }

    pub(crate) fn with_base(shared: bool, base: u32) -> Result<Self, JsValue> {
        let desc = Object::new();
        Reflect::set(
            &desc,
            &"initial".into(),
            &JsValue::from((16 * 1024 * 1024) / PAGE),
        )?;
        Reflect::set(
            &desc,
            &"maximum".into(),
            &JsValue::from((1024 * 1024 * 1024) / PAGE),
        )?;
        Reflect::set(&desc, &"shared".into(), &JsValue::from(shared))?;
        let memory = WebAssembly::Memory::new(&desc)?;
        Ok(Self {
            memory,
            shared,
            base,
            top: base,
            resident: Cell::new(None),
            next_id: 0,
        })
    }

    /// Whether this page can run a [`crate::Pool`]: it is cross-origin isolated, so shared
    /// memory exists.
    pub fn threads_available() -> bool {
        imports::cross_origin_isolated()
    }

    /// Whether the memory is shared.
    pub fn shared(&self) -> bool {
        self.shared
    }

    /// Compiles and instantiates a kernel module from its bytes (synchronously: kernels are a
    /// few KB). Its memory sharing must match the runtime's.
    pub fn load(&mut self, bytes: &[u8]) -> Result<Kernel, JsValue> {
        let wants_shared = imports_shared_memory(bytes);
        if wants_shared != self.shared {
            return Err(JsValue::from_str(if wants_shared {
                "kernel imports a shared memory (threaded build): use a shared runtime or a Pool"
            } else {
                "kernel imports an unshared memory: compile it with the threads capability to run it on a shared memory"
            }));
        }
        let module = WebAssembly::Module::new(&Uint8Array::from(bytes))?;
        let instance =
            WebAssembly::Instance::new(&module, &imports::for_module(&module, &self.memory)?)?;
        let exports = instance.exports();
        let global_u32 = |name: &str| -> Option<u32> {
            let g = Reflect::get(&exports, &name.into()).ok()?;
            Reflect::get(&g, &"value".into())
                .ok()?
                .as_f64()
                .map(|v| v as u32)
        };
        let data_end = global_u32("__data_end").unwrap_or(STACK_BYTES);
        let heap_base = global_u32("__heap_base").unwrap_or(data_end);
        if heap_base > crate::COUNTER_ADDR {
            return Err(JsValue::from_str(&format!(
                "kernel needs {heap_base} bytes of stack and data, more than {}",
                crate::COUNTER_ADDR
            )));
        }
        let data = self.bytes(STACK_BYTES, data_end.saturating_sub(STACK_BYTES));
        let id = self.next_id;
        self.next_id += 1;
        self.resident.set(Some(id));
        Ok(Kernel {
            module,
            exports,
            data,
            id,
        })
    }

    /// Allocates `bytes` (64-byte aligned), growing the memory as needed; returns the offset.
    pub fn alloc(&mut self, bytes: u32) -> u32 {
        let ptr = self.top.div_ceil(64) * 64;
        let end = ptr + bytes;
        let have = self.byte_length();
        if end > have {
            self.memory.grow((end - have).div_ceil(PAGE));
        }
        self.top = end;
        ptr
    }

    /// Frees every allocation.
    pub fn reset(&mut self) {
        self.top = self.base;
    }

    /// The current allocation mark, for [`Self::release_to`].
    pub fn mark(&self) -> u32 {
        self.top
    }

    /// Frees everything allocated after `mark`.
    pub fn release_to(&mut self, mark: u32) {
        self.top = mark.max(self.base);
    }

    /// Allocates a buffer holding `data`; returns its offset.
    pub fn upload_f32(&mut self, data: &[f32]) -> u32 {
        let ptr = self.alloc((data.len() * 4) as u32);
        self.write_f32(ptr, data);
        ptr
    }

    /// Writes `data` at `ptr`.
    pub fn write_f32(&self, ptr: u32, data: &[f32]) {
        Float32Array::new_with_byte_offset_and_length(&self.buffer(), ptr, data.len() as u32)
            .copy_from(data);
    }

    /// A handle on this runtime's memory that reads tensors without borrowing the runtime, for
    /// reading a [`crate::Pool`] launch's output in its `done` callback.
    pub fn view(&self) -> MemoryView {
        MemoryView(self.memory.clone())
    }

    /// Reads `len` `f32`s at `ptr`.
    pub fn read_f32(&self, ptr: u32, len: usize) -> Vec<f32> {
        let mut out = vec![0f32; len];
        Float32Array::new_with_byte_offset_and_length(&self.buffer(), ptr, len as u32)
            .copy_to(&mut out);
        out
    }

    /// Runs `entry` once per program id in `grid` (`[x, y, z]`, x fastest) on this thread. The
    /// runtime appends TritonCPU's `pid_x, pid_y, pid_z, grid_x, grid_y, grid_z` to `args`.
    pub fn launch(
        &self,
        kernel: &Kernel,
        entry: &str,
        args: &[Arg],
        grid: [u32; 3],
    ) -> Result<(), JsValue> {
        let f = kernel.entry(entry)?;
        self.make_resident(kernel);
        let call = Array::new();
        for a in args {
            call.push(&a.to_js());
        }
        let n = args.len() as u32;
        for _ in 0..3 {
            call.push(&JsValue::from(0));
        }
        for g in grid {
            call.push(&JsValue::from(g));
        }
        let [gx, gy, gz] = grid;
        for z in 0..gz {
            call.set(n + 2, JsValue::from(z));
            for y in 0..gy {
                call.set(n + 1, JsValue::from(y));
                for x in 0..gx {
                    call.set(n, JsValue::from(x));
                    f.apply(&JsValue::NULL, &call)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn make_resident(&self, kernel: &Kernel) {
        if self.resident.get() != Some(kernel.id) {
            if !kernel.data.is_empty() {
                Uint8Array::new_with_byte_offset_and_length(
                    &self.buffer(),
                    STACK_BYTES,
                    kernel.data.len() as u32,
                )
                .copy_from(&kernel.data);
            }
            self.resident.set(Some(kernel.id));
        }
    }

    pub(crate) fn buffer(&self) -> JsValue {
        self.memory.buffer()
    }

    fn byte_length(&self) -> u32 {
        Reflect::get(&self.buffer(), &"byteLength".into())
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as u32
    }

    fn bytes(&self, at: u32, len: u32) -> Vec<u8> {
        let mut out = vec![0u8; len as usize];
        if len > 0 {
            Uint8Array::new_with_byte_offset_and_length(&self.buffer(), at, len).copy_to(&mut out);
        }
        out
    }
}
