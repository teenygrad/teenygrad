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

//! The few Level Zero calls this backend makes, bound at run time from `libze_loader.so.1`.

use std::ffi::{CStr, CString, c_void};
use std::sync::OnceLock;

use anyhow::{Context as _, Result, bail};

type Handle = *mut c_void;

const STYPE_CONTEXT_DESC: u32 = 0xd;
const STYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
const STYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
const STYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
const STYPE_MODULE_DESC: u32 = 0x1b;
const STYPE_KERNEL_DESC: u32 = 0x1d;
const STYPE_EVENT_POOL_DESC: u32 = 0x10;
const STYPE_EVENT_DESC: u32 = 0x11;
const STYPE_DEVICE_PROPERTIES: u32 = 0x3;
const EVENT_POOL_HOST_VISIBLE_KERNEL_TIMESTAMP: u32 = 0x1 | 0x4;
/// Timestamp events per pool; a full pool is harvested (after a sync) and reused.
const TIMING_EVENTS: u32 = 8192;
const MODULE_FORMAT_IL_SPIRV: u32 = 0;
const QUEUE_MODE_SYNCHRONOUS: u32 = 1;
const QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
const QUEUE_FLAG_IN_ORDER: u32 = 1 << 1;
const STYPE_COMMAND_LIST_DESC: u32 = 0xf;
const LIST_FLAG_IN_ORDER: u32 = 1 << 3;

#[repr(C)]
struct ListDesc {
    stype: u32,
    p_next: *const c_void,
    ordinal: u32,
    flags: u32,
}

#[repr(C)]
struct ContextDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}
#[repr(C)]
struct QueueDesc {
    stype: u32,
    p_next: *const c_void,
    ordinal: u32,
    index: u32,
    flags: u32,
    mode: u32,
    priority: u32,
}
#[repr(C)]
struct DeviceAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    ordinal: u32,
}
#[repr(C)]
struct HostAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}
#[repr(C)]
struct ModuleDesc {
    stype: u32,
    p_next: *const c_void,
    format: u32,
    input_size: usize,
    input: *const u8,
    build_flags: *const i8,
    constants: *const c_void,
}
#[repr(C)]
struct KernelDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    name: *const i8,
}
#[repr(C)]
struct EventPoolDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    count: u32,
}
#[repr(C)]
struct EventDesc {
    stype: u32,
    p_next: *const c_void,
    index: u32,
    signal: u32,
    wait: u32,
}
#[repr(C)]
#[derive(Default)]
struct KernelTimestamp {
    global_start: u64,
    global_end: u64,
    context_start: u64,
    context_end: u64,
}
#[repr(C)]
struct GroupCount {
    x: u32,
    y: u32,
    z: u32,
}

macro_rules! api {
    ($($name:ident: fn($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($arg),*) -> u32,)* _lib: libloading::Library }
        impl Api {
            fn load() -> Result<Self> {
                // Safety: the system Level Zero loader; its initialisers are its own.
                let lib = unsafe { libloading::Library::new("libze_loader.so.1") }
                    .context("loading libze_loader.so.1 (Intel's GPU driver stack)")?;
                // Safety: each symbol is the Level Zero function of that name and signature.
                unsafe {
                    Ok(Self {
                        $($name: *lib.get(concat!(stringify!($name), "\0").as_bytes())
                            .with_context(|| concat!("resolving ", stringify!($name)))?,)*
                        _lib: lib,
                    })
                }
            }
        }
    };
}

api! {
    zeInit: fn(u32);
    zeDriverGet: fn(*mut u32, *mut Handle);
    zeDeviceGet: fn(Handle, *mut u32, *mut Handle);
    zeContextCreate: fn(Handle, *const ContextDesc, *mut Handle);
    zeCommandListCreateImmediate: fn(Handle, Handle, *const QueueDesc, *mut Handle);
    zeCommandQueueCreate: fn(Handle, Handle, *const QueueDesc, *mut Handle);
    zeCommandListCreate: fn(Handle, Handle, *const ListDesc, *mut Handle);
    zeCommandListClose: fn(Handle);
    zeCommandListReset: fn(Handle);
    zeCommandQueueExecuteCommandLists: fn(Handle, u32, *const Handle, Handle);
    zeCommandQueueSynchronize: fn(Handle, u64);
    zeMemAllocShared: fn(Handle, *const DeviceAllocDesc, *const HostAllocDesc, usize, usize, Handle, *mut *mut c_void);
    zeMemFree: fn(Handle, *mut c_void);
    zeModuleCreate: fn(Handle, Handle, *const ModuleDesc, *mut Handle, *mut Handle);
    zeModuleBuildLogGetString: fn(Handle, *mut usize, *mut i8);
    zeKernelCreate: fn(Handle, *const KernelDesc, *mut Handle);
    zeKernelSetGroupSize: fn(Handle, u32, u32, u32);
    zeKernelSetArgumentValue: fn(Handle, u32, usize, *const c_void);
    zeCommandListAppendLaunchKernel: fn(Handle, Handle, *const GroupCount, Handle, u32, *const Handle);
    zeCommandListHostSynchronize: fn(Handle, u64);
    zeCommandListAppendMemoryCopy: fn(Handle, *mut c_void, *const c_void, usize, Handle, u32, *const Handle);
    zeCommandListAppendMemoryFill: fn(Handle, *mut c_void, *const c_void, usize, usize, Handle, u32, *const Handle);
    zeDeviceGetProperties: fn(Handle, *mut u8);
    zeEventPoolCreate: fn(Handle, *const EventPoolDesc, u32, *const Handle, *mut Handle);
    zeEventCreate: fn(Handle, *const EventDesc, *mut Handle);
    zeEventHostReset: fn(Handle);
    zeEventQueryKernelTimestamp: fn(Handle, *mut KernelTimestamp);
}

fn check(rc: u32, what: &str) -> Result<()> {
    if rc != 0 {
        bail!("{what} failed with Level Zero error {rc:#x}");
    }
    Ok(())
}

/// The process's Level Zero GPU: driver, device, a context and an immediate command list.
pub(crate) struct Gpu {
    api: Api,
    context: Handle,
    device: Handle,
    list: Handle,
    /// Launches queued since the last [`Gpu::sync`].
    pending: std::sync::atomic::AtomicBool,
    /// GPU time per kernel, with `TEENY_XPU_TIMING=<file>`.
    timing: Option<std::sync::Mutex<Timing>>,
    /// Unless `TEENY_XPU_BATCH=0` (or timing or sync mode is on): work goes into
    /// regular command lists, each submitted to a queue once it holds that many
    /// commands (256 by default), rather than one at a time through the immediate list.
    batch: Option<std::sync::Mutex<Batch>>,
}

/// Regular command lists filled in turn and submitted to one in-order queue.
struct Batch {
    queue: Handle,
    lists: Vec<Handle>,
    /// The list being filled, and the commands in it.
    current: usize,
    appended: u32,
    per_list: u32,
    context: Handle,
    device: Handle,
}

impl Batch {
    fn list(&self) -> Handle {
        self.lists[self.current]
    }

    /// Submits the list being filled, if it holds anything, and moves to the next.
    fn submit(&mut self, api: &Api) -> Result<()> {
        if self.appended == 0 {
            return Ok(());
        }
        let list = self.list();
        // Safety: a regular list of this context, submitted to its queue.
        unsafe {
            check((api.zeCommandListClose)(list), "zeCommandListClose")?;
            check(
                (api.zeCommandQueueExecuteCommandLists)(self.queue, 1, &list, std::ptr::null_mut()),
                "zeCommandQueueExecuteCommandLists",
            )?;
        }
        self.current += 1;
        self.appended = 0;
        if self.current == self.lists.len() {
            self.lists.push(new_list(api, self.context, self.device)?);
        }
        Ok(())
    }

    /// Counts a command just appended, submitting the list once it is full.
    fn appended(&mut self, api: &Api) -> Result<()> {
        self.appended += 1;
        if self.appended >= self.per_list { self.submit(api) } else { Ok(()) }
    }

    /// Submits what is left, waits for the queue, and readies every list for reuse.
    fn finish(&mut self, api: &Api) -> Result<()> {
        self.submit(api)?;
        // Safety: the queue and lists are this batch's own.
        unsafe {
            check((api.zeCommandQueueSynchronize)(self.queue, u64::MAX), "zeCommandQueueSynchronize")?;
            for &list in &self.lists[..self.current] {
                check((api.zeCommandListReset)(list), "zeCommandListReset")?;
            }
        }
        self.current = 0;
        Ok(())
    }
}

fn new_list(api: &Api, context: Handle, device: Handle) -> Result<Handle> {
    let desc = ListDesc { stype: STYPE_COMMAND_LIST_DESC, p_next: std::ptr::null(), ordinal: 0, flags: LIST_FLAG_IN_ORDER };
    let mut list = std::ptr::null_mut();
    // Safety: a valid descriptor and out-pointer.
    check(unsafe { (api.zeCommandListCreate)(context, device, &desc, &mut list) }, "zeCommandListCreate")?;
    Ok(list)
}

/// Kernel execution times from Level Zero timestamp events.
struct Timing {
    file: std::path::PathBuf,
    /// Nanoseconds per timer tick, and the valid bits of a kernel timestamp.
    ns_per_tick: f64,
    valid_bits: u32,
    events: Vec<Handle>,
    /// Launches since the last harvest: (kernel name, event index).
    recorded: Vec<(std::sync::Arc<str>, usize)>,
    /// Name -> (total ns, launches).
    totals: std::collections::BTreeMap<String, (f64, u64)>,
    /// Host waits for the GPU (`Gpu::sync` with launches pending).
    waits: u64,
}

// Safety: Level Zero handles may be used from any thread; launches go through `GPU_LOCK`.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// One launch at a time: arguments are set on the shared kernel object, then appended.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl Gpu {
    /// The first GPU, opened once per process.
    pub(crate) fn get() -> Result<&'static Gpu> {
        static GPU: OnceLock<std::result::Result<Gpu, String>> = OnceLock::new();
        GPU.get_or_init(|| Gpu::open().map_err(|e| format!("{e:#}")))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn open() -> Result<Gpu> {
        let api = Api::load()?;
        // Safety: Level Zero calls with valid out-pointers, as its API documents.
        unsafe {
            check((api.zeInit)(1), "zeInit(GPU only)")?;
            let mut n = 0u32;
            check((api.zeDriverGet)(&mut n, std::ptr::null_mut()), "zeDriverGet")?;
            if n == 0 {
                bail!("no Level Zero GPU driver (is libze-intel-gpu1 installed?)");
            }
            let mut drivers = vec![std::ptr::null_mut(); n as usize];
            check((api.zeDriverGet)(&mut n, drivers.as_mut_ptr()), "zeDriverGet")?;
            let driver = drivers[0];
            let mut m = 0u32;
            check((api.zeDeviceGet)(driver, &mut m, std::ptr::null_mut()), "zeDeviceGet")?;
            if m == 0 {
                bail!("the Level Zero driver lists no GPU");
            }
            let mut devices = vec![std::ptr::null_mut(); m as usize];
            check((api.zeDeviceGet)(driver, &mut m, devices.as_mut_ptr()), "zeDeviceGet")?;
            let device = devices[0];
            let mut context = std::ptr::null_mut();
            let desc = ContextDesc { stype: STYPE_CONTEXT_DESC, p_next: std::ptr::null(), flags: 0 };
            check((api.zeContextCreate)(driver, &desc, &mut context), "zeContextCreate")?;
            // In order, asynchronous: launches queue without waiting, and the host waits
            // (`sync`) only before it reads or writes a buffer. `TEENY_XPU_SYNC=1` waits
            // after every launch instead, for debugging.
            let qdesc = QueueDesc {
                stype: STYPE_COMMAND_QUEUE_DESC,
                p_next: std::ptr::null(),
                ordinal: 0,
                index: 0,
                // In order: a fill or launch starts only after everything appended before
                // it, which reusing a buffer for the next op relies on.
                flags: QUEUE_FLAG_IN_ORDER,
                mode: if std::env::var("TEENY_XPU_SYNC").is_ok_and(|v| v == "1") {
                    QUEUE_MODE_SYNCHRONOUS
                } else {
                    QUEUE_MODE_ASYNCHRONOUS
                },
                priority: 0,
            };
            let mut list = std::ptr::null_mut();
            check((api.zeCommandListCreateImmediate)(context, device, &qdesc, &mut list), "zeCommandListCreateImmediate")?;
            let timing = match std::env::var("TEENY_XPU_TIMING") {
                Ok(file) if !file.is_empty() => Some(std::sync::Mutex::new(Timing::new(&api, context, device, file.into())?)),
                _ => None,
            };
            // Regular command lists, submitted 256 commands at a time, keep the GPU fed
            // with less host work per launch than the immediate list (75 to 67 ms a
            // token on Inkling-2-Mini). TEENY_XPU_BATCH=<n> changes the count; 0 uses the
            // immediate list.
            let per_list = std::env::var("TEENY_XPU_BATCH").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(256);
            let sync_mode = std::env::var("TEENY_XPU_SYNC").is_ok_and(|v| v == "1");
            let batch = match Some(per_list).filter(|_| !sync_mode) {
                Some(n) if n > 0 && timing.is_none() => {
                    let mut queue = std::ptr::null_mut();
                    check((api.zeCommandQueueCreate)(context, device, &qdesc, &mut queue), "zeCommandQueueCreate")?;
                    let first = new_list(&api, context, device)?;
                    Some(std::sync::Mutex::new(Batch {
                        queue, lists: vec![first], current: 0, appended: 0, per_list: n, context, device,
                    }))
                }
                _ => None,
            };
            Ok(Gpu { api, context, device, list, pending: std::sync::atomic::AtomicBool::new(false), timing, batch })
        }
    }

    /// `bytes` of shared memory, zeroed, 64-byte aligned.
    pub(crate) fn alloc(&self, bytes: usize) -> Result<*mut u8> {
        let ddesc = DeviceAllocDesc { stype: STYPE_DEVICE_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0, ordinal: 0 };
        let hdesc = HostAllocDesc { stype: STYPE_HOST_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0 };
        let mut ptr = std::ptr::null_mut();
        // Safety: valid descriptors and out-pointer.
        unsafe {
            check(
                (self.api.zeMemAllocShared)(self.context, &ddesc, &hdesc, bytes.max(1), 64, self.device, &mut ptr),
                "zeMemAllocShared",
            )?;
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes);
        }
        Ok(ptr.cast())
    }

    /// Waits for every queued launch to finish.
    pub(crate) fn sync(&self) -> Result<()> {
        // Checked and cleared under the lock that launches set it under, so a launch
        // cannot slip in between another thread's check and its wait.
        let _one = GPU_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(b) = &self.batch {
            if self.pending.swap(false, std::sync::atomic::Ordering::AcqRel) {
                b.lock().unwrap_or_else(std::sync::PoisonError::into_inner).finish(&self.api)?;
            }
            return Ok(());
        }
        if self.pending.swap(false, std::sync::atomic::Ordering::AcqRel) {
            // Safety: the process's command list.
            check(unsafe { (self.api.zeCommandListHostSynchronize)(self.list, u64::MAX) }, "zeCommandListHostSynchronize")?;
            if let Some(t) = &self.timing {
                let mut t = t.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                t.waits += 1;
                t.harvest(&self.api)?;
            }
        }
        Ok(())
    }

    /// Queues `bytes` of zeros into `ptr`, in order with the launches and without waiting.
    pub(crate) fn fill_zero(&self, ptr: *mut u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _one = GPU_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let zero = 0u32;
        self.pending.store(true, std::sync::atomic::Ordering::Release);
        // Safety: `ptr` is a live shared allocation of at least `bytes`.
        check(
            unsafe {
                (self.api.zeCommandListAppendMemoryFill)(
                    self.target(),
                    ptr.cast(),
                    (&zero as *const u32).cast(),
                    if bytes % 4 == 0 { 4 } else { 1 },
                    bytes,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            },
            "zeCommandListAppendMemoryFill",
        )?;
        self.count_append()
    }

    /// Queues a copy of `bytes` from `src` to `dst`, in order with the launches and
    /// without waiting. The ranges must not overlap.
    pub(crate) fn copy(&self, dst: *mut u8, src: *const u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _one = GPU_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.pending.store(true, std::sync::atomic::Ordering::Release);
        // Safety: both are live shared allocations of at least `bytes`.
        check(
            unsafe {
                (self.api.zeCommandListAppendMemoryCopy)(
                    self.target(),
                    dst.cast(),
                    src.cast(),
                    bytes,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            },
            "zeCommandListAppendMemoryCopy",
        )?;
        self.count_append()
    }

    /// Frees memory from [`Self::alloc`], once no queued launch can still use it.
    pub(crate) fn free(&self, ptr: *mut u8) {
        let _ = self.sync();
        // Safety: `ptr` came from `alloc` on this context.
        unsafe { (self.api.zeMemFree)(self.context, ptr.cast()) };
    }

    /// Builds `spirv` and creates its kernel `name`.
    pub(crate) fn kernel(&self, spirv: &[u8], name: &str, build_flags: &str) -> Result<Kernel> {
        let flags = CString::new(build_flags)?;
        let cname = CString::new(name)?;
        let desc = ModuleDesc {
            stype: STYPE_MODULE_DESC,
            p_next: std::ptr::null(),
            format: MODULE_FORMAT_IL_SPIRV,
            input_size: spirv.len(),
            input: spirv.as_ptr(),
            build_flags: flags.as_ptr(),
            constants: std::ptr::null(),
        };
        let (mut module, mut log) = (std::ptr::null_mut(), std::ptr::null_mut());
        // Safety: valid descriptors; the log is read back on failure.
        unsafe {
            let rc = (self.api.zeModuleCreate)(self.context, self.device, &desc, &mut module, &mut log);
            if rc != 0 {
                let mut size = 0usize;
                (self.api.zeModuleBuildLogGetString)(log, &mut size, std::ptr::null_mut());
                let mut text = vec![0i8; size.max(1)];
                (self.api.zeModuleBuildLogGetString)(log, &mut size, text.as_mut_ptr());
                let text = CStr::from_ptr(text.as_ptr()).to_string_lossy();
                bail!("building {name} for the GPU failed ({rc:#x}): {text}");
            }
            let kdesc = KernelDesc { stype: STYPE_KERNEL_DESC, p_next: std::ptr::null(), flags: 0, name: cname.as_ptr() };
            let mut kernel = std::ptr::null_mut();
            check((self.api.zeKernelCreate)(module, &kdesc, &mut kernel), "zeKernelCreate")?;
            Ok(Kernel { handle: kernel, name: name.into() })
        }
    }

    /// Launches `kernel` with `args` (each a little-endian value of its own size), then,
    /// for a Triton kernel (`scratch`), a null global-scratch pointer and, when `shared` > 0,
    /// that much local memory.
    pub(crate) fn launch(&self, kernel: &Kernel, group: u32, grid: [u32; 3], args: &[Vec<u8>], scratch: bool, shared: usize) -> Result<()> {
        let _one = GPU_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Safety: argument values outlive the calls that copy them; the kernel is live.
        unsafe {
            check((self.api.zeKernelSetGroupSize)(kernel.handle, group, 1, 1), "zeKernelSetGroupSize")?;
            let mut i = 0u32;
            for a in args {
                check((self.api.zeKernelSetArgumentValue)(kernel.handle, i, a.len(), a.as_ptr().cast()), "zeKernelSetArgumentValue")?;
                i += 1;
            }
            if scratch {
                let null = 0u64;
                check((self.api.zeKernelSetArgumentValue)(kernel.handle, i, 8, (&null as *const u64).cast()), "global scratch")?;
                i += 1;
            }
            if shared > 0 {
                check((self.api.zeKernelSetArgumentValue)(kernel.handle, i, shared, std::ptr::null()), "shared memory")?;
            }
            let groups = GroupCount { x: grid[0], y: grid[1], z: grid[2] };
            let mut signal = std::ptr::null_mut();
            if let Some(t) = &self.timing {
                let mut t = t.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if t.recorded.len() == t.events.len() {
                    // Every event is in use: wait, harvest, and start the pool over.
                    check((self.api.zeCommandListHostSynchronize)(self.list, u64::MAX), "zeCommandListHostSynchronize")?;
                    t.harvest(&self.api)?;
                }
                let index = t.recorded.len();
                signal = t.events[index];
                t.recorded.push((std::sync::Arc::clone(&kernel.name), index));
            }
            self.pending.store(true, std::sync::atomic::Ordering::Release);
            check(
                (self.api.zeCommandListAppendLaunchKernel)(self.target(), kernel.handle, &groups, signal, 0, std::ptr::null()),
                "zeCommandListAppendLaunchKernel",
            )?;
        }
        self.count_append()
    }

    /// The list work is appended to: the batch's current list, or the immediate one.
    fn target(&self) -> Handle {
        match &self.batch {
            Some(b) => b.lock().unwrap_or_else(std::sync::PoisonError::into_inner).list(),
            None => self.list,
        }
    }

    fn count_append(&self) -> Result<()> {
        match &self.batch {
            Some(b) => b.lock().unwrap_or_else(std::sync::PoisonError::into_inner).appended(&self.api),
            None => Ok(()),
        }
    }
}

/// A Level Zero kernel object; kept for the life of the process.
pub(crate) struct Kernel {
    handle: Handle,
    name: std::sync::Arc<str>,
}
// Safety: used only under `GPU_LOCK`.
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Timing {
    fn new(api: &Api, context: Handle, device: Handle, file: std::path::PathBuf) -> Result<Timing> {
        // Safety: valid descriptors and out-pointers.
        unsafe {
            // ze_device_properties_t: timerResolution (ns per tick for this stype) at byte
            // 80, kernelTimestampValidBits at 92.
            let mut props = [0u8; 1024];
            props[..4].copy_from_slice(&STYPE_DEVICE_PROPERTIES.to_le_bytes());
            check((api.zeDeviceGetProperties)(device, props.as_mut_ptr()), "zeDeviceGetProperties")?;
            let ns_per_tick = u64::from_le_bytes(props[80..88].try_into().unwrap()) as f64;
            let valid_bits = u32::from_le_bytes(props[92..96].try_into().unwrap());
            let desc = EventPoolDesc {
                stype: STYPE_EVENT_POOL_DESC,
                p_next: std::ptr::null(),
                flags: EVENT_POOL_HOST_VISIBLE_KERNEL_TIMESTAMP,
                count: TIMING_EVENTS,
            };
            let mut pool = std::ptr::null_mut();
            check((api.zeEventPoolCreate)(context, &desc, 1, &device, &mut pool), "zeEventPoolCreate")?;
            let mut events = Vec::with_capacity(TIMING_EVENTS as usize);
            for index in 0..TIMING_EVENTS {
                let edesc = EventDesc { stype: STYPE_EVENT_DESC, p_next: std::ptr::null(), index, signal: 0, wait: 0 };
                let mut e = std::ptr::null_mut();
                check((api.zeEventCreate)(pool, &edesc, &mut e), "zeEventCreate")?;
                events.push(e);
            }
            Ok(Timing { file, ns_per_tick: ns_per_tick.max(1e-3), valid_bits, events, recorded: Vec::new(), totals: Default::default(), waits: 0 })
        }
    }

    /// Adds up the finished launches' times, resets their events and rewrites the file:
    /// one line per kernel, `total_ms<TAB>launches<TAB>name`.
    fn harvest(&mut self, api: &Api) -> Result<()> {
        if self.recorded.is_empty() {
            return Ok(());
        }
        let waits = self.waits;
        let mask = if self.valid_bits >= 64 || self.valid_bits == 0 { u64::MAX } else { (1u64 << self.valid_bits) - 1 };
        for (name, index) in self.recorded.drain(..) {
            let mut ts = KernelTimestamp::default();
            // Safety: an event from this pool, signalled by a finished launch.
            unsafe {
                check((api.zeEventQueryKernelTimestamp)(self.events[index], &mut ts), "zeEventQueryKernelTimestamp")?;
                (api.zeEventHostReset)(self.events[index]);
            }
            let ticks = ts.context_end.wrapping_sub(ts.context_start) & mask;
            let entry = self.totals.entry(name.to_string()).or_default();
            entry.0 += ticks as f64 * self.ns_per_tick;
            entry.1 += 1;
        }
        let text: String = self
            .totals
            .iter()
            .map(|(name, (ns, n))| format!("{:.3}\t{}\t{}\n", ns / 1e6, n, name))
            .chain(std::iter::once(format!("0\t{waits}\t(host waits)\n")))
            .collect();
        std::fs::write(&self.file, text)?;
        Ok(())
    }
}
