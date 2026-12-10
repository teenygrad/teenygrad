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

//! Hand-written CUDA kernels, compiled to PTX by the build script from `native/*.cu`,
//! for hosts that launch their own kernels: a model engine whose hot loop (fused MoE
//! GEMVs reading quantised blocks directly, say) is faster written by hand than
//! scheduled from Triton ops. A host loads a file's [`Module`], looks up its
//! [`Function`]s, and launches them on the current stream or into a
//! [`crate::device::graph::StepGraph`].

use std::path::PathBuf;

/// The PTX file of native kernel `name` (a `native/<name>.cu`), for loading as a
/// program; an error when the build had no nvcc to make it.
pub fn kernel(name: &str) -> anyhow::Result<PathBuf> {
    let path = PathBuf::from(env!("OUT_DIR")).join(format!("{name}.ptx"));
    anyhow::ensure!(
        path.exists(),
        "native CUDA kernel {name} was not built (no nvcc?)"
    );
    Ok(path)
}

/// A native PTX module loaded into the current context, for a host that launches its
/// kernels itself rather than through an op ([`Module::function`], [`launch`]).
pub struct Module(crate::cuda::CUmodule);

/// A kernel of a loaded [`Module`]: valid while the module is.
#[derive(Clone, Copy)]
pub struct Function(crate::cuda::CUfunction);

// Safety: driver handles, usable from any thread that makes their context current.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

fn check(status: crate::cuda::CUresult) -> anyhow::Result<()> {
    if status != crate::cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(crate::errors::Error::from_cuda_error(status).into());
    }
    Ok(())
}

impl Module {
    /// Loads native kernel file `name` (see [`kernel`]) into the current context.
    pub fn load(name: &str) -> anyhow::Result<Self> {
        let mut ptx = std::fs::read(kernel(name)?)?;
        ptx.push(0);
        let mut module = crate::cuda::CUmodule::default();
        check(unsafe { crate::cuda::cuModuleLoadData(&mut module, ptx.as_ptr().cast()) })?;
        Ok(Self(module))
    }

    /// The kernel `name` (its `extern "C"` name).
    pub fn function(&self, name: &str) -> anyhow::Result<Function> {
        let c = std::ffi::CString::new(name)?;
        let mut f = crate::cuda::CUfunction::default();
        check(unsafe { crate::cuda::cuModuleGetFunction(&mut f, self.0, c.as_ptr()) })
            .map_err(|e| e.context(format!("kernel {name}")))?;
        Ok(Function(f))
    }
}

impl Function {
    /// Lets the kernel launch with up to `bytes` of dynamic shared memory (past the
    /// default 48 KB a block).
    pub fn set_max_shared(&self, bytes: u32) -> anyhow::Result<()> {
        check(unsafe {
            crate::cuda::cuFuncSetAttribute(
                self.0,
                crate::cuda::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { crate::cuda::cuModuleUnload(self.0) };
    }
}

/// Queues `f` on the current context's default stream.
///
/// # Safety
/// `args` must point at one value per kernel parameter, of the parameter's type, and
/// every device pointer among them must be valid for what the kernel does with it.
pub unsafe fn launch(
    f: Function,
    grid: [u32; 3],
    block: u32,
    args: &mut [*mut std::ffi::c_void],
) -> anyhow::Result<()> {
    check(unsafe {
        crate::cuda::cuLaunchKernel(
            f.0,
            grid[0],
            grid[1],
            grid[2],
            block,
            1,
            1,
            0,
            std::ptr::null_mut(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    })
}

/// Queues `f` with `args`, each parameter's bytes in order: on the current stream, or
/// kept as part of the step a [`crate::device::graph::StepGraph`] on this thread is
/// recording.
pub fn launch_bytes(
    f: Function,
    grid: [u32; 3],
    block: u32,
    args: Vec<Vec<u8>>,
) -> anyhow::Result<()> {
    launch_bytes_shared(f, grid, block, 0, args)
}

/// [`launch_bytes`] with `shared` bytes of dynamic shared memory (see
/// [`Function::set_max_shared`] past 48 KB).
pub fn launch_bytes_shared(
    f: Function,
    grid: [u32; 3],
    block: u32,
    shared: u32,
    args: Vec<Vec<u8>>,
) -> anyhow::Result<()> {
    use crate::device::graph;
    if graph::recording() {
        graph::record(graph::Work::Kernel {
            func: f.0 as usize,
            grid,
            block: [block, 1, 1],
            shared,
            args,
        });
        return Ok(());
    }
    let mut store = args;
    let mut ptrs: Vec<*mut std::ffi::c_void> =
        store.iter_mut().map(|a| a.as_mut_ptr().cast()).collect();
    check(unsafe {
        crate::cuda::cuLaunchKernel(
            f.0,
            grid[0],
            grid[1],
            grid[2],
            block,
            1,
            1,
            shared,
            graph::current_stream(),
            ptrs.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    })
}
