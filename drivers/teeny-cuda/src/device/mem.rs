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

//! Thin safe wrappers around the CUDA driver memory API.

use crate::cuda;
use crate::errors::{Error, Result};

/// Opaque CUDA device pointer (a virtual address in device memory).
pub type DevicePtr = cuda::CUdeviceptr;

/// Allocate `byte_size` bytes of device memory in the current CUDA context.
///
/// CUDA refuses an allocation of no bytes, so a tensor with no elements gets one byte: a
/// valid pointer that nothing reads.
pub fn alloc(byte_size: usize) -> Result<DevicePtr> {
    let mut ptr: DevicePtr = 0;
    let status = unsafe { cuda::cuMemAlloc_v2(&mut ptr, byte_size.max(1)) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(ptr)
}

/// Free a device allocation previously returned by [`alloc`].
pub fn free(ptr: DevicePtr) -> Result<()> {
    let status = unsafe { cuda::cuMemFree_v2(ptr) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Copy `count` elements of type `T` from host memory to device memory.
///
/// # Safety
/// `src` must be valid for `count` reads. `dst` must be a valid device
/// allocation of at least `count * size_of::<T>()` bytes.
pub unsafe fn copy_h_to_d<T>(dst: DevicePtr, src: *const T, count: usize) -> Result<()> {
    let status =
        unsafe { cuda::cuMemcpyHtoD_v2(dst, src.cast(), count * std::mem::size_of::<T>()) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Copy `count` elements of type `T` from device memory to host memory.
///
/// # Safety
/// `dst` must be valid for `count` writes. `src` must be a valid device
/// allocation of at least `count * size_of::<T>()` bytes.
pub unsafe fn copy_d_to_h<T>(dst: *mut T, src: DevicePtr, count: usize) -> Result<()> {
    let status =
        unsafe { cuda::cuMemcpyDtoH_v2(dst.cast(), src, count * std::mem::size_of::<T>()) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Copy `count` elements of type `T` from host memory to device memory on `stream`, after
/// the work issued to it before, without waiting for the copy.
///
/// # Safety
/// `src` must be valid for `count` reads, and stay valid and unchanged until `stream` has
/// done the copy. `dst` must be a valid device allocation of at least
/// `count * size_of::<T>()` bytes.
pub(crate) unsafe fn copy_h_to_d_async<T>(
    dst: DevicePtr,
    src: *const T,
    count: usize,
    stream: cuda::CUstream,
) -> Result<()> {
    let bytes = count * std::mem::size_of::<T>();
    let status = unsafe { cuda::cuMemcpyHtoDAsync_v2(dst, src.cast(), bytes, stream) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Copy `count` elements of type `T` from device memory to host memory on `stream`, after
/// the work issued to it before, and wait for the stream to get there.
///
/// # Safety
/// `dst` must be valid for `count` writes. `src` must be a valid device allocation of at
/// least `count * size_of::<T>()` bytes.
pub(crate) unsafe fn copy_d_to_h_on<T>(
    dst: *mut T,
    src: DevicePtr,
    count: usize,
    stream: cuda::CUstream,
) -> Result<()> {
    let bytes = count * std::mem::size_of::<T>();
    let status = unsafe { cuda::cuMemcpyDtoHAsync_v2(dst.cast(), src, bytes, stream) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    let status = unsafe { cuda::cuStreamSynchronize(stream) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Allocate `n_elems` elements of `T` in page-locked (pinned) host memory.
///
/// Pinned memory enables direct DMA for `cuMemcpyHtoD`/`cuMemcpyDtoH`,
/// bypassing the driver's internal staging buffer and achieving full PCIe
/// bandwidth. As in [`alloc`], no elements still gets a valid pointer.
pub fn alloc_host<T>(n_elems: usize) -> Result<*mut T> {
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let byte_size = (n_elems * std::mem::size_of::<T>()).max(1);
    let status = unsafe { cuda::cuMemAllocHost_v2(&mut ptr, byte_size) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(ptr.cast())
}

/// Free a pinned host allocation returned by [`alloc_host`].
///
/// # Safety
/// `ptr` must have been returned by [`alloc_host`] and not yet freed.
pub unsafe fn free_host<T>(ptr: *mut T) -> Result<()> {
    let status = unsafe { cuda::cuMemFreeHost(ptr.cast()) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Copy `num_rows` rows of `row_bytes` bytes from a device buffer with
/// `src_stride_bytes` row stride to a device buffer with `dst_stride_bytes`
/// row stride.  Used to depad TMA-aligned output tensors back to tight NCHW.
///
/// Issues a single `cuMemcpy2D` rather than one `cuMemcpyDtoD` per row,
/// letting the driver schedule the whole transfer as one unit.
pub fn copy_rows_d_to_d(
    dst: DevicePtr,
    dst_stride_bytes: usize,
    src: DevicePtr,
    src_stride_bytes: usize,
    row_bytes: usize,
    num_rows: usize,
) -> Result<()> {
    let params = cuda::CUDA_MEMCPY2D {
        srcMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
        srcDevice: src,
        srcPitch: src_stride_bytes,
        dstMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
        dstDevice: dst,
        dstPitch: dst_stride_bytes,
        WidthInBytes: row_bytes,
        Height: num_rows,
        ..Default::default()
    };
    let status = unsafe { cuda::cuMemcpy2D_v2(&params) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

fn check(status: cuda::CUresult) -> Result<()> {
    if status == cuda::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::from_cuda_error(status).into())
    }
}

/// The context device memory at `ptr` was allocated in.
pub fn context_of(ptr: DevicePtr) -> Result<cuda::CUcontext> {
    let mut context: cuda::CUcontext = std::ptr::null_mut();
    // SAFETY: `context` is a valid place for the CU_POINTER_ATTRIBUTE_CONTEXT attribute.
    check(unsafe {
        cuda::cuPointerGetAttribute(
            (&mut context as *mut cuda::CUcontext).cast(),
            cuda::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_CONTEXT,
            ptr,
        )
    })?;
    Ok(context)
}

/// The pairs of contexts (reader, peer) peer access was tried for, so it's tried once.
static PEERS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Lets `reader`, the current context, reach `peer`'s memory directly, where the GPUs can
/// (NVLink, or PCIe peer to peer): a peer copy then goes straight from one GPU to the other
/// rather than through host memory. Tried once per pair; where it can't, the copy still
/// works, staged by the driver.
fn enable_peer_access(reader: cuda::CUcontext, peer: cuda::CUcontext) {
    let pair = (reader as usize, peer as usize);
    let mut tried = PEERS.lock().unwrap_or_else(|e| e.into_inner());
    if tried.contains(&pair) {
        return;
    }
    tried.push(pair);
    // SAFETY: `peer` is a live context, the one a live allocation belongs to. A failure
    // (unsupported, two contexts on one GPU, already enabled) leaves the copy staged.
    let _ = unsafe { cuda::cuCtxEnablePeerAccess(peer, 0) };
}

/// Copies `bytes` from `src` to `dst`, device memory each, and waits for the copy. The two
/// may be in different contexts, on one GPU or two: a peer copy, direct where the GPUs allow
/// it. Issued in `dst`'s context, which is current again afterwards as it was before.
///
/// # Safety
///
/// `src` and `dst` must each address at least `bytes` bytes of live device memory.
pub unsafe fn copy_d_to_d(dst: DevicePtr, src: DevicePtr, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let dst_context = context_of(dst)?;
    let src_context = context_of(src)?;
    // SAFETY: `dst_context` is a live context; it is popped below on every path.
    check(unsafe { cuda::cuCtxPushCurrent_v2(dst_context) })?;
    let copied = (|| {
        if dst_context == src_context {
            // SAFETY: the caller's contract; the null stream of the current context.
            check(unsafe { cuda::cuMemcpyDtoDAsync_v2(dst, src, bytes, std::ptr::null_mut()) })?;
        } else {
            enable_peer_access(dst_context, src_context);
            // SAFETY: the caller's contract, with each pointer's own context.
            check(unsafe {
                cuda::cuMemcpyPeerAsync(
                    dst,
                    dst_context,
                    src,
                    src_context,
                    bytes,
                    std::ptr::null_mut(),
                )
            })?;
        }
        // SAFETY: the null stream of the current context, which the copy was issued on.
        check(unsafe { cuda::cuStreamSynchronize(std::ptr::null_mut()) })
    })();
    let mut popped: cuda::CUcontext = std::ptr::null_mut();
    // SAFETY: pops the context pushed above.
    let pop = check(unsafe { cuda::cuCtxPopCurrent_v2(&mut popped) });
    copied.and(pop)
}
