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
pub fn alloc(byte_size: usize) -> Result<DevicePtr> {
    let mut ptr: DevicePtr = 0;
    let status = unsafe { cuda::cuMemAlloc_v2(&mut ptr, byte_size) };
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

/// [`copy_h_to_d`] queued on the current stream instead of waited for: the copy runs
/// after the stream's earlier work and before its later work. From pinned memory the
/// host goes on at once; pageable memory still waits for the stream to reach the copy.
///
/// # Safety
/// As [`copy_h_to_d`]; pinned `src` must stay valid and unchanged until the copy has run.
pub unsafe fn copy_h_to_d_queued<T>(dst: DevicePtr, src: *const T, count: usize) -> Result<()> {
    let status = unsafe {
        cuda::cuMemcpyHtoDAsync_v2(
            dst,
            src.cast(),
            count * std::mem::size_of::<T>(),
            super::graph::current_stream(),
        )
    };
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

/// Copy `count` elements of type `T` between two device allocations, which may
/// belong to different devices: with unified addressing the driver infers each
/// pointer's device, and without peer access it stages the copy through the host.
///
/// # Safety
/// `src` and `dst` must be valid device allocations of at least
/// [`copy_d_to_h`] queued on the current stream: into pinned memory the host goes on
/// at once, and the copy is done once the stream gets past it.
///
/// # Safety
/// `dst` must be pinned host memory holding `count` elements, left alone until then.
pub unsafe fn copy_d_to_h_queued<T>(dst: *mut T, src: DevicePtr, count: usize) -> Result<()> {
    let status = unsafe {
        cuda::cuMemcpyDtoHAsync_v2(
            dst.cast(),
            src,
            count * std::mem::size_of::<T>(),
            super::graph::current_stream(),
        )
    };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// `count * size_of::<T>()` bytes, and must not overlap.
pub unsafe fn copy_d_to_d<T>(dst: DevicePtr, src: DevicePtr, count: usize) -> Result<()> {
    if super::graph::recording() {
        super::graph::record(super::graph::Work::Copy {
            dst,
            src,
            bytes: count * std::mem::size_of::<T>(),
        });
        return Ok(());
    }
    // Queued on the current stream: the default one, or a step graph's capture.
    let status = unsafe {
        cuda::cuMemcpyAsync(
            dst,
            src,
            count * std::mem::size_of::<T>(),
            super::graph::current_stream(),
        )
    };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Zeroes `words` 32-bit words at `dst`, queued on the default stream after the work
/// before it: no host buffer of zeros, and no wait.
///
/// # Safety
/// `dst` must be a valid device allocation of at least `words * 4` bytes.
pub unsafe fn zero_words(dst: DevicePtr, words: usize) -> Result<()> {
    if super::graph::recording() {
        super::graph::record(super::graph::Work::Fill { dst, words });
        return Ok(());
    }
    let status = unsafe { cuda::cuMemsetD32Async(dst, 0, words, super::graph::current_stream()) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Copies `rows` rows of `width` bytes between device allocations whose rows start
/// `dst_pitch` and `src_pitch` bytes apart, as one queued copy on the current stream:
/// a prompt chunk interleaves its block states this way, which row by row was
/// thousands of copies.
///
/// # Safety
/// Both allocations must hold every row the pitches and `rows` reach.
pub unsafe fn copy_2d_d_to_d(
    dst: DevicePtr,
    dst_pitch: usize,
    src: DevicePtr,
    src_pitch: usize,
    width: usize,
    rows: usize,
) -> Result<()> {
    if super::graph::recording() {
        super::graph::record(super::graph::Work::Copy2d {
            dst,
            dst_pitch,
            src,
            src_pitch,
            width,
            rows,
        });
        return Ok(());
    }
    let params = cuda::CUDA_MEMCPY2D {
        srcMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
        srcDevice: src,
        srcPitch: src_pitch,
        dstMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
        dstDevice: dst,
        dstPitch: dst_pitch,
        WidthInBytes: width,
        Height: rows,
        ..Default::default()
    };
    let status = unsafe { cuda::cuMemcpy2DAsync_v2(&params, super::graph::current_stream()) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// Free and total memory of the current context's device, in bytes.
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    let status = unsafe { cuda::cuMemGetInfo_v2(&mut free, &mut total) };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok((free, total))
}

/// Allocate `n_elems` elements of `T` in page-locked (pinned) host memory.
///
/// Pinned memory enables direct DMA for `cuMemcpyHtoD`/`cuMemcpyDtoH`,
/// bypassing the driver's internal staging buffer and achieving full PCIe
/// bandwidth.
pub fn alloc_host<T>(n_elems: usize) -> Result<*mut T> {
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let status = unsafe { cuda::cuMemAllocHost_v2(&mut ptr, n_elems * std::mem::size_of::<T>()) };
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
