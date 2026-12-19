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

use alloc::{format, string::String};
use sha2::{Digest, Sha256};

/// Receives each argument of a kernel in order. Implement this on a backend-
/// specific "packer" struct (e.g. a CUDA arg-pointer array builder).
pub trait ArgVisitor {
    /// Visits a raw pointer argument.
    fn visit_ptr(&mut self, ptr: *mut core::ffi::c_void);
    /// Visits a `bool` argument.
    fn visit_bool(&mut self, val: bool);
    /// Visits an `i8` argument.
    fn visit_i8(&mut self, val: i8);
    /// Visits an `i16` argument.
    fn visit_i16(&mut self, val: i16);
    /// Visits an `i32` argument.
    fn visit_i32(&mut self, val: i32);
    /// Visits an `i64` argument.
    fn visit_i64(&mut self, val: i64);
    /// Visits a `u8` argument.
    fn visit_u8(&mut self, val: u8);
    /// Visits a `u16` argument.
    fn visit_u16(&mut self, val: u16);
    /// Visits a `u32` argument.
    fn visit_u32(&mut self, val: u32);
    /// Visits a `u64` argument.
    fn visit_u64(&mut self, val: u64);
    /// Visits an `f32` argument.
    fn visit_f32(&mut self, val: f32);
    /// Visits an `f64` argument.
    fn visit_f64(&mut self, val: f64);
}

/// Implemented by each concrete argument type; dispatches to the right
/// `ArgVisitor` method.
pub trait KernelArg {
    /// Visits `self` on `visitor`.
    fn visit<V: ArgVisitor>(&self, visitor: &mut V);
}

impl<T> KernelArg for *mut T {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_ptr(*self as *mut core::ffi::c_void);
    }
}

impl KernelArg for bool {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_bool(*self);
    }
}

impl KernelArg for i8 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_i8(*self);
    }
}

impl KernelArg for i16 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_i16(*self);
    }
}

impl KernelArg for i32 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_i32(*self);
    }
}

impl KernelArg for i64 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_i64(*self);
    }
}

impl KernelArg for u8 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_u8(*self);
    }
}

impl KernelArg for u16 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_u16(*self);
    }
}

impl KernelArg for u32 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_u32(*self);
    }
}

impl KernelArg for u64 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_u64(*self);
    }
}

impl KernelArg for f32 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_f32(*self);
    }
}

impl KernelArg for f64 {
    #[inline]
    fn visit<V: ArgVisitor>(&self, visitor: &mut V) {
        visitor.visit_f64(*self);
    }
}

/// Implemented for tuples of `KernelArg`s; visits each element in order.
/// The proc macro generates `type Args<'a> = (A, B, C, ...)` and the blanket
/// tuple impls below make that satisfy this bound automatically.
pub trait KernelArgs {
    /// Visits each element of `self` in order.
    fn visit_args<V: ArgVisitor>(&self, visitor: &mut V);
}

impl KernelArgs for () {
    #[inline]
    fn visit_args<V: ArgVisitor>(&self, _visitor: &mut V) {}
}

macro_rules! impl_kernel_args {
    ($( $T:ident : $idx:tt ),+) => {
        impl<$($T: KernelArg),+> KernelArgs for ($($T,)+) {
            #[inline]
            fn visit_args<V: ArgVisitor>(&self, visitor: &mut V) {
                $( self.$idx.visit(visitor); )+
            }
        }
    };
}

impl_kernel_args!(A:0);
impl_kernel_args!(A:0, B:1);
impl_kernel_args!(A:0, B:1, C:2);
impl_kernel_args!(A:0, B:1, C:2, D:3);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13, O:14);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13, O:14, P:15);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13, O:14, P:15, Q:16);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13, O:14, P:15, Q:16, R:17);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13, O:14, P:15, Q:16, R:17, S:18);
impl_kernel_args!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11, M:12, N:13, O:14, P:15, Q:16, R:17, S:18, Ty:19);

/// A kernel definition: its source, name, and identity.
pub trait Kernel {
    /// This kernel's launch-argument tuple type.
    type Args<'a>: KernelArgs;

    /// A content hash of this kernel's source, used as a cache key.
    fn id(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.source().as_bytes());
        hasher
            .finalize()
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect()
    }

    /// This kernel's name.
    fn name(&self) -> &str;

    /// This kernel's full source (DSL + kernel body + entry point wrapper).
    fn source(&self) -> &str;

    /// This kernel's body source, without the entry-point wrapper.
    fn kernel_source(&self) -> &str;

    /// Returns the Rust source of the generated C-ABI entry-point wrapper function.
    fn entry_point_source(&self) -> &str;

    /// Returns the PTX symbol name for this kernel: `"{name}_entry_point"`.
    fn entry_point_name(&self) -> String {
        format!("{}_entry_point", self.name())
    }
}

/// A kernel `K` compiled and loaded onto a device, ready to launch.
pub trait Program<'a, K: Kernel>: Sized {
    /// The launch configuration this program is launched with: its device's
    /// [`crate::device::Device::LaunchConfig`].
    type LaunchConfig: crate::device::LaunchConfig;

    /// A launch over `grid` program ids, with whatever else the device needs from the
    /// program's metadata (on CUDA, its threads per block and CTAs per cluster).
    fn launch_config(&self, grid: [u32; 3]) -> Self::LaunchConfig;

    /// A launch that covers `n_elements` elements of a pointwise kernel, one program id per
    /// block of elements, or per element where the block size isn't known. Program ids past
    /// the end are masked out by the kernel.
    fn launch_config_for_elements(&self, n_elements: usize) -> Self::LaunchConfig;

    /// Global scratch, in bytes, that a launch over `cfg` must be given (see
    /// [`crate::device::stream::Stream::launch`]). Zero unless the device's kernels use it.
    fn scratch_bytes(&self, _cfg: &Self::LaunchConfig) -> usize {
        0
    }

    /// The name of the file the program was loaded from, as a placement plan names it, when
    /// the program keeps it. Default: `None` (a CUDA module doesn't).
    fn binary_name(&self) -> Option<String> {
        None
    }
}
