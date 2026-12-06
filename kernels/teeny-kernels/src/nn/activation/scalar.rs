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

//! Runtime dispatch for the elementwise activations that take scalar arguments:
//! LeakyReLU, ELU, CELU, Hardtanh, Hardshrink, Threshold, Softshrink and Softplus.
//!
//! Their kernels are `(x, y, n_elements, scalars...)` forward and
//! `(dy, x, dx, n_elements, scalars...)` backward. The generated kernel structs carry
//! the block size but not the scalars, which come from the op (`Op::Elu { alpha }`, say),
//! so the lowering wraps each kernel in a [`ScalarActivationOp`] holding them.

use teeny_core::device::program::ArgVisitor;
use teeny_core::model::{RawPtr, RuntimeOp};

/// The most scalars any of these kernels takes (Hardtanh's bounds, Threshold's
/// threshold and value, Softplus's beta and threshold).
const MAX_SCALARS: usize = 2;

/// A kernel's trailing `f32` arguments, kept inline: they are packed on every launch.
#[derive(Clone, Copy, Debug)]
struct Scalars {
    values: [f32; MAX_SCALARS],
    len: usize,
}

impl Scalars {
    fn new(values: &[f32]) -> Self {
        assert!(
            values.len() <= MAX_SCALARS,
            "an activation kernel takes at most {MAX_SCALARS} scalars, not {}",
            values.len()
        );
        let mut inline = [0.0; MAX_SCALARS];
        inline[..values.len()].copy_from_slice(values);
        Self {
            values: inline,
            len: values.len(),
        }
    }

    fn visit(&self, visitor: &mut dyn ArgVisitor) {
        for &v in &self.values[..self.len] {
            visitor.visit_f32(v);
        }
    }
}

/// Runtime dispatch for an elementwise activation kernel with scalar arguments: one
/// activation input, no parameters, a 1-D grid of `block_size` lanes.
#[derive(Clone, Debug)]
pub struct ScalarActivationOp {
    block_size: i32,
    forward: Scalars,
    #[cfg_attr(not(feature = "training"), allow(dead_code))]
    backward: Option<Scalars>,
}

impl ScalarActivationOp {
    /// `forward` are the forward kernel's trailing scalars, in its argument order.
    /// `backward` are the backward kernel's, or `None` when the op is lowered without one.
    ///
    /// # Panics
    ///
    /// If either list has more than two scalars, which no such kernel takes.
    pub fn new(block_size: i32, forward: &[f32], backward: Option<&[f32]>) -> Self {
        Self {
            block_size,
            forward: Scalars::new(forward),
            backward: backward.map(Scalars::new),
        }
    }

    fn grid_for(&self, output_shape: &[usize]) -> [u32; 3] {
        let n: usize = output_shape.iter().product();
        [n.div_ceil(self.block_size as usize) as u32, 1, 1]
    }
}

impl RuntimeOp for ScalarActivationOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        output: RawPtr,
        output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        let n: usize = output_shape.iter().product();
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(n as i32);
        self.forward.visit(visitor);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        self.grid_for(output_shape)
    }

    #[cfg(feature = "training")]
    fn has_backward(&self) -> bool {
        self.backward.is_some()
    }

    #[cfg(feature = "training")]
    fn pack_backward_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        _output: RawPtr,
        output_shape: &[usize],
        grad_output: RawPtr,
        _grad_output_row_stride: i32,
        grad_inputs: &[RawPtr],
        _grad_params: &[RawPtr],
        visitor: &mut dyn ArgVisitor,
    ) {
        let n: usize = output_shape.iter().product();
        visitor.visit_ptr(grad_output); // dy
        visitor.visit_ptr(inputs[0].0); // x, the saved input
        visitor.visit_ptr(grad_inputs[0]); // dx
        visitor.visit_i32(n as i32);
        if let Some(scalars) = &self.backward {
            scalars.visit(visitor);
        }
    }

    #[cfg(feature = "training")]
    fn backward_grid(&self, _: &[&[usize]], output_shape: &[usize]) -> [u32; 3] {
        self.grid_for(output_shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records what a pack visits, in order.
    #[derive(Default)]
    struct Record(Vec<String>);

    impl ArgVisitor for Record {
        fn visit_ptr(&mut self, ptr: *mut core::ffi::c_void) {
            self.0.push(format!("ptr {}", ptr as usize));
        }
        fn visit_bool(&mut self, val: bool) {
            self.0.push(format!("bool {val}"));
        }
        fn visit_i8(&mut self, val: i8) {
            self.0.push(format!("i8 {val}"));
        }
        fn visit_i16(&mut self, val: i16) {
            self.0.push(format!("i16 {val}"));
        }
        fn visit_i32(&mut self, val: i32) {
            self.0.push(format!("i32 {val}"));
        }
        fn visit_i64(&mut self, val: i64) {
            self.0.push(format!("i64 {val}"));
        }
        fn visit_u8(&mut self, val: u8) {
            self.0.push(format!("u8 {val}"));
        }
        fn visit_u16(&mut self, val: u16) {
            self.0.push(format!("u16 {val}"));
        }
        fn visit_u32(&mut self, val: u32) {
            self.0.push(format!("u32 {val}"));
        }
        fn visit_u64(&mut self, val: u64) {
            self.0.push(format!("u64 {val}"));
        }
        fn visit_f32(&mut self, val: f32) {
            self.0.push(format!("f32 {val}"));
        }
        fn visit_f64(&mut self, val: f64) {
            self.0.push(format!("f64 {val}"));
        }
    }

    fn ptr(n: usize) -> RawPtr {
        n as RawPtr
    }

    #[test]
    fn test_forward_args_end_with_the_scalars_in_order() {
        let op = ScalarActivationOp::new(1024, &[-1.95, 2.9], None);
        let mut rec = Record::default();
        op.pack_args(&[(ptr(16), &[2, 3])], &[], ptr(32), &[2, 3], 3, &mut rec);
        assert_eq!(rec.0, ["ptr 16", "ptr 32", "i32 6", "f32 -1.95", "f32 2.9"]);
        assert_eq!(op.grid(&[3000]), [3, 1, 1]);
    }

    #[cfg(feature = "training")]
    #[test]
    fn test_backward_args_are_dy_x_dx_then_the_backward_scalars() {
        // Threshold: two scalars forward, only the threshold backward.
        let op = ScalarActivationOp::new(1024, &[0.3, -1.5], Some(&[0.3]));
        assert!(op.has_backward());
        let mut rec = Record::default();
        op.pack_backward_args(
            &[(ptr(16), &[4])],
            &[],
            ptr(32),
            &[4],
            ptr(48),
            4,
            &[ptr(64)],
            &[],
            &mut rec,
        );
        assert_eq!(rec.0, ["ptr 48", "ptr 16", "ptr 64", "i32 4", "f32 0.3"]);
    }

    #[cfg(feature = "training")]
    #[test]
    fn test_an_op_lowered_without_a_backward_says_so() {
        assert!(!ScalarActivationOp::new(1024, &[0.2], None).has_backward());
    }

    #[test]
    #[should_panic(expected = "at most 2 scalars")]
    fn test_three_scalars_are_refused() {
        let _ = ScalarActivationOp::new(1024, &[1.0, 2.0, 3.0], None);
    }
}
