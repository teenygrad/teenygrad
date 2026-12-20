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

//! Kernels shared between models, as graph-level custom ops that run on every teeny
//! backend.
//!
//! One kernel per operation, with each model's variant an option, fixed when the kernel
//! compiles where a branch would cost speed: [`norm`] (RMSNorm scaled by `w`, `1 + w`, or
//! not at all), [`embed`] (scaled or not, f32 or bf16 tables), [`gated`] (GeGLU, SwiGLU,
//! softcapped SwiGLU) and [`attention`] (grouped-query, with an optional window, bias and
//! sink). A new model picks options here rather than copying a kernel.
//!
//! Kernels genuinely specific to one architecture stay in its module (for example
//! Inkling-2's controllers, convolutions and experts, in
//! `models::inkling2::kernels`).

pub mod attention;
pub mod embed;
pub mod expert_combine;
pub mod gated;
#[cfg(feature = "qwen4")]
pub mod gated_delta;
#[cfg(feature = "gguf")]
pub mod ggml;
#[cfg(feature = "qwen4")]
pub mod hyper;
pub mod last_row;
pub mod linear;
pub mod moe;
pub mod norm;
pub mod rope;
#[cfg(feature = "qwen4")]
pub mod sparse_attention;

/// Checks an op's [`teeny_core::model::RuntimeOp::per_step_slots`]: packs its arguments at
/// two past lengths, and returns the positions whose values differ.
#[cfg(test)]
pub(crate) mod per_step {
    use teeny_core::device::program::ArgVisitor;
    use teeny_core::model::{RawPtr, RuntimeOp};
    use teeny_kvcache::PastLen;

    /// Every argument, as text, in packing order.
    #[derive(Default)]
    struct Record(Vec<String>);

    impl ArgVisitor for Record {
        fn visit_ptr(&mut self, ptr: *mut core::ffi::c_void) {
            self.0.push(format!("{ptr:p}"));
        }
        fn visit_bool(&mut self, val: bool) {
            self.0.push(val.to_string());
        }
        fn visit_i8(&mut self, val: i8) {
            self.0.push(val.to_string());
        }
        fn visit_i16(&mut self, val: i16) {
            self.0.push(val.to_string());
        }
        fn visit_i32(&mut self, val: i32) {
            self.0.push(val.to_string());
        }
        fn visit_i64(&mut self, val: i64) {
            self.0.push(val.to_string());
        }
        fn visit_u8(&mut self, val: u8) {
            self.0.push(val.to_string());
        }
        fn visit_u16(&mut self, val: u16) {
            self.0.push(val.to_string());
        }
        fn visit_u32(&mut self, val: u32) {
            self.0.push(val.to_string());
        }
        fn visit_u64(&mut self, val: u64) {
            self.0.push(val.to_string());
        }
        fn visit_f32(&mut self, val: f32) {
            self.0.push(val.to_string());
        }
        fn visit_f64(&mut self, val: f64) {
            self.0.push(val.to_string());
        }
    }

    /// Packs `op`'s arguments with `past` at `a` and at `b`, with inputs shaped `inputs` and
    /// `params` parameter pointers, and asserts every position that differs is one `op`
    /// declares, and that some position does.
    pub(crate) fn check(
        op: &dyn RuntimeOp,
        past: &PastLen,
        inputs: &[&[usize]],
        params: usize,
        output_shape: &[usize],
        (a, b): (usize, usize),
    ) {
        let pack = |n| {
            past.set(n);
            let inputs: Vec<(RawPtr, &[usize])> = inputs
                .iter()
                .enumerate()
                .map(|(i, shape)| ((0x1000 * (i + 1)) as RawPtr, *shape))
                .collect();
            let params: Vec<RawPtr> = (0..params).map(|i| (0x100 * (i + 1)) as RawPtr).collect();
            let mut record = Record::default();
            op.pack_args(
                &inputs,
                &params,
                0x9000 as RawPtr,
                output_shape,
                0,
                &mut record,
            );
            record.0
        };
        let (at_a, at_b) = (pack(a), pack(b));
        let differ: Vec<usize> = (0..at_a.len()).filter(|&i| at_a[i] != at_b[i]).collect();
        assert!(
            !differ.is_empty(),
            "no argument changed between past {a} and {b}"
        );
        let declared = op.per_step_slots();
        for slot in &differ {
            assert!(
                declared.contains(slot),
                "argument {slot} changes with the past length ({} -> {}), but per_step_slots \
                 is {declared:?}",
                at_a[*slot],
                at_b[*slot]
            );
        }
    }
}
