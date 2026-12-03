//! Kernels that read packed weights as bytes run out of `i32` offsets four times sooner
//! than the element count says.
#![cfg(feature = "inkling2")]

use std::sync::Arc;

use teeny_core::graph::CustomOp;
use teeny_core::model::RuntimeOp;
use teeny_llm::kernels::linear::LinearLanesI8Op;
use teeny_llm::models::inkling2::kernels::expert_gemv_mxfp8::ExpertGemvMxfp8Op;
use teeny_llm::models::inkling2::kernels::expert_gemv_nvfp4::ExpertGemvNvfp4Op;

fn lowered(op: &dyn CustomOp) -> Arc<dyn RuntimeOp> {
    op.lower().expect("lowers").3
}

fn accepted(op: &dyn RuntimeOp, inputs: &[&[usize]], output: &[usize]) -> bool {
    let params = op.param_shapes(inputs, output);
    op.check_shapes(inputs, &params, output).is_ok()
}

/// 2^30 weight bytes fit; 2^31 do not, though they are only 2^29 elements.
#[test]
fn test_mxfp8_weights_are_limited_by_bytes() {
    let check = |experts: usize| {
        let op = ExpertGemvMxfp8Op::<f32>::new(experts, 1024, 1024, 2);
        accepted(&*lowered(&op), &[&[1, 1024], &[1, 4]], &[2, 1024])
    };
    assert!(check(1 << 10));
    assert!(!check(1 << 11));
}

/// Two weights to a byte, so the limit is at 2^32 weights.
#[test]
fn test_nvfp4_weights_are_limited_by_bytes() {
    let check = |experts: usize| {
        let op = ExpertGemvNvfp4Op::<f32>::new(experts, 1024, 1024, 2);
        accepted(&*lowered(&op), &[&[1, 1088], &[1, 4]], &[2, 1024])
    };
    assert!(check(1 << 11));
    assert!(!check(1 << 12));
}

#[test]
fn test_int8_weights_are_limited_by_bytes() {
    let check = |k: usize| {
        let op = LinearLanesI8Op::<f32>::new(k, 1 << 15);
        accepted(&*lowered(&op), &[&[1, k]], &[1, 1 << 15])
    };
    assert!(check((1 << 16) - 4));
    assert!(!check(1 << 16));
}
