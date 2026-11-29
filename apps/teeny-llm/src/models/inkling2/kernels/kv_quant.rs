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

//! Int8 key and value rows for a long KV cache.
//!
//! A full-attention layer keeps every key of the sequence, 8 KB a token in f32 over
//! Inkling-2-Mini's eight cached executions of those layers' 8 heads of 128. For a
//! context of a million tokens that is 64 GB; at a byte a value and one f32 scale per
//! (token, kv head) row it is 16.5 GB. Each row is quantised symmetrically to
//! `round(x / s)` with `s = max|x| / 127`, laid out as `HD / 4` words of signed
//! bytes, then `s`: `[T, KVH * HD]` becomes `[T, KVH * (HD / 4 + 1)]`.
//! [`super::attention`]'s SYCL kernel reads that layout when the cache is this wide.
//!
//! Intel GPUs only: the op runs teeny-xpu's SYCL kernel `kv_quant`, and has no
//! Triton version.

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;
use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

/// Words a quantised `[KVH * HD]` row takes.
pub fn kv_quant_words(kv_heads: usize, head_dim: usize) -> usize {
    kv_heads * (head_dim / 4 + 1)
}

/// Graph-level int8 packing of key or value rows; see the module docs.
pub struct KvQuantOp<D: FloatBytes + Send + Sync + 'static> {
    kv_heads: usize,
    head_dim: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> KvQuantOp<D> {
    /// Packs rows of `kv_heads` heads of `head_dim` (a multiple of 4, at most 256).
    pub fn new(kv_heads: usize, head_dim: usize) -> Self {
        assert!(
            head_dim.is_multiple_of(4) && head_dim <= 256,
            "kv quant: head_dim {head_dim}"
        );
        Self {
            kv_heads,
            head_dim,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for KvQuantOp<D> {
    fn name(&self) -> &str {
        "llm.kv_quant"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![
            input_shapes[0][0],
            Some(kv_quant_words(self.kv_heads, self.head_dim)),
        ]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        Some((
            "kv_quant".to_string(),
            // SYCL only: the runtime compiles no Triton source when the op names a
            // native kernel, but it must not be empty.
            "// kv_quant: teeny-xpu SYCL kernel only".to_string(),
            "entry_point".to_string(),
            Arc::new(KvQuantRuntimeOp {
                kv_heads: self.kv_heads,
                head_dim: self.head_dim,
            }),
        ))
    }
}

/// Runtime dispatch for [`KvQuantOp`].
pub struct KvQuantRuntimeOp {
    kv_heads: usize,
    head_dim: usize,
}

impl RuntimeOp for KvQuantRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _i: &[&[usize]], _o: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        output: RawPtr,
        _output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.head_dim as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * self.kv_heads) as u32, 1, 1]
    }

    fn compute_concrete_output_shape(&self, input_shapes: &[&[usize]], _resolved: &[usize]) -> Vec<usize> {
        vec![input_shapes[0][0], kv_quant_words(self.kv_heads, self.head_dim)]
    }

    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn writes_whole_output(&self) -> bool {
        true
    }

    fn native_library(&self) -> Option<std::path::PathBuf> {
        #[cfg(all(feature = "xpu", not(feature = "x86")))]
        {
            match teeny_xpu::native::kernel("kv_quant") {
                Ok(dir) => return Some(dir),
                Err(e) => panic!("kv_quant: SYCL kernel unavailable: {e:#}"),
            }
        }
        #[allow(unreachable_code)]
        {
            panic!("kv_quant: the int8 KV cache needs the xpu backend's SYCL kernels")
        }
    }
}
