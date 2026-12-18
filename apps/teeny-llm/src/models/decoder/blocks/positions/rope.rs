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

use teeny_core::graph::{CustomData, SymTensor};

use super::Positions;
use crate::kernels::rope::{RopeOp, rope_tables};
use crate::models::naming::RecordNamed as _;

/// Rotary position embeddings (rotate-half, as Hugging Face's models apply them), with one
/// base per kind of layer.
pub struct Rope {
    /// Lanes per head.
    pub head_dim: usize,
    /// Per base, a name for its inputs (`cos_{name}`, `sin_{name}`) and the base
    /// (`rope_theta`).
    pub bases: Vec<(String, f64)>,
    /// Per layer, the index of its base in [`Self::bases`].
    pub layer_base: Vec<usize>,
}

impl Rope {
    /// One base for every layer of `layers`.
    pub fn single(head_dim: usize, theta: f64, layers: usize) -> Self {
        Self {
            head_dim,
            bases: vec![("rope".to_string(), theta)],
            layer_base: vec![0; layers],
        }
    }
}

impl Positions for Rope {
    fn inputs(&self) -> Vec<(String, usize)> {
        self.bases
            .iter()
            .flat_map(|(name, _)| {
                [
                    (format!("cos_{name}"), self.head_dim),
                    (format!("sin_{name}"), self.head_dim),
                ]
            })
            .collect()
    }

    fn values(&self, positions: &[usize]) -> Vec<Vec<f32>> {
        self.bases
            .iter()
            .flat_map(|&(_, theta)| {
                let (cos, sin) = rope_tables(theta, self.head_dim, positions);
                [cos, sin]
            })
            .collect()
    }

    fn apply(&self, x: &SymTensor, heads: usize, layer: usize, inputs: &[SymTensor]) -> SymTensor {
        let base = self.layer_base[layer];
        x.record_named(
            CustomData::new(RopeOp::<f32>::new(heads, self.head_dim)),
            &[&inputs[2 * base], &inputs[2 * base + 1]],
            None,
        )
    }
}
