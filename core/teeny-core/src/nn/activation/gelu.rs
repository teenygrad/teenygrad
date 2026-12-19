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

use core::marker::PhantomData;

use crate::{
    dtype::{EagerTensor, Float, Tensor},
    nn::Layer,
};

/// Which form of GELU to compute: PyTorch's `approximate` argument, and the ONNX `Gelu`
/// attribute of the same name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GeluApproximate {
    /// Exact GELU, `x * 0.5 * (1 + erf(x / sqrt(2)))`: the default in PyTorch and ONNX.
    #[default]
    None,
    /// The tanh approximation,
    /// `x * 0.5 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
    Tanh,
}

/// GELU (Gaussian Error Linear Unit) activation layer. Exact unless built with
/// [`GeluApproximate::Tanh`], as `torch.nn.GELU` is.
pub struct Gelu<D: Float, T, const RANK: usize> {
    /// Exact or the tanh approximation.
    pub approximate: GeluApproximate,
    _pd: PhantomData<(D, T)>,
}

impl<D: Float, T, const RANK: usize> Gelu<D, T, RANK> {
    /// Creates an exact `Gelu` layer, PyTorch's `nn.GELU()`.
    pub fn new() -> Self {
        Self::with_approximate(GeluApproximate::None)
    }

    /// Creates a `Gelu` layer of the given form: `GeluApproximate::Tanh` is PyTorch's
    /// `nn.GELU(approximate='tanh')`.
    pub fn with_approximate(approximate: GeluApproximate) -> Self {
        Self {
            approximate,
            _pd: PhantomData,
        }
    }
}

impl<D: Float, T, const RANK: usize> Default for Gelu<D, T, RANK> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Float, T: Tensor<D, RANK> + EagerTensor, const RANK: usize> Layer<T> for Gelu<D, T, RANK> {
    type Output = T;
    fn call(&self, _input: T) -> Self::Output {
        todo!()
    }
}

/// Mish activation layer (`x * tanh(softplus(x))`).
pub struct Mish<D: Float, T, const RANK: usize> {
    _pd: PhantomData<(D, T)>,
}

impl<D: Float, T, const RANK: usize> Mish<D, T, RANK> {
    /// Creates a new `Mish` layer.
    pub fn new() -> Self {
        Self { _pd: PhantomData }
    }
}

impl<D: Float, T, const RANK: usize> Default for Mish<D, T, RANK> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Float, T: Tensor<D, RANK> + EagerTensor, const RANK: usize> Layer<T> for Mish<D, T, RANK> {
    type Output = T;
    fn call(&self, _input: T) -> Self::Output {
        todo!()
    }
}
