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

//! Serving a [`DecoderSpec`]: its [`Engine`], a session over its compiled steps, and the
//! worker that loads it and serves a model's [`ChatFormat`] with it.
//!
//! The KV cache is kept between requests: a conversation re-sent with one more turn only
//! processes the new turn.

use std::path::Path;
use std::sync::Arc;

use teeny_runtime as runtime;

use super::DecoderSpec;
use super::runner::{CompiledStep, Session, Weights, argmax};
use crate::models::LoadOptions;
use crate::models::serving::{ChatFormat, Engine, Serve};
use crate::{Error, Result};

/// Tokens per prompt-processing step: prompts run through a step compiled for this many
/// tokens while a whole chunk remains, then a token at a time. Public so an ahead-of-time
/// build compiles the steps loading will use.
pub const CHUNK: usize = 16;

/// The worker for a standard decoder: loads `dir`'s `model.safetensors`, opens the
/// device, compiles the chunked and one-token steps of `spec` with a `context`-token KV
/// cache, then serves requests.
pub(crate) fn run<F: ChatFormat>(
    serve: Serve<F>,
    dir: &Path,
    spec: DecoderSpec,
    context: usize,
    options: &LoadOptions,
) {
    options.report("loading weights");
    let weights = match Weights::load(&dir.join("model.safetensors")) {
        Ok(w) => w,
        Err(e) => {
            return serve.fail(Error::Weights(format!("reading model.safetensors: {e:#}")));
        }
    };
    options.report(&format!("opening the {} device", runtime::BACKEND_NAME));
    let device = match runtime::open() {
        Ok(d) => d,
        Err(e) => {
            return serve.fail(Error::Inference(format!(
                "opening the {} device: {e:#}",
                runtime::BACKEND_NAME
            )));
        }
    };
    let spec = Arc::new(spec);
    let mut session = Session::new(spec.clone(), context);
    let (chunk, one) = match compile(&device, &spec, &weights, &mut session, options) {
        Ok(steps) => steps,
        Err(e) => return serve.fail(e),
    };
    // The compiled steps hold their own copies.
    drop(weights);
    serve.run(
        &mut DecoderEngine {
            device: &device,
            session,
            chunk,
            one,
        },
        // No drafters yet: speculative decoding comes with #226.
        None,
    );
}

/// Compiles the chunked and one-token step graphs, loads the weights into them, and
/// allocates the KV cache.
fn compile<'d>(
    device: &runtime::Device<'d>,
    spec: &DecoderSpec,
    weights: &Weights,
    session: &mut Session<'d>,
    options: &LoadOptions,
) -> Result<(CompiledStep<'d>, CompiledStep<'d>)> {
    let capacity = session.cache.capacity();
    let compile = |tokens: usize| {
        options.report(&format!("compiling the {tokens}-token step"));
        CompiledStep::new(device, spec, weights, tokens, capacity, &session.past())
            .map_err(|e| Error::Inference(format!("compiling the {tokens}-token step: {e:#}")))
    };
    let chunk = compile(CHUNK)?;
    let one = compile(1)?;
    session
        .allocate(device, &one)
        .map_err(|e| Error::Inference(format!("allocating the KV cache: {e:#}")))?;
    Ok((chunk, one))
}

/// A decoder on its device: the session and its two compiled steps.
struct DecoderEngine<'r, 'd: 'r> {
    device: &'r runtime::Device<'d>,
    session: Session<'d>,
    /// The step for [`CHUNK`] tokens, which runs prompts.
    chunk: CompiledStep<'d>,
    /// The one-token step.
    one: CompiledStep<'d>,
}

impl Engine for DecoderEngine<'_, '_> {
    fn capacity(&self) -> usize {
        self.session.cache.capacity()
    }

    fn len(&self) -> usize {
        self.session.cache.len()
    }

    fn prefill(&mut self, prompt: &[u32]) -> anyhow::Result<(Vec<f32>, usize)> {
        // What `feed` keeps: the shared prefix, less the token it must run.
        let cached = self
            .session
            .cache
            .shared(prompt)
            .min(prompt.len().saturating_sub(1));
        let logits = self
            .session
            .feed(self.device, &mut self.chunk, &mut self.one, prompt)?;
        Ok((logits, cached))
    }

    fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        self.session.step(self.device, &mut self.one, &[token])
    }

    fn pick(&self, logits: &[f32]) -> u32 {
        argmax(logits)
    }
}
