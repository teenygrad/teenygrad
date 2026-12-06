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

//! Qwen4 as a [`ChatModel`](crate::chat::ChatModel), through GigaChat4's GGUF chat
//! worker: its engine, and replies in Qwen's ChatML with `<tool_call>` elements.

use super::gpu::{Engine, Snapshot};
use crate::models::gigachat4::gguf::Gguf;
use crate::models::gigachat4::serve::{QWEN4, ServeEngine, Snap, load_gguf};
use crate::models::{LoadOptions, LoadedModel, Model};

pub(crate) fn load(model: Model, options: &LoadOptions) -> crate::Result<LoadedModel> {
    load_gguf::<Engine<'static>>(model, options, &QWEN4)
}

impl ServeEngine for Engine<'static> {
    type Snapshot = Snapshot;
    fn load(g: &'static Gguf, ctx: usize) -> anyhow::Result<Self> {
        Engine::load(g, ctx)
    }
    fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        Engine::forward(self, tokens)
    }
    fn reset(&mut self) -> anyhow::Result<()> {
        Engine::reset(self)
    }
    fn context(&self) -> usize {
        Engine::context(self)
    }
    fn piece(&self) -> usize {
        Engine::piece(self)
    }
    fn save(&self, n: usize) -> anyhow::Result<Snapshot> {
        Engine::save(self, n)
    }
    fn restore(&mut self, snap: &Snapshot) -> anyhow::Result<()> {
        Engine::restore(self, snap)
    }
    fn draft(&mut self, next: u32) -> anyhow::Result<Option<u32>> {
        if !self.can_draft() {
            return Ok(None);
        }
        let logits = Engine::draft(self, next)?;
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32);
        Ok(Some(best))
    }
    fn verify(&mut self, tokens: [u32; 2]) -> anyhow::Result<[Vec<f32>; 2]> {
        Engine::verify(self, tokens)
    }
    fn rollback(&mut self) -> anyhow::Result<()> {
        Engine::rollback(self)
    }
}

impl Snap for Snapshot {
    fn rows(&self) -> usize {
        Snapshot::rows(self)
    }
}
