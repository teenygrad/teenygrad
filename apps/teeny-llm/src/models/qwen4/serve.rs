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
    fn feed(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        Engine::feed(self, tokens)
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
    fn draft(&mut self, next: u32, room: usize) -> anyhow::Result<Vec<u32>> {
        let k = drafts().min(room);
        if !self.can_draft() || k == 0 {
            return Ok(Vec::new());
        }
        Engine::draft_picks(self, next, k)
    }
    fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<u32>> {
        Engine::verify_picks(self, tokens)
    }
    fn verify_logits(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        Engine::verify(self, tokens)
    }
    fn can_verify_logits(&self) -> bool {
        true
    }
    fn rollback(&mut self, n: usize) -> anyhow::Result<()> {
        Engine::rollback(self, n)
    }
    fn batch_slots() -> usize {
        slots()
    }
    /// The attention kernels' limit, 256k. Past what fits the GPUs the engine keeps
    /// later KV rows in host memory (see [`Self::start_context`]).
    fn default_context() -> u32 {
        super::gpu::MAX_CONTEXT as u32
    }
    /// 128k, which one slot's caches fit beside the weights on a 16 GB and an 8 GB GPU:
    /// a conversation grows past it into caches partly in host memory, a little slower
    /// (3% decode, 5% prompt reading at 64k), so shorter ones never pay for that.
    fn start_context(context: usize) -> usize {
        context.min(131_072)
    }
    /// Its snapshots hold rows by position, the same for any context.
    fn snapshots_carry_over() -> bool {
        true
    }
    fn load_slots(g: &'static Gguf, ctx: usize, slots: usize) -> anyhow::Result<Self> {
        Engine::load_slots(g, ctx, slots)
    }
    fn select(&mut self, slot: usize) -> anyhow::Result<()> {
        Engine::select(self, slot)
    }
    fn decode_batch(&mut self, rows: &[(usize, u32)]) -> anyhow::Result<Vec<u32>> {
        Engine::decode_batch(self, rows)
    }
    fn batch_drafts(&self) -> bool {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("TEENY_QWEN4_BATCH_DRAFTS").as_deref() != Ok("0")
        });
        self.can_draft() && *ON
    }
    fn draft_batch(&mut self, rows: &[(usize, u32)]) -> anyhow::Result<Vec<u32>> {
        Engine::draft_batch(self, rows)
    }
    fn verify_batch(&mut self, rows: &[(usize, Vec<u32>)]) -> anyhow::Result<Vec<Vec<u32>>> {
        Engine::verify_batch(self, rows)
    }
    fn rollback_slot(&mut self, slot: usize, n: usize) -> anyhow::Result<()> {
        Engine::rollback_slot(self, slot, n)
    }
    fn load_vision(&mut self, dir: &std::path::Path) -> anyhow::Result<bool> {
        if std::env::var("TEENY_QWEN4_VISION").as_deref() == Ok("0") {
            return Ok(false);
        }
        let mut found: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                name.starts_with("mmproj") && name.ends_with(".gguf")
            })
            .collect();
        found.sort();
        let Some(path) = found.first() else {
            return Ok(false);
        };
        eprintln!("loading the vision tower from {}", path.display());
        Engine::load_vision(self, path)?;
        Ok(true)
    }
    fn image_tokens(&self, bytes: &[u8]) -> anyhow::Result<(u32, usize)> {
        Engine::image_tokens(self, bytes)
    }
    fn embed_image(&mut self, id: u32, bytes: &[u8]) -> anyhow::Result<()> {
        Engine::embed_image(self, id, bytes)
    }
    fn is_image(&self, t: u32) -> bool {
        super::gpu::is_image(t)
    }
    fn pipelines(&self) -> bool {
        self.can_pipeline()
    }
    fn group_feed(
        &mut self,
        g: usize,
        rows: &[(usize, Vec<u32>)],
        drafted: bool,
    ) -> anyhow::Result<()> {
        Engine::group_feed(self, g, rows, drafted)
    }
    fn group_collect(&mut self, g: usize) -> anyhow::Result<Vec<Vec<u32>>> {
        Engine::group_collect(self, g)
    }
}

/// Requests the server runs at once, each in a slot with a share of the context:
/// `TEENY_QWEN4_SLOTS`, 1 by default, so one conversation gets the whole context;
/// 4 runs four at once with a quarter each.
fn slots() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("TEENY_QWEN4_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
            .clamp(1, super::gpu::MAX_SLOTS)
    });
    *N
}

/// Tokens a speculative step drafts: `TEENY_QWEN4_DRAFTS`, 1 by default.
fn drafts() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("TEENY_QWEN4_DRAFTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
            .clamp(1, super::gpu::MAX_DRAFTS)
    });
    *N
}

impl Snap for Snapshot {
    fn rows(&self) -> usize {
        Snapshot::rows(self)
    }
}
