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

//! Runs Qwen4's CPU reference over token ids and prints the top predictions after each.
//!
//! `cargo run --release --example qwen4_ref --features qwen4 -- <model.gguf> <id,id,...>`

use std::path::Path;
use std::time::Instant;

use teeny_llm::models::gigachat4::gguf::Gguf;
use teeny_llm::models::qwen4::reference::Reference;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: qwen4_ref <model.gguf> <id,id,...>");
    let g = Gguf::open(Path::new(&args[1]))?;
    let tokens: Vec<u32> = args[2]
        .split(',')
        .map(|t| t.trim().parse())
        .collect::<Result<_, _>>()?;
    let mut model = Reference::new(&g)?;
    for (i, &t) in tokens.iter().enumerate() {
        let start = Instant::now();
        let logits = model.step(t)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total: f32 = logits.iter().map(|v| (v - max).exp()).sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        let top: Vec<String> = order[..5]
            .iter()
            .map(|&k| format!("{k}:{:.4}", (logits[k] - max).exp() / total))
            .collect();
        println!(
            "pos {i} token {t}: {} ({:.2} s)",
            top.join(" "),
            start.elapsed().as_secs_f32()
        );
    }
    Ok(())
}
