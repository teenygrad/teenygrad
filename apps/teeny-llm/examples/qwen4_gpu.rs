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

//! Runs Qwen4 on the GPUs: checks a prompt token by token, and as one chunk, against
//! the CPU reference's top tokens, then times decoding.
//!
//! `cargo run --release --example qwen4_gpu --features qwen4-cuda -- <model.gguf> <id,id,...|@ids-file> [--ctx N] [--decode N] [--prompt N] [--no-ref]`

use std::path::Path;
use std::time::Instant;

use teeny_llm::models::gigachat4::gguf::Gguf;
use teeny_llm::models::qwen4::gpu::Engine;
use teeny_llm::models::qwen4::reference::Reference;

fn top(logits: &[f32], n: usize) -> Vec<(usize, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    order[..n]
        .iter()
        .map(|&k| (k, (logits[k] - max).exp() / total))
        .collect()
}

fn show(t: &[(usize, f32)]) -> String {
    t.iter()
        .map(|(k, p)| format!("{k}:{p:.4}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        args.len() >= 3,
        "usage: qwen4_gpu <model.gguf> <id,id,...|@ids-file> [options]"
    );
    let opt = |name: &str, default: usize| -> anyhow::Result<usize> {
        match args.iter().position(|a| a == name) {
            Some(i) => Ok(args[i + 1].parse()?),
            None => Ok(default),
        }
    };
    let g = Gguf::open(Path::new(&args[1]))?;
    // `@file` reads the ids from a file (a long prompt outgrows one argument).
    let ids = match args[2].strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path)?,
        None => args[2].clone(),
    };
    let tokens: Vec<u32> = ids
        .split(',')
        .map(|t| t.trim().parse())
        .collect::<Result<_, _>>()?;
    let ctx = opt("--ctx", 8192)?;
    let decode = opt("--decode", 64)?;
    let prompt = opt("--prompt", 0)?;
    let start = Instant::now();
    let mut gpu = Engine::load(&g, ctx)?;
    eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());

    if !args.iter().any(|a| a == "--no-ref") {
        let mut cpu = Reference::new(&g)?;
        let mut worst = 0f32;
        for (i, &t) in tokens.iter().enumerate() {
            let a = gpu.forward(&[t])?;
            let b = cpu.step(t)?;
            let diff = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            worst = worst.max(diff);
            println!("pos {i}: gpu {}", show(&top(&a, 5)));
            println!(
                "       cpu {}  max |logit diff| {diff:.3}",
                show(&top(&b, 5))
            );
        }
        gpu.reset()?;
        let a = gpu.forward(&tokens)?;
        println!("as one chunk: {}", show(&top(&a, 5)));
        println!("worst token-by-token logit diff {worst:.3}");
    }

    if prompt > 0 {
        gpu.reset()?;
        let long: Vec<u32> = (0..prompt).map(|i| tokens[i % tokens.len()]).collect();
        let start = Instant::now();
        gpu.forward(&long)?;
        let s = start.elapsed().as_secs_f32();
        println!(
            "read {prompt} tokens in {s:.2} s: {:.0} tokens/s",
            prompt as f32 / s
        );
    }
    let mut next = if prompt > 0 {
        argmax(&gpu.forward(&[tokens[tokens.len() - 1]])?)
    } else {
        // The given tokens as the prompt: the next token's top 5, then greedy from there.
        gpu.reset()?;
        let start = Instant::now();
        let logits = gpu.forward(&tokens)?;
        let s = start.elapsed().as_secs_f32();
        println!(
            "read {} tokens in {s:.2} s: {:.0} tokens/s",
            tokens.len(),
            tokens.len() as f32 / s
        );
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = logits.iter().map(|&l| (l - mx).exp()).sum();
        let mut top: Vec<usize> = (0..logits.len()).collect();
        top.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let shown: Vec<String> = top[..5]
            .iter()
            .map(|&i| format!("{i}:{:.4}", (logits[i] - mx).exp() / z))
            .collect();
        println!("next {}", shown.join(" "));
        argmax(&logits)
    };
    if prompt == 0 {
        print!("first {next} ");
    }
    let start = Instant::now();
    let mut out = Vec::new();
    for _ in 0..decode {
        let logits = gpu.forward(&[next])?;
        next = argmax(&logits);
        out.push(next);
    }
    let s = start.elapsed().as_secs_f32();
    println!(
        "decoded {decode} tokens in {s:.2} s: {:.1} tokens/s",
        decode as f32 / s
    );
    println!("ids {:?}", &out[..out.len().min(24)]);
    Ok(())
}
