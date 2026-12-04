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

//! Greedy decoding with GigaChat4 on the CUDA GPUs, optionally checked against the
//! CPU reference.
//!
//! ```text
//! cargo run --release -p teeny-llm --no-default-features --features gigachat4-cuda \
//!     --example gigachat4_gpu -- --gguf ~/models-gigachat4 --check
//! ```

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use teeny_llm::models::gigachat4::{gguf::Gguf, gpu::Engine, reference::Reference, tokenizer};
use teeny_llm::tokenizer::{AddSpecial, SpecialTokens, Tokenizer};

#[derive(Parser)]
struct Args {
    /// The GGUF, or a folder holding it.
    #[arg(long)]
    gguf: PathBuf,
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// New tokens to generate.
    #[arg(long, default_value_t = 32)]
    tokens: usize,
    /// Compares the prompt's logits with the CPU reference's.
    #[arg(long)]
    check: bool,
    /// Context length the caches hold.
    #[arg(long, default_value_t = 32768)]
    ctx: usize,
    /// Reads the prompt from this file instead.
    #[arg(long)]
    prompt_file: Option<PathBuf>,
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn main() -> anyhow::Result<()> {
    let mut args = Args::parse();
    if let Some(f) = &args.prompt_file {
        args.prompt = std::fs::read_to_string(f)?;
    }
    let g = Gguf::open(&Gguf::find(&args.gguf)?)?;
    let tok = tokenizer::load(&g)?;
    let bos = g.usize("tokenizer.ggml.bos_token_id")? as u32;
    let eos = g.usize("tokenizer.ggml.eos_token_id")? as u32;
    let mut ids = vec![bos];
    ids.extend(
        tok.encode(&args.prompt, AddSpecial::Omit)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
    );
    eprintln!("prompt tokens: {ids:?}");

    let start = Instant::now();
    let mut model = Engine::load(&g, args.ctx)?;
    eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());
    let start = Instant::now();
    let mut logits = model.forward(&ids)?;
    eprintln!(
        "prefill of {} tokens: {:.2} s",
        ids.len(),
        start.elapsed().as_secs_f32()
    );
    if args.check {
        let want = Reference::new(&g)?.forward(&ids)?;
        let (mut worst, mut top) = (0f32, 0f32);
        for (a, b) in logits.iter().zip(&want) {
            worst = worst.max((a - b).abs());
            top = top.max(b.abs());
        }
        eprintln!(
            "vs CPU reference: max |logit diff| {worst:.4} of max {top:.2}; argmax {} vs {}",
            argmax(&logits),
            argmax(&want)
        );
    }
    let mut out = Vec::new();
    let start = Instant::now();
    for _ in 0..args.tokens {
        let next = argmax(&logits);
        if next == eos {
            break;
        }
        out.push(next);
        print!(
            "{}",
            tok.decode(&[next], SpecialTokens::Keep).unwrap_or_default()
        );
        std::io::stdout().flush()?;
        logits = model.forward(&[next])?;
    }
    println!();
    let secs = start.elapsed().as_secs_f32();
    eprintln!(
        "{} tokens in {secs:.2} s: {:.1} tokens/s",
        out.len(),
        out.len() as f32 / secs
    );
    Ok(())
}
