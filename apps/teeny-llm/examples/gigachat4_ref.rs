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

//! Greedy decoding with GigaChat4's CPU reference forward pass.
//!
//! ```text
//! cargo run --release -p teeny-llm --features gigachat4 --example gigachat4_ref -- \
//!     --gguf ~/models-gigachat4 --prompt "The capital of France is" --tokens 16
//! ```

use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use teeny_llm::models::gigachat4::{gguf::Gguf, reference::Reference, tokenizer};
use teeny_llm::tokenizer::{AddSpecial, SpecialTokens, Tokenizer};

#[derive(Parser)]
struct Args {
    /// The GGUF, or a folder holding it.
    #[arg(long)]
    gguf: PathBuf,
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// New tokens to generate.
    #[arg(long, default_value_t = 16)]
    tokens: usize,
    /// Prints the top candidates of the first step.
    #[arg(long)]
    top: Option<usize>,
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
    let args = Args::parse();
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

    let mut model = Reference::new(&g)?;
    let start = Instant::now();
    let mut logits = model.forward(&ids)?;
    eprintln!(
        "prefill of {} tokens: {:.1} s",
        ids.len(),
        start.elapsed().as_secs_f32()
    );
    if let Some(n) = args.top {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        for &i in &order[..n] {
            let text = tok
                .decode(&[i as u32], SpecialTokens::Keep)
                .unwrap_or_default();
            eprintln!("  {i:>6} {:>8.3} {text:?}", logits[i]);
        }
    }
    let mut out = Vec::new();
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
        use std::io::Write;
        std::io::stdout().flush()?;
        let step = Instant::now();
        logits = model.forward(&[next])?;
        eprint!(" [{:.1}s]", step.elapsed().as_secs_f32());
    }
    println!();
    eprintln!("generated {out:?}");
    Ok(())
}
