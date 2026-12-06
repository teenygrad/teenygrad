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

//! Tokenizes a text file with a GGUF's tokenizer (GigaChat4's or Qwen4's) and prints
//! the ids, comma-separated, to compare with llama.cpp's `/tokenize`:
//!
//! `cargo run --release --example gguf_tokenize --features gigachat4 -- <model.gguf> <text-file>`

use std::path::Path;

use teeny_llm::models::gigachat4::{gguf::Gguf, tokenizer};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        args.len() == 3,
        "usage: gguf_tokenize <model.gguf> <text-file>"
    );
    let g = Gguf::open(Path::new(&args[1]))?;
    let tok = tokenizer::load(&g)?;
    let text = std::fs::read_to_string(&args[2])?;
    let ids = tok
        .inner()
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let ids: Vec<String> = ids.get_ids().iter().map(u32::to_string).collect();
    println!("{}", ids.join(","));
    Ok(())
}
