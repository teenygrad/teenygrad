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

//! Compares every tensor a GGUF checkpoint serves with the original safetensors it
//! was made from: which names are missing on either side, which shapes differ, how
//! many quantised bytes match, and the largest error of the float tensors.
//!
//! Usage: `inkling2_gguf_check --gguf <dir with the .gguf> --original <dir>`

use std::path::PathBuf;

use clap::Parser;
use teeny_llm::models::inkling2::weights::{Checkpoint, Encoding};

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    gguf: PathBuf,
    #[arg(long)]
    original: PathBuf,
    /// Only names containing this.
    #[arg(long, default_value = "")]
    only: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let mut g = Checkpoint::open(&args.gguf)?;
    let mut o = Checkpoint::open(&args.original)?;
    let text = |n: &&str| n.starts_with("model.llm.") && n.contains(args.only.as_str());
    let mut ours: Vec<String> = g.names().filter(text).map(str::to_string).collect();
    let mut theirs: Vec<String> = o.names().filter(text).map(str::to_string).collect();
    ours.sort();
    theirs.sort();
    for n in theirs.iter().filter(|n| ours.binary_search(n).is_err()) {
        println!("MISSING from the GGUF: {n}");
    }
    for n in ours.iter().filter(|n| theirs.binary_search(n).is_err()) {
        println!("EXTRA in the GGUF: {n}");
    }
    let mut bad = 0usize;
    for n in ours.iter().filter(|n| theirs.binary_search(n).is_ok()) {
        let (a, sa, ea) = g.tensor(n)?;
        let (b, sb, eb) = o.tensor(n)?;
        if sa != sb || a.len() != b.len() {
            println!("SHAPE {n}: gguf {sa:?} original {sb:?}");
            bad += 1;
            continue;
        }
        match (ea, eb) {
            (Encoding::Bytes, Encoding::Bytes) => {
                let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
                let share = same as f64 / a.len() as f64;
                let flag = if share < 0.999_999 { "  <--" } else { "" };
                println!("bytes {n}: {:.6} identical{flag}", share);
                bad += usize::from(share < 0.99);
            }
            _ => {
                let scale = b
                    .iter()
                    .fold(0f32, |m, v| m.max(v.abs()))
                    .max(f32::MIN_POSITIVE);
                let max = a
                    .iter()
                    .zip(&b)
                    .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                let rel = max / scale;
                let flag = if rel > 0.02 { "  <--" } else { "" };
                println!("float {n}: max error {max:.3e}, {rel:.2e} of its largest value{flag}");
                bad += usize::from(rel > 0.02);
            }
        }
    }
    println!("{} tensors compared, {bad} flagged", ours.len());
    Ok(())
}
