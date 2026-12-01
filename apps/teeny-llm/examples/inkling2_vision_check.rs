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

//! Checks the CUDA vision tower against transformers' (`scripts/inkling2-vision-ref.py`),
//! stage by stage, and times it.
//!
//! Usage: `inkling2_vision_check --image <png> --reference <ref.bin> --model <vision dir>
//! [--device <n>]`

use std::collections::HashMap;
use std::path::PathBuf;

use clap::Parser;
use teeny_llm::models::inkling2::vision::{VisionConfig, VisionTower, preprocess};
use teeny_test::model::runtime;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    image: PathBuf,
    #[arg(long)]
    reference: PathBuf,
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value_t = 1)]
    device: usize,
}

/// The reference file's records: name to (shape, values).
fn read_reference(path: &PathBuf) -> anyhow::Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
    let bytes = std::fs::read(path)?;
    let mut at = 0;
    let mut out = HashMap::new();
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
    while at < bytes.len() {
        let end = at + bytes[at..].iter().position(|&b| b == 0).ok_or_else(|| anyhow::anyhow!("bad record"))?;
        let name = String::from_utf8(bytes[at..end].to_vec())?;
        at = end + 1;
        let ndim = u32_at(&bytes, at);
        at += 4;
        let shape: Vec<usize> = (0..ndim).map(|i| u32_at(&bytes, at + 4 * i)).collect();
        at += 4 * ndim;
        let n: usize = shape.iter().product();
        let values = bytes[at..at + 4 * n].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        at += 4 * n;
        out.insert(name, (shape, values));
    }
    Ok(out)
}

fn compare(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
    let mean = got.iter().zip(want).map(|(g, w)| (g - w).abs() as f64).sum::<f64>() / want.len() as f64;
    println!("{what:>9}: max |err| {worst:.3e} (max |ref| {scale:.3e}, {:.2e} relative), mean |err| {mean:.3e}", worst / scale.max(1e-30));
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let reference = read_reference(&args.reference)?;
    let cfg = VisionConfig::default();
    let patches = preprocess(&std::fs::read(&args.image)?, &cfg)?;
    println!("{} x {} tokens", patches.rows, patches.cols);

    // The reference's pixels are [token, 40, 40, 3]; ours are rows of patches.
    let (_, px) = &reference["pixels"];
    let (width, p, tile) = (cfg.patch_width(), cfg.patch, cfg.tile());
    let mut ours = Vec::new();
    let mut theirs = Vec::new();
    for tok in 0..patches.tokens() {
        for ir in 0..cfg.merge {
            for ic in 0..cfg.merge {
                let row = 1 + (tok * cfg.merge + ir) * cfg.merge + ic;
                for pr in 0..p {
                    for pc in 0..p {
                        for c in 0..3 {
                            ours.push(patches.values[row * width + (pr * p + pc) * 3 + c]);
                            theirs.push(px[((tok * tile + ir * p + pr) * tile + ic * p + pc) * 3 + c]);
                        }
                    }
                }
            }
        }
    }
    compare("pixels", &ours, &theirs);

    let device = runtime::open_nth(args.device)?;
    let t0 = std::time::Instant::now();
    let tower = VisionTower::load(&device, &args.model, cfg, patches.tokens())?;
    println!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let mut stages = Vec::new();
    let features = tower.encode(&device, &patches, Some(&mut stages))?;
    compare("embed", &stages[0], &reference["embed"].1);
    compare("layer0", &stages[1], &reference["layer0"].1);
    compare("layer22", &stages[cfg.layers], &reference["layer22"].1);
    compare("features", &features, &reference["features"].1);

    let t = std::time::Instant::now();
    let runs = 5;
    for _ in 0..runs {
        tower.encode(&device, &patches, None)?;
    }
    println!("encode: {:.1} ms an image", t.elapsed().as_secs_f64() * 1e3 / runs as f64);
    Ok(())
}
