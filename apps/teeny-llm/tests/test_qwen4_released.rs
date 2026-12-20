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

//! Qwen4-35B-A3B's released GGUF through the step-graph engine, against Petr's CPU
//! reference, a token at a time. Opt-in: set `QWEN4_GGUF` to the model (its first file,
//! or the folder holding it), e.g. Unsloth's `UD-IQ3_S`, and run with `--ignored`.
//! It needs about 20 GB of memory on a CPU backend.

#![cfg(all(
    feature = "qwen4",
    any(
        feature = "cuda",
        feature = "qemu",
        all(riscv_backend, target_arch = "riscv64"),
        all(x86_backend, target_arch = "x86_64")
    )
))]

use teeny_llm::gguf::Gguf;
use teeny_llm::models::qwen4::{Engine, Reference};

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m })
        .0
}

#[test]
#[ignore = "needs the Qwen4-35B-A3B GGUF: set QWEN4_GGUF"]
fn test_qwen4_released_model_matches_the_reference() {
    let Some(path) = std::env::var_os("QWEN4_GGUF") else {
        eprintln!("QWEN4_GGUF is not set; skipping");
        return;
    };
    let path = Gguf::find(std::path::Path::new(&path)).expect("finding the GGUF");
    let g = Gguf::open(&path).expect("opening the GGUF");
    let mut reference = Reference::new(&g).expect("the reference");
    let mut engine = Engine::new(&g, 64).expect("the engine");
    println!("{:?}", engine.config());

    // "The capital of France is", by the GGUF's own byte-level BPE pieces (`Ġ` is a
    // space), then the reference's greedy picks.
    let vocab = g.strings("tokenizer.ggml.tokens").expect("the vocabulary");
    let mut tokens: Vec<u32> = ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"]
        .iter()
        .map(|p| {
            vocab
                .iter()
                .position(|v| v == p)
                .unwrap_or_else(|| panic!("no token {p}")) as u32
        })
        .collect();
    let steps = tokens.len() + 4;
    let mut i = 0;
    while i < steps {
        let tok = tokens[i];
        let t0 = std::time::Instant::now();
        let want = reference.step(tok).expect("a reference step");
        let t1 = std::time::Instant::now();
        let got = engine.step(&[tok]).expect("an engine step");
        let t2 = std::time::Instant::now();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale;
        let (a, b) = (argmax(&got), argmax(&want));
        println!(
            "step {i} token {tok}: worst error {err:.2e} of the largest logit {scale:.2}; \
             argmax {a} (reference {b}); reference {:.1}s, engine {:.1}s",
            (t1 - t0).as_secs_f32(),
            (t2 - t1).as_secs_f32()
        );
        assert!(err < 2e-3, "step {i}: worst error {err:.2e}");
        assert_eq!(
            a, b,
            "step {i}: the engine and the reference pick different tokens"
        );
        if i + 1 == tokens.len() && tokens.len() < steps {
            tokens.push(b as u32);
        }
        i += 1;
    }
}
