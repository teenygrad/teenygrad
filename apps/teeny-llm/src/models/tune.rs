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

//! Measuring a model's kernels on each of the device's units, into the Tune DB
//! (`teeny_runtime::tune::TuneDb`), for placement (teenygrad#377). On random weights:
//! tuning reads the model's config, never its checkpoint.

use teeny_runtime as runtime;
pub use teeny_runtime::tune::{TuneOptions, TuneReport};

use super::{LoadOptions, Model};
use crate::error::{Error, Result};

/// The step sizes a `prompt`-token prompt runs at, in chunks of `chunk` tokens, then
/// decoding's one: `chunk` if the prompt has a whole chunk, the remainder if any, and 1.
pub fn step_rows(prompt: usize, chunk: usize) -> Vec<usize> {
    let mut rows = Vec::new();
    if prompt >= chunk {
        rows.push(chunk);
    }
    if !prompt.is_multiple_of(chunk) {
        rows.push(prompt % chunk);
    }
    if !rows.contains(&1) {
        rows.push(1);
    }
    rows
}

impl Model {
    /// Measures this model's kernels for a `prompt`-token prompt and decoding, on every
    /// unit, into the Tune DB under the kernel cache (`$TEENYC_CACHE_DIR/tune/...`). Keys
    /// already there are skipped, so an interrupted tune continues where it stopped.
    pub fn tune(
        self,
        options: &LoadOptions,
        prompt: u32,
        tune: &TuneOptions,
    ) -> Result<TuneReport> {
        let failed = |what: &str, e: anyhow::Error| Error::Inference(format!("{what}: {e:#}"));
        let dir = self.prepare(options)?;
        let device = runtime::open().map_err(|e| failed("opening the device", e))?;
        let fingerprint = runtime::tune::Fingerprint::of(&device)
            .map_err(|e| failed("fingerprinting the device", e))?;
        let mut db = runtime::tune::TuneDb::open(&runtime::tune::cache_dir(), &fingerprint)
            .map_err(|e| failed("opening the Tune DB", e))?;
        options.report(&format!("tuning into {}", db.path().display()));
        let mut rng = runtime::tune::Rng::new(0x7e11_7e11);
        let prompt = prompt as usize;
        let progress = |what: &str| options.report(what);
        match self {
            #[cfg(feature = "functiongemma3")]
            Model::FunctionGemma3 => {
                use super::decoder::runner::CompiledStep;
                use super::functiongemma::{config::GemmaConfig, serve};
                let cfg = GemmaConfig::load(&dir.join("config.json"))
                    .map_err(|e| failed("reading config.json", e))?;
                let spec = cfg.decoder();
                let context = options.context_length_for(self, serve::DEFAULT_CONTEXT)? as usize;
                let mut report = TuneReport::default();
                for tokens in step_rows(prompt, serve::CHUNK) {
                    progress(&format!("tuning the {tokens}-token step"));
                    let model = CompiledStep::compile_for_tuning(&device, &spec, tokens, context)
                        .map_err(|e| {
                        failed(&format!("compiling the {tokens}-token step"), e)
                    })?;
                    let got = model
                        .tune_into(&device, &mut db, &mut rng, tune)
                        .map_err(|e| failed(&format!("tuning the {tokens}-token step"), e))?;
                    report.tuned += got.tuned;
                    report.skipped += got.skipped;
                    report.written += got.written;
                }
                Ok(report)
            }
            #[cfg(feature = "inkling2")]
            Model::Inkling2Mini => {
                use super::inkling2::{Inkling2Config, engine, serve};
                let cfg = Inkling2Config::load(&dir.join("config.json"))
                    .map_err(|e| failed("reading config.json", e))?
                    .text_config;
                let context = options.context_length_for(self, serve::DEFAULT_CONTEXT)? as usize;
                engine::tune(
                    &device, &cfg, context, prompt, &mut db, &mut rng, tune, &progress,
                )
                .map_err(|e| failed("tuning", e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::step_rows;

    #[test]
    fn test_step_rows_are_the_chunk_the_remainder_and_one() {
        assert_eq!(step_rows(40, 16), vec![16, 8, 1]);
        assert_eq!(step_rows(32, 16), vec![16, 1]);
        assert_eq!(step_rows(5, 16), vec![5, 1]);
        assert_eq!(step_rows(17, 16), vec![16, 1]);
        assert_eq!(step_rows(0, 16), vec![1]);
    }

    #[cfg(feature = "inkling2")]
    #[test]
    fn test_inkling2_keys_follow_graph_key() {
        use crate::models::inkling2::{Inkling2Config, engine::tune_keys, session::graph_keys};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/inkling2-mini-config.json");
        let cfg = Inkling2Config::load(&path).expect("config").text_config;
        let keys = tune_keys(&cfg, 40);
        // The chunk, the remainder and decoding; nothing else was asked for.
        let mut tokens: Vec<usize> = keys.iter().map(|k| k.tokens).collect();
        tokens.sort_unstable();
        tokens.dedup();
        assert_eq!(tokens, vec![1, 8, 16]);
        for rows in [16, 8, 1] {
            // graph_keys adds decoding's keys to every prompt width; take this width's.
            let want: Vec<_> = graph_keys(&cfg, rows)
                .into_iter()
                .filter(|k| k.tokens == rows)
                .collect();
            let got: Vec<_> = keys.iter().filter(|k| k.tokens == rows).copied().collect();
            assert_eq!(got, want, "at {rows} tokens");
        }
        // Messages only on the looped core's layers.
        let core = cfg.loop_config.core_start..cfg.loop_config.core_end;
        assert!(
            keys.iter()
                .filter(|k| k.messages)
                .all(|k| core.contains(&k.layer))
        );
        assert!(keys.iter().any(|k| k.messages));
    }
}
