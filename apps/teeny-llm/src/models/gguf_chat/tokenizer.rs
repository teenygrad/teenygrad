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

//! The tokenizer of a GGUF chat model (GigaChat4, Qwen4), rebuilt from the GGUF.
//!
//! The GGUF carries a GPT-2 style byte-level BPE (`tokenizer.ggml.model = gpt2`) with
//! a named pre-tokenizer (`gigachat4`, or Qwen's `qwen35` / `qwen4`). This assembles the equivalent `tokenizer.json` and
//! hands it to the `tokenizers` crate.

use serde_json::{Value, json};

use crate::gguf::Gguf;
use crate::tokenizer::HfTokenizer;

/// llama.cpp's `LLAMA_VOCAB_PRE_TYPE_GIGACHAT4` split (`llama-vocab.cpp`).
const SPLIT: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// llama.cpp's `LLAMA_VOCAB_PRE_TYPE_QWEN35` split, also Qwen4's (`llama-vocab.cpp`).
const QWEN35_SPLIT: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// GGML token types that are not plain text: control (3) and user-defined (4).
fn is_special(kind: i64) -> bool {
    kind == 3 || kind == 4
}

/// The `tokenizer.json` document equivalent to the GGUF's vocabulary.
pub fn tokenizer_json(g: &Gguf) -> anyhow::Result<Value> {
    anyhow::ensure!(
        g.str("tokenizer.ggml.model")? == "gpt2",
        "not a byte-level BPE vocabulary"
    );
    let pre = g.str("tokenizer.ggml.pre")?;
    // Qwen4 sets llama.cpp's ignore_merges: a piece that is a whole vocabulary entry is
    // that token, whatever the merges would make of it.
    let (split, ignore_merges) = match pre {
        "gigachat4" => (SPLIT, false),
        "qwen35" => (QWEN35_SPLIT, false),
        "qwen4" => (QWEN35_SPLIT, true),
        other => anyhow::bail!("pre-tokenizer `{other}` is not one this reads"),
    };
    let tokens = g.strings("tokenizer.ggml.tokens")?;
    let kinds: Vec<i64> = g
        .array("tokenizer.ggml.token_type")?
        .iter()
        .map(|v| match v {
            crate::gguf::Value::Int(k) => Ok(*k),
            other => anyhow::bail!("token type {other:?}"),
        })
        .collect::<anyhow::Result<_>>()?;
    let merges = g.strings("tokenizer.ggml.merges")?;

    let vocab: serde_json::Map<String, Value> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| ((*t).to_owned(), json!(i)))
        .collect();
    let added: Vec<Value> = tokens
        .iter()
        .zip(&kinds)
        .enumerate()
        .filter(|(_, (_, k))| is_special(**k))
        .map(|(i, (t, _))| {
            json!({
                "id": i, "content": t, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true,
            })
        })
        .collect();
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": split}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            ],
        },
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": merges,
        },
    }))
}

pub fn load(g: &Gguf) -> anyhow::Result<HfTokenizer> {
    let json = tokenizer_json(g)?.to_string();
    HfTokenizer::from_json(&json).map_err(|e| anyhow::anyhow!("{e}"))
}
