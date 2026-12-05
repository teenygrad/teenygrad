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

//! Vosk TTS against the reference tensors `scripts/vosk-reference.py` saves from ONNX Runtime.
//!
//! - `VOSK_MODELS`: where `vosk-convert.py` wrote the model (default `~/models/vosk`).
//! - `VOSK_REFERENCE`: the reference tensors (default `$VOSK_MODELS/reference`).
//! - `VOSK_MODEL` (default `vosk-model-tts-ru-0.9-multi`).
//!
//! Tests skip, saying so, when the model or references are missing.

#![cfg(feature = "vosk")]

use std::path::PathBuf;

use safetensors::SafeTensors;
use teeny_audio::speech::vosk::TextFrontEnd;

fn models() -> PathBuf {
    std::env::var("VOSK_MODELS").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join("models/vosk")
    })
}

fn name() -> String {
    std::env::var("VOSK_MODEL").unwrap_or_else(|_| "vosk-model-tts-ru-0.9-multi".into())
}

fn reference_dir() -> PathBuf {
    std::env::var("VOSK_REFERENCE").map(PathBuf::from).unwrap_or_else(|_| models().join("reference")).join(name())
}

/// The model's front end and the reference manifest, or `None` (with a note) when missing.
fn setup() -> Option<(TextFrontEnd, serde_json::Value)> {
    let manifest = reference_dir().join("manifest.json");
    if !models().join(format!("{}.dictionary", name())).exists() || !manifest.exists() {
        eprintln!("skipped: no Vosk model in {} or references in {}", models().display(), reference_dir().display());
        return None;
    }
    let front = TextFrontEnd::open(&models(), &name()).expect("opening the front end");
    let manifest = serde_json::from_str(&std::fs::read_to_string(manifest).unwrap()).unwrap();
    Some((front, manifest))
}

fn i64s(t: &SafeTensors, name: &str) -> (Vec<i64>, Vec<usize>) {
    let v = t.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
    (v.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect(), v.shape().to_vec())
}

fn f32s(t: &SafeTensors, name: &str) -> (Vec<f32>, Vec<usize>) {
    let v = t.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
    (v.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(), v.shape().to_vec())
}

#[test]
fn test_front_end_matches_vosk_tts() {
    let Some((front, manifest)) = setup() else { return };
    // The text is the same for every speaker: speaker 0's file per sentence.
    for entry in manifest["entries"].as_array().unwrap().iter().filter(|e| e["speaker"] == 0) {
        let text = entry["text"].as_str().unwrap();
        let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
        let t = SafeTensors::deserialize(&bytes).unwrap();
        let got = front.encode(text).unwrap_or_else(|e| panic!("{text}: {e:#}"));

        // The five id streams, [1, 5, T].
        let (ids, shape) = i64s(&t, "text.ids");
        let len = shape[2];
        assert_eq!(got.ids.len(), len, "{text}: phoneme count");
        for (p, row) in got.ids.iter().enumerate() {
            for (s, &id) in row.iter().enumerate() {
                assert_eq!(id, ids[s * len + p], "{text}: stream {s}, phoneme {p}");
            }
        }

        // ruBert's tokens.
        let (tokens, _) = i64s(&t, "bert.input_ids");
        let got_tokens: Vec<i64> = got.bert_tokens.iter().map(|&t| t as i64).collect();
        assert_eq!(got_tokens, tokens, "{text}: WordPiece tokens");

        // Each phoneme's word vector, [1, 768, T], picked from ruBert's output by our word map.
        let (out, _) = f32s(&t, "bert.out");
        let (words, _) = f32s(&t, "bert.words");
        for p in 0..len {
            let token = got.word_tokens[got.phoneme_word[p]];
            for d in 0..768 {
                assert_eq!(out[token * 768 + d], words[d * len + p], "{text}: phoneme {p}'s word vector");
            }
        }
        println!("{text}: {len} phonemes, {} tokens, {} words: match", tokens.len(), got.word_tokens.len());
    }
}

#[test]
fn test_front_end_matches_vosk_tts_on_more_text() {
    let Some((front, _)) = setup() else { return };
    let path = reference_dir().join("front_end.json");
    let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in &cases {
        let text = case["text"].as_str().unwrap();
        let got = front.encode(text);
        let Some(want) = case["ids"].as_array() else {
            // vosk-tts raised on this text; so must we.
            assert!(got.is_err(), "{text}: vosk-tts fails ({}), the port encodes it", case["error"]);
            continue;
        };
        let got = got.unwrap_or_else(|e| panic!("{text}: {e:#}"));
        let want: Vec<[i64; 5]> = want
            .iter()
            .map(|p| {
                let v: Vec<i64> = p.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                [v[0], v[1], v[2], v[3], v[4]]
            })
            .collect();
        assert_eq!(got.ids, want, "{text}: ids");
        let tokens: Vec<u32> = case["bert_tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(got.bert_tokens, tokens, "{text}: WordPiece tokens");
    }
    println!("{} texts match vosk-tts", cases.len());
}

#[test]
fn test_front_end_refuses_latin_text_by_name() {
    let Some((front, _)) = setup() else { return };
    let err = front.encode("альбом qwzxv").unwrap_err().to_string();
    assert!(err.contains("Russian only"), "{err}");
}
