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

//! FunctionGemma's tool calling end to end over HTTP: the model loaded as `teeny-api`
//! loads it, behind the real router, asked through `/v1/chat/completions`.
//!
//! Needs the gated model (`GEMMA_MODEL_DIR`, the Hugging Face snapshot folder) and a
//! backend, so it is ignored by default:
//!
//! ```text
//! GEMMA_MODEL_DIR=... cargo test --release -p teeny-api --features functiongemma3,cuda \
//!     --test api_functiongemma -- --ignored --nocapture
//! ```

mod common;

use std::path::PathBuf;

use common::{post, spawn_server, sse_payloads};
use serde_json::{Value, json};
use teeny_api::ServedModel;
use teeny_llm::models::{LoadOptions, Model};

const MODEL: &str = "functiongemma3";

fn weather_tool() -> Value {
    json!([{"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }}])
}

fn ask_weather() -> Value {
    json!({"role": "user", "content": "What is the weather in Paris?"})
}

/// A server over FunctionGemma, loaded from `GEMMA_MODEL_DIR` with a 512-token context.
async fn spawn_functiongemma() -> String {
    let model_dir = PathBuf::from(std::env::var("GEMMA_MODEL_DIR").expect("set GEMMA_MODEL_DIR"));
    let options = LoadOptions::default()
        .with_model_dir(model_dir)
        .with_context_length(512)
        .with_progress(|s| eprintln!("  [{s}]"));
    let loaded = tokio::task::spawn_blocking(move || Model::FunctionGemma3.load(&options))
        .await
        .expect("the loading thread panicked")
        .expect("load FunctionGemma");
    spawn_server(vec![ServedModel::from(loaded)]).await
}

/// One model load serves every check, in turn: a tool call, the follow-up with the tool's
/// result (reusing the KV cache), the same call streamed, and a forced call refused.
#[tokio::test]
#[ignore = "needs GEMMA_MODEL_DIR (gated model) and a backend"]
async fn test_functiongemma_tool_calls_over_http() {
    let base = spawn_functiongemma().await;

    // The model listed under its tag.
    let list: Value = reqwest::get(format!("{base}/v1/models"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        list["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"].as_str().is_some_and(|id| id.starts_with(MODEL))),
        "{list}"
    );

    // 1. A question the tool answers: the reply is a call, not text.
    let (status, body) = post(
        &base,
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [ask_weather()], "tools": weather_tool(),
               "max_completion_tokens": 64}),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let first: Value = serde_json::from_str(&body).unwrap();
    let choice = &first["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
    let message = &choice["message"];
    assert_eq!(message["role"], "assistant");
    let calls = message["tool_calls"].as_array().expect("tool_calls");
    assert_eq!(calls.len(), 1, "{body}");
    let call = &calls[0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    let id = call["id"].as_str().expect("a call id");
    assert!(!id.is_empty());
    let arguments: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().expect("arguments")).unwrap();
    assert_eq!(arguments, json!({"city": "Paris"}), "{body}");
    let first_prompt = first["usage"]["prompt_tokens"].as_u64().unwrap();

    // 2. The tool's result sent back: the model answers in text, and the KV cache keeps
    // the first turn.
    let (status, body) = post(
        &base,
        "/v1/chat/completions",
        json!({"model": MODEL, "tools": weather_tool(), "max_completion_tokens": 64,
        "messages": [
            ask_weather(),
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": id, "content": "sunny, 21C"}
        ]}),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let second: Value = serde_json::from_str(&body).unwrap();
    let choice = &second["choices"][0];
    assert_eq!(choice["finish_reason"], "stop", "{body}");
    let content = choice["message"]["content"]
        .as_str()
        .expect("a text answer");
    println!("answer: {content}");
    assert!(
        content.contains("21"),
        "the answer should use the tool's result: {content}"
    );
    let cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        cached >= first_prompt / 2,
        "the second turn should reuse the first's KV cache: {}",
        second["usage"]
    );

    // 3. The first request streamed: the call arrives as one complete delta.
    let (status, body) = post(
        &base,
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [ask_weather()], "tools": weather_tool(),
               "max_completion_tokens": 64, "stream": true,
               "stream_options": {"include_usage": true}}),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let chunks = sse_payloads(&body);
    let deltas: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].get(0))
        .collect();
    assert_eq!(deltas.len(), 1, "{body}");
    let delta = deltas[0];
    assert_eq!(delta["index"], 0);
    assert_eq!(delta["type"], "function");
    assert_eq!(delta["function"]["name"], "get_weather");
    let arguments: Value =
        serde_json::from_str(delta["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, json!({"city": "Paris"}));
    let finish = chunks
        .iter()
        .find_map(|c| c["choices"][0]["finish_reason"].as_str())
        .expect("a finish reason");
    assert_eq!(finish, "tool_calls");
    assert!(
        chunks.last().unwrap()["usage"]["total_tokens"]
            .as_u64()
            .is_some()
    );

    // 4. A forced call: FunctionGemma decides for itself, so the request is refused.
    let (status, body) = post(
        &base,
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [ask_weather()], "tools": weather_tool(),
               "tool_choice": "required"}),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["code"], "unsupported_parameter", "{body}");
    assert_eq!(err["error"]["param"], "tool_choice", "{body}");
}
