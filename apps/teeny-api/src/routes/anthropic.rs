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

//! Anthropic's Messages API (`/v1/messages`), so clients such as Claude Code can talk to the
//! server directly. A request is rewritten into an OpenAI chat request and validated by the
//! same code as `/v1/chat/completions`; the reply is rewritten back into Anthropic's shapes.

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response, sse::Event},
    routing::post,
};
use futures::{StreamExt, stream};
use serde_json::{Map, Value, json};
use teeny_llm::chat::{self, ChatEvent, ChatFinishReason, ChatUsage};

use super::{AppState, ServerState, new_id, sse_only};
use crate::openai::{chat::CreateChatCompletionRequest, error::ApiError};

pub(super) fn routes(router: Router<ServerState>) -> Router<ServerState> {
    router
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
}

/// An error in Anthropic's envelope, with the status the OpenAI side chose.
struct AnthropicError(ApiError);

impl<E: Into<ApiError>> From<E> for AnthropicError {
    fn from(e: E) -> Self {
        Self(e.into())
    }
}

impl IntoResponse for AnthropicError {
    fn into_response(self) -> Response {
        let kind = match self.0.status {
            StatusCode::NOT_FOUND => "not_found_error",
            s if s.is_server_error() => "api_error",
            _ => "invalid_request_error",
        };
        (self.0.status, Json(error_body(kind, &self.0.body.message))).into_response()
    }
}

fn error_body(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

fn invalid(message: impl Into<String>) -> AnthropicError {
    AnthropicError(ApiError::invalid_request(message, None))
}

/// The id of the model to serve `requested` with. Claude Code names Claude models (its
/// background tasks ask for a small one whatever the main model is), so a name the server
/// doesn't know falls back to the first model it serves rather than failing.
fn resolve_model(engine: &AppState, requested: &str) -> Result<String, AnthropicError> {
    match engine.model(requested) {
        Ok(m) => Ok(m.id),
        Err(e) => match engine.models().into_iter().next() {
            Some(m) => Ok(m.id),
            None => Err(e.into()),
        },
    }
}

/// The text of a `system` field or a `tool_result` content: a string or a list of blocks.
fn flat_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// An Anthropic image block as an OpenAI `image_url` part.
fn image_part(block: &Value) -> Option<Value> {
    let source = block.get("source")?;
    let url = match source.get("type")?.as_str()? {
        "base64" => format!(
            "data:{};base64,{}",
            source.get("media_type")?.as_str()?,
            source.get("data")?.as_str()?
        ),
        "url" => source.get("url")?.as_str()?.to_owned(),
        _ => return None,
    };
    Some(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// Appends one Anthropic message to `out` as OpenAI messages. A user turn's tool results
/// become `tool` messages ahead of the rest of the turn, as OpenAI orders them.
fn push_message(message: &Value, out: &mut Vec<Value>) -> Result<(), AnthropicError> {
    let role = message.get("role").and_then(Value::as_str).unwrap_or("");
    let content = message.get("content").unwrap_or(&Value::Null);
    let blocks: Vec<Value> = match content {
        Value::String(s) => vec![json!({"type": "text", "text": s})],
        Value::Array(b) => b.clone(),
        _ => {
            return Err(invalid(
                "message content must be a string or a list of blocks",
            ));
        }
    };
    match role {
        "user" => {
            let mut parts = Vec::new();
            for block in &blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => parts.push(json!({"type": "text", "text": block["text"]})),
                    Some("image") => parts.extend(image_part(block)),
                    Some("tool_result") => {
                        let mut text = flat_text(block.get("content").unwrap_or(&Value::Null));
                        if block.get("is_error").and_then(Value::as_bool) == Some(true) {
                            text = format!("Error: {text}");
                        }
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": text,
                        }));
                    }
                    Some("document") => {
                        if let Some(data) = block.pointer("/source/data").and_then(Value::as_str) {
                            parts.push(json!({"type": "text", "text": data}));
                        }
                    }
                    _ => {}
                }
            }
            if !parts.is_empty() {
                out.push(json!({"role": "user", "content": parts}));
            }
        }
        "assistant" => {
            let mut text = String::new();
            let mut thinking = String::new();
            let mut calls = Vec::new();
            for block in &blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => text.push_str(block["text"].as_str().unwrap_or("")),
                    Some("tool_use") => calls.push(json!({
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": block.get("input").unwrap_or(&json!({})).to_string(),
                        },
                    })),
                    Some("thinking") => thinking.push_str(block["thinking"].as_str().unwrap_or("")),
                    _ => {}
                }
            }
            let mut m = json!({"role": "assistant", "content": text});
            if !thinking.is_empty() {
                m["reasoning_content"] = json!(thinking);
            }
            if !calls.is_empty() {
                m["tool_calls"] = Value::Array(calls);
            }
            out.push(m);
        }
        // Not in Anthropic's spec, but Claude Code sends mid-conversation system turns.
        "system" => out.push(json!({"role": "system", "content": flat_text(content)})),
        other => return Err(invalid(format!("unknown message role `{other}`"))),
    }
    Ok(())
}

/// Rewrites an Anthropic Messages request as an OpenAI chat request.
fn to_openai(req: &Value, model: &str, stream: bool) -> Result<Value, AnthropicError> {
    let mut messages = Vec::new();
    if let Some(system) = req.get("system") {
        let text = flat_text(system);
        if !text.is_empty() {
            messages.push(json!({"role": "system", "content": text}));
        }
    }
    for m in req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("`messages` is required"))?
    {
        push_message(m, &mut messages)?;
    }

    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    out.insert("messages".into(), Value::Array(messages));
    out.insert("stream".into(), json!(stream));
    if let Some(n) = req.get("max_tokens") {
        out.insert("max_tokens".into(), n.clone());
    }
    for key in ["temperature", "top_p", "top_k"] {
        if let Some(v) = req.get(key) {
            out.insert(key.into(), v.clone());
        }
    }
    if let Some(stop) = req.get("stop_sequences").filter(|s| !s.is_null()) {
        out.insert("stop".into(), stop.clone());
    }
    // Server tools (web search and the like) have no schema and can't run here.
    let tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            Some(json!({
                "type": "function",
                "function": {
                    "name": t.get("name")?,
                    "description": t.get("description").cloned().unwrap_or(json!("")),
                    "parameters": t.get("input_schema")?,
                },
            }))
        })
        .collect();
    if !tools.is_empty() {
        out.insert("tools".into(), Value::Array(tools));
        if let Some(choice) = req.get("tool_choice") {
            let mapped = match choice.get("type").and_then(Value::as_str) {
                Some("any") => json!("required"),
                Some("none") => json!("none"),
                Some("tool") => json!({"type": "function", "function": {"name": choice["name"]}}),
                _ => json!("auto"),
            };
            out.insert("tool_choice".into(), mapped);
            if choice
                .get("disable_parallel_tool_use")
                .and_then(Value::as_bool)
                == Some(true)
            {
                out.insert("parallel_tool_calls".into(), json!(false));
            }
        }
    }
    if let Some(kind) = req.pointer("/thinking/type").and_then(Value::as_str) {
        out.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": kind != "disabled"}),
        );
    }
    Ok(Value::Object(out))
}

fn stop_reason(reason: ChatFinishReason) -> &'static str {
    match reason {
        ChatFinishReason::Stop | ChatFinishReason::ContentFilter => "end_turn",
        ChatFinishReason::Length => "max_tokens",
        ChatFinishReason::ToolCalls => "tool_use",
    }
}

fn usage(u: &ChatUsage) -> Value {
    json!({
        "input_tokens": u.prompt_tokens.saturating_sub(u.cached_prompt_tokens),
        "cache_read_input_tokens": u.cached_prompt_tokens,
        "cache_creation_input_tokens": 0,
        "output_tokens": u.completion_tokens,
    })
}

/// A tool call's input as JSON. Models can write invalid JSON; that becomes an empty input
/// rather than a failed reply, so the client can report the bad call back to the model.
fn tool_input(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return json!({});
    }
    serde_json::from_str(raw).unwrap_or_else(|_| json!({}))
}

async fn messages(
    State(engine): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Response, AnthropicError> {
    let Json(req) = body?;
    let requested = req.get("model").and_then(Value::as_str).unwrap_or("");
    let model = resolve_model(&engine, requested)?;
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let openai: CreateChatCompletionRequest =
        serde_json::from_value(to_openai(&req, &model, stream)?)
            .map_err(|e| invalid(e.to_string()))?;
    let events = engine.chat_stream(openai.into_core()?)?;
    let id = new_id("msg");

    if !stream {
        let done = chat::collect(&model, 1, events).await?;
        let choice = done.choices.into_iter().next();
        let mut content = Vec::new();
        let mut reason = "end_turn";
        if let Some(c) = choice {
            reason = stop_reason(c.finish_reason);
            if let Some(r) = c.message.reasoning.filter(|r| !r.is_empty()) {
                content.push(json!({"type": "thinking", "thinking": r, "signature": ""}));
            }
            if let Some(t) = c.message.content.filter(|t| !t.is_empty()) {
                content.push(json!({"type": "text", "text": t}));
            }
            for call in c.message.tool_calls {
                content.push(json!({
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": tool_input(&call.input),
                }));
            }
        }
        return Ok(Json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": reason,
            "stop_sequence": null,
            "usage": usage(&done.usage),
        }))
        .into_response());
    }

    let start = sse(
        "message_start",
        &json!({
            "type": "message_start",
            "message": {
                "id": id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        }),
    );
    let mut blocks = Blocks::default();
    let mut reason = "end_turn";
    let rest = events.flat_map(move |item| {
        let out = match item {
            Err(e) => {
                tracing::warn!(error = %e, "generation failed mid-stream");
                let e = ApiError::from(e);
                vec![sse("error", &error_body("api_error", &e.body.message))]
            }
            Ok(ChatEvent::Delta { delta, .. }) => {
                let mut out = Vec::new();
                if let Some(r) = delta.reasoning.filter(|r| !r.is_empty()) {
                    blocks.open(
                        Open::Thinking,
                        &mut out,
                        || json!({"type": "thinking", "thinking": "", "signature": ""}),
                    );
                    out.push(blocks.delta(json!({"type": "thinking_delta", "thinking": r})));
                }
                if let Some(t) = delta.content.filter(|t| !t.is_empty()) {
                    blocks.open(Open::Text, &mut out, || json!({"type": "text", "text": ""}));
                    out.push(blocks.delta(json!({"type": "text_delta", "text": t})));
                }
                for call in delta.tool_calls {
                    let start = json!({
                        "type": "tool_use",
                        "id": call.id.clone().unwrap_or_else(|| new_id("toolu")),
                        "name": call.name.clone().unwrap_or_default(),
                        "input": {},
                    });
                    blocks.open(Open::Tool(call.index), &mut out, || start);
                    if !call.input.is_empty() {
                        out.push(blocks.delta(
                            json!({"type": "input_json_delta", "partial_json": call.input}),
                        ));
                    }
                }
                out
            }
            Ok(ChatEvent::Finish { reason: r, .. }) => {
                reason = stop_reason(r);
                let mut out = Vec::new();
                blocks.close(&mut out);
                out
            }
            Ok(ChatEvent::Timings(_)) => Vec::new(),
            Ok(ChatEvent::Usage(u)) => vec![
                sse(
                    "message_delta",
                    &json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": reason, "stop_sequence": null},
                        "usage": usage(&u),
                    }),
                ),
                sse("message_stop", &json!({"type": "message_stop"})),
            ],
        };
        stream::iter(out)
    });
    Ok(sse_only(stream::once(async { start }).chain(rest)))
}

fn sse(name: &str, data: &Value) -> Event {
    Event::default().event(name).data(data.to_string())
}

/// Which content block a stream has open.
#[derive(Clone, Copy, PartialEq)]
enum Open {
    Thinking,
    Text,
    Tool(u32),
}

/// The content blocks of a streamed reply: Anthropic streams them one at a time, each
/// opened and closed around its deltas.
#[derive(Default)]
struct Blocks {
    open: Option<Open>,
    next: u32,
}

impl Blocks {
    fn open(&mut self, kind: Open, out: &mut Vec<Event>, start: impl FnOnce() -> Value) {
        if self.open == Some(kind) {
            return;
        }
        self.close(out);
        self.open = Some(kind);
        out.push(sse(
            "content_block_start",
            &json!({"type": "content_block_start", "index": self.next, "content_block": start()}),
        ));
    }

    fn delta(&self, delta: Value) -> Event {
        sse(
            "content_block_delta",
            &json!({"type": "content_block_delta", "index": self.next, "delta": delta}),
        )
    }

    fn close(&mut self, out: &mut Vec<Event>) {
        if self.open.take().is_some() {
            out.push(sse(
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": self.next}),
            ));
            self.next += 1;
        }
    }
}

/// A rough token count (four bytes a token). Claude Code asks for one to decide when to
/// compact; an estimate serves that without running the tokenizer.
async fn count_tokens(
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Response, AnthropicError> {
    let Json(req) = body?;
    let bytes = req.get("system").map_or(0, |s| s.to_string().len())
        + req.get("messages").map_or(0, |m| m.to_string().len())
        + req.get("tools").map_or(0, |t| t.to_string().len());
    Ok(Json(json!({"input_tokens": bytes.div_ceil(4)})).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_round_trip_becomes_openai_messages() {
        let req = json!({
            "model": "x", "max_tokens": 10, "system": [{"type": "text", "text": "be brief"}],
            "tools": [{"name": "ls", "description": "list", "input_schema": {"type": "object"}},
                      {"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm"},
                    {"type": "tool_use", "id": "t1", "name": "ls", "input": {"p": "."}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "a.txt"},
                    {"type": "text", "text": "go on"}]},
            ],
        });
        let out = to_openai(&req, "m", false).ok().unwrap();
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0], json!({"role": "system", "content": "be brief"}));
        assert_eq!(
            msgs[2]["tool_calls"][0]["function"]["arguments"],
            "{\"p\":\".\"}"
        );
        assert_eq!(
            msgs[3],
            json!({"role": "tool", "tool_call_id": "t1", "content": "a.txt"})
        );
        assert_eq!(msgs[4]["role"], "user");
        assert_eq!(out["tools"].as_array().unwrap().len(), 1);
        assert_eq!(out["tool_choice"], "required");
        assert_eq!(msgs[2]["reasoning_content"], "hm");
        let core = serde_json::from_value::<CreateChatCompletionRequest>(out)
            .ok()
            .and_then(|r| r.into_core().ok())
            .unwrap();
        let replayed = core.messages.iter().find_map(|m| match m {
            chat::Message::Assistant(a) => a.reasoning.clone(),
            _ => None,
        });
        assert_eq!(replayed.as_deref(), Some("hm"));
    }

    #[test]
    fn unknown_role_is_rejected() {
        let req = json!({"messages": [{"role": "robot", "content": "x"}]});
        assert!(to_openai(&req, "m", false).is_err());
    }

    #[test]
    fn bad_tool_json_becomes_empty_input() {
        assert_eq!(tool_input("{oops"), json!({}));
        assert_eq!(tool_input("{\"a\":1}"), json!({"a": 1}));
    }
}
