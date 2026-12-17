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

//! FunctionGemma as a chat model, served by `models::serving`: its engine (the
//! compiled step graphs and the KV cache) and its chat format (the template, and the
//! function calls in its replies).
//!
//! The KV cache is kept between requests: a conversation re-sent with one more turn only
//! processes the new turn.

use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use teeny_runtime as runtime;

use super::GemmaConfig;
use super::chat::{Chat, parse_calls};
use super::runner::{CompiledStep, Session, Weights, argmax};
use crate::chat::{
    Capabilities, ChatEvent, ChatFinishReason, ChatRequest, ContentPart, Delta, Message,
    ToolCallDelta, ToolCallKind, ToolChoice, ToolKind, ToolSupport,
};
use crate::models::serving::{self, ChatFormat, Engine, Reply, Serve, Served};
use crate::models::{LoadOptions, LoadedModel, Model};
use crate::tokenizer::StreamDecoder;
use crate::{Error, Result};

/// The KV cache size when [`LoadOptions::context_length`] is not given.
pub const DEFAULT_CONTEXT: u32 = 1024;

/// Tokens per prompt-processing step: prompts run through a step compiled for this many
/// tokens while a whole chunk remains, then a token at a time. Public so an ahead-of-time
/// build compiles the steps loading will use.
pub const CHUNK: usize = 16;

/// A fresh tool call id. OpenAI's contract is that ids are unique within a conversation,
/// and a conversation spans many replies, so numbering a reply's calls from 0 would give
/// a later call the id of an earlier one. Ids count up for the life of the process, after
/// a tag from its start time so a restarted server does not reuse them either.
fn next_call_id() -> String {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TAG: OnceLock<u64> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tag = TAG.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    });
    format!("call_{tag:x}_{}", NEXT.fetch_add(1, Ordering::Relaxed))
}

/// Token ids that end a reply besides the config's EOS: `<eos>`,
/// `<start_function_response>` (the model waits for a tool's result) and `<end_of_turn>`.
const STOP_IDS: [u32; 3] = [1, 50, 106];

/// Loads FunctionGemma for [`Model::load`]: the weights, the device and both step graphs,
/// on a worker thread that then serves chat requests.
pub(crate) fn load(model: Model, options: &LoadOptions) -> Result<LoadedModel> {
    serving::load(
        model,
        options,
        Served {
            default_context: DEFAULT_CONTEXT,
            owned_by: "google",
            capabilities,
        },
        GemmaFormat::load,
        start,
    )
}

/// What FunctionGemma does: text in and out with function calling (several calls a
/// turn, never forced: it decides for itself), stop strings, greedy decoding, one choice.
pub fn capabilities(context_length: u32) -> Capabilities {
    Capabilities {
        context_length,
        tools: ToolSupport {
            functions: true,
            custom: false,
            parallel: true,
            forced: false,
            strict: false,
        },
        stop_strings: true,
        max_choices: 1,
        ..Capabilities::default()
    }
}

fn weights_error(what: &str, e: anyhow::Error) -> Error {
    Error::Weights(format!("{what}: {e:#}"))
}

/// The worker: reads the config and weights, opens the device, compiles the chunked and
/// one-token step graphs, then serves requests.
fn start(serve: Serve<GemmaFormat>, dir: &Path, context: usize, options: &LoadOptions) {
    let cfg = match GemmaConfig::load(&dir.join("config.json")) {
        Ok(c) => c,
        Err(e) => return serve.fail(weights_error("reading config.json", e)),
    };
    options.report("loading weights");
    let weights = match Weights::load(&dir.join("model.safetensors")) {
        Ok(w) => w,
        Err(e) => return serve.fail(weights_error("reading model.safetensors", e)),
    };
    options.report(&format!("opening the {} device", runtime::BACKEND_NAME));
    let device = match runtime::open() {
        Ok(d) => d,
        Err(e) => {
            return serve.fail(Error::Inference(format!(
                "opening the {} device: {e:#}",
                runtime::BACKEND_NAME
            )));
        }
    };
    let mut session = Session::new(cfg.clone(), context);
    let (chunk, one) = match compile(&device, &cfg, &weights, &mut session, options) {
        Ok(steps) => steps,
        Err(e) => return serve.fail(e),
    };
    // The compiled steps hold their own copies.
    drop(weights);
    serve.run(
        &mut GemmaEngine {
            device: &device,
            session,
            chunk,
            one,
        },
        // No drafters yet: speculative decoding comes with #226.
        None,
    );
}

/// Compiles the chunked and one-token step graphs, loads the weights into them, and
/// allocates the KV cache.
fn compile<'d>(
    device: &runtime::Device<'d>,
    cfg: &GemmaConfig,
    weights: &Weights,
    session: &mut Session<'d>,
    options: &LoadOptions,
) -> Result<(CompiledStep<'d>, CompiledStep<'d>)> {
    let capacity = session.cache.capacity();
    let compile = |tokens: usize| {
        options.report(&format!("compiling the {tokens}-token step"));
        CompiledStep::new(device, cfg, weights, tokens, capacity, &session.past())
            .map_err(|e| Error::Inference(format!("compiling the {tokens}-token step: {e:#}")))
    };
    let chunk = compile(CHUNK)?;
    let one = compile(1)?;
    session
        .allocate(device, &one)
        .map_err(|e| Error::Inference(format!("allocating the KV cache: {e:#}")))?;
    Ok((chunk, one))
}

/// FunctionGemma on its device: the session and its two compiled steps.
struct GemmaEngine<'r, 'd: 'r> {
    device: &'r runtime::Device<'d>,
    session: Session<'d>,
    /// The step for [`CHUNK`] tokens, which runs prompts.
    chunk: CompiledStep<'d>,
    /// The one-token step.
    one: CompiledStep<'d>,
}

impl Engine for GemmaEngine<'_, '_> {
    fn capacity(&self) -> usize {
        self.session.cache.capacity()
    }

    fn len(&self) -> usize {
        self.session.cache.len()
    }

    fn prefill(&mut self, prompt: &[u32]) -> anyhow::Result<(Vec<f32>, usize)> {
        // What `feed` keeps: the shared prefix, less the token it must run.
        let cached = self
            .session
            .cache
            .shared(prompt)
            .min(prompt.len().saturating_sub(1));
        let logits = self
            .session
            .feed(self.device, &mut self.chunk, &mut self.one, prompt)?;
        Ok((logits, cached))
    }

    fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        self.session.step(self.device, &mut self.one, &[token])
    }

    fn pick(&self, logits: &[f32]) -> u32 {
        argmax(logits)
    }
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// FunctionGemma's chat template, and how its replies carry function calls.
struct GemmaFormat {
    chat: Chat,
    /// Token ids that end a reply.
    stop: Vec<u32>,
}

impl GemmaFormat {
    fn load(dir: &Path) -> Result<Self> {
        let cfg = GemmaConfig::load(&dir.join("config.json"))
            .map_err(|e| weights_error("reading config.json", e))?;
        let chat = Chat::load(dir).map_err(|e| weights_error("reading the chat template", e))?;
        let mut stop = cfg.eos_token_id.ids();
        stop.extend(STOP_IDS);
        Ok(Self { chat, stop })
    }
}

impl ChatFormat for GemmaFormat {
    type Plan = ReplyPlan;

    fn prepare(&self, request: &ChatRequest) -> Result<(Vec<u32>, ReplyPlan)> {
        let (messages, tools) = template_inputs(request)?;
        let prompt = self
            .chat
            .prompt(&messages, &tools)
            .map_err(|e| Error::InvalidRequest(format!("rendering the chat template: {e:#}")))?;
        Ok((prompt, ReplyPlan::for_request(request)))
    }

    fn reply<'a>(&'a self, plan: ReplyPlan) -> Box<dyn Reply + 'a> {
        Box::new(GemmaReply {
            decoder: self.chat.stream_decoder(),
            assembler: ReplyAssembler::new(plan),
            stop: &self.stop,
        })
    }
}

/// A reply as it is generated: decoded a token at a time, then assembled into content
/// and function calls.
struct GemmaReply<'a> {
    decoder: Box<dyn StreamDecoder + Send + 'a>,
    assembler: ReplyAssembler,
    stop: &'a [u32],
}

impl Reply for GemmaReply<'_> {
    fn push(&mut self, token: u32) -> Result<(Vec<ChatEvent>, bool)> {
        let piece = self.decoder.step(token)?.unwrap_or_default();
        let (events, done) = self.assembler.push(&piece)?;
        Ok((events, done || self.stop.contains(&token)))
    }

    fn finish(self: Box<Self>, hit_limit: bool) -> Vec<ChatEvent> {
        self.assembler.finish(hit_limit)
    }
}

/// The chat template's `messages` and `tools` for `request`, as Hugging Face's
/// `apply_chat_template` takes them (OpenAI-style JSON). Tool results name the function
/// they answer, found by their call id among the earlier assistant turns.
pub fn template_inputs(request: &ChatRequest) -> Result<(Value, Value)> {
    let mut call_names: HashMap<&str, &str> = HashMap::new();
    let mut messages = Vec::with_capacity(request.messages.len());
    for (i, m) in request.messages.iter().enumerate() {
        messages.push(match m {
            Message::Developer { content, .. } => json!({"role": "developer", "content": content}),
            Message::System { content, .. } => json!({"role": "system", "content": content}),
            Message::User { content, .. } => {
                let text: String = content
                    .iter()
                    .map(|p| match p {
                        ContentPart::Text(t) => Ok(t.as_str()),
                        other => Err(Error::UnsupportedParameter {
                            model: request.model.clone(),
                            parameter: format!("messages[{i}].content"),
                            detail: format!(
                                "a `{}` part (the model reads text only)",
                                other.kind()
                            ),
                        }),
                    })
                    .collect::<Result<_>>()?;
                json!({"role": "user", "content": text})
            }
            Message::Assistant(a) => {
                for c in &a.tool_calls {
                    call_names.insert(c.id.as_str(), c.name.as_str());
                }
                let mut msg = json!({"role": "assistant"});
                if let Some(text) = &a.content {
                    msg["content"] = json!(text);
                }
                if !a.tool_calls.is_empty() {
                    msg["tool_calls"] = a
                        .tool_calls
                        .iter()
                        .map(|c| {
                            json!({"type": "function", "function": {
                                "name": c.name, "arguments": json_or_text(&c.input)
                            }})
                        })
                        .collect();
                }
                msg
            }
            Message::Tool {
                tool_call_id,
                content,
            } => {
                let name = call_names.get(tool_call_id.as_str()).ok_or_else(|| {
                    Error::InvalidParameter {
                        parameter: format!("messages[{i}].tool_call_id"),
                        detail: format!(
                            "`{tool_call_id}` is not the id of a tool call in an earlier \
                             assistant message"
                        ),
                    }
                })?;
                let result = serde_json::from_str::<Value>(content)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| Value::String(content.clone()));
                json!({"role": "tool", "name": name, "content": result})
            }
        });
    }
    Ok((Value::Array(messages), Value::Array(offered_tools(request))))
}

/// JSON text as a value, or as a string when it is not JSON.
fn json_or_text(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_owned()))
}

/// The function declarations the model is shown: none under `tool_choice: none`, only the
/// allowed ones under `allowed_tools`.
fn offered_tools(request: &ChatRequest) -> Vec<Value> {
    let allowed: Option<&[String]> = match &request.tool_choice {
        ToolChoice::None => return Vec::new(),
        ToolChoice::Allowed { tools, .. } => Some(tools),
        _ => None,
    };
    request
        .tools
        .iter()
        .filter(|t| allowed.is_none_or(|a| a.contains(&t.name)))
        .filter_map(|t| match &t.kind {
            ToolKind::Function { parameters, .. } => {
                let mut f = json!({"name": t.name});
                if let Some(d) = &t.description {
                    f["description"] = json!(d);
                }
                if let Some(p) = parameters {
                    f["parameters"] = p.clone();
                }
                Some(json!({"type": "function", "function": f}))
            }
            // Refused by validation: FunctionGemma declares no custom tools.
            ToolKind::Custom { .. } => None,
        })
        .collect()
}

/// How a reply is to be shaped, from its request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplyPlan {
    /// Most tokens to generate; `None` is whatever the context leaves.
    pub max_tokens: Option<usize>,
    /// Strings that end the reply's text, not included in it.
    pub stop: Vec<String>,
    /// Whether to stop after the first function call.
    pub single_call: bool,
    /// The function a call that leaves out its name means: the only one offered.
    pub sole_function: Option<String>,
}

impl ReplyPlan {
    pub fn for_request(request: &ChatRequest) -> Self {
        let offered = offered_tools(request);
        let sole_function = match offered.as_slice() {
            [only] => only["function"]["name"].as_str().map(str::to_owned),
            _ => None,
        };
        Self {
            max_tokens: request.max_completion_tokens.map(|n| n as usize),
            stop: request.sampling.stop.clone(),
            single_call: request.parallel_tool_calls == Some(false),
            sole_function,
        }
    }
}

const CALL_START: &str = "<start_function_call>";
const CALL_END: &str = "<end_function_call>";

/// Turns FunctionGemma's raw output, as it is decoded, into chat events for choice 0: the
/// text before any function call as content deltas, each function call as one tool-call
/// delta once it is complete, then the finish.
#[derive(Debug)]
pub struct ReplyAssembler {
    plan: ReplyPlan,
    raw: String,
    /// The content sent so far.
    sent: String,
    /// Function calls sent so far.
    calls: usize,
    /// Whether a stop string ended the text.
    stopped: bool,
}

impl ReplyAssembler {
    pub fn new(plan: ReplyPlan) -> Self {
        Self {
            plan,
            raw: String::new(),
            sent: String::new(),
            calls: 0,
            stopped: false,
        }
    }

    /// Adds the next decoded piece. Returns the events it completes, and whether the reply
    /// is over (a stop string, or the one call a single-call request allows).
    pub fn push(&mut self, piece: &str) -> Result<(Vec<ChatEvent>, bool)> {
        self.raw.push_str(piece);
        let mut events = Vec::new();
        if !self.stopped {
            let (text, stop_at) = self.speech();
            let end = match stop_at {
                Some(at) => {
                    self.stopped = true;
                    at
                }
                None => self.safe_end(&text),
            };
            self.send_content(&text[..end], &mut events);
            if self.stopped {
                return Ok((events, true));
            }
        }
        let done = self.send_calls(&mut events)?;
        Ok((events, done))
    }

    /// The events that end the reply: content held back in case it began a stop string,
    /// and the finish. `hit_limit` is whether generation ran out of tokens.
    pub fn finish(mut self, hit_limit: bool) -> Vec<ChatEvent> {
        let mut events = Vec::new();
        if !self.stopped {
            let (text, stop_at) = self.speech();
            let end = stop_at.unwrap_or(text.len());
            self.send_content(&text[..end], &mut events);
        }
        let reason = if self.calls > 0 {
            ChatFinishReason::ToolCalls
        } else if hit_limit && !self.stopped {
            ChatFinishReason::Length
        } else {
            ChatFinishReason::Stop
        };
        events.push(ChatEvent::Finish { index: 0, reason });
        events
    }

    /// The reply's text so far (markers removed, up to the first function call), and
    /// where in it the first stop string begins.
    fn speech(&self) -> (String, Option<usize>) {
        let before_call = self
            .raw
            .find(CALL_START)
            .map_or(&self.raw[..], |i| &self.raw[..i]);
        let mut text = before_call.to_owned();
        for m in ["<end_of_turn>", "<start_function_response>", "<eos>"] {
            text = text.replace(m, "");
        }
        let text = text.trim_start().to_owned();
        let stop_at = self
            .plan
            .stop
            .iter()
            .filter_map(|s| text.find(s.as_str()))
            .min();
        (text, stop_at)
    }

    /// How much of `text` can be sent: all but trailing whitespace (which the reply may
    /// yet end on) and a tail that could be the start of a stop string.
    fn safe_end(&self, text: &str) -> usize {
        let mut end = text.trim_end().len();
        let hold = self
            .plan
            .stop
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        end = end.min(text.len().saturating_sub(hold));
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        end
    }

    fn send_content(&mut self, text: &str, events: &mut Vec<ChatEvent>) {
        // The text only grows, so what was sent is a prefix of it.
        if text.len() > self.sent.len() && text.starts_with(self.sent.as_str()) {
            let piece = text[self.sent.len()..].to_owned();
            self.sent.push_str(&piece);
            events.push(ChatEvent::Delta {
                index: 0,
                delta: Delta {
                    content: Some(piece),
                    ..Delta::default()
                },
            });
        }
    }

    /// Sends the function calls completed since the last piece. Returns whether a
    /// single-call request now has its call.
    fn send_calls(&mut self, events: &mut Vec<ChatEvent>) -> Result<bool> {
        let complete = self.raw.matches(CALL_END).count();
        if complete <= self.calls {
            return Ok(false);
        }
        let calls = parse_calls(&self.raw).map_err(|e| {
            Error::Inference(format!("the model wrote a malformed function call: {e:#}"))
        })?;
        for (index, call) in calls.into_iter().enumerate().skip(self.calls) {
            let name = if call.name.is_empty() {
                self.plan.sole_function.clone().unwrap_or_default()
            } else {
                call.name
            };
            events.push(ChatEvent::Delta {
                index: 0,
                delta: Delta {
                    tool_calls: vec![ToolCallDelta {
                        index: count(index),
                        id: Some(next_call_id()),
                        name: Some(name),
                        kind: Some(ToolCallKind::Function),
                        input: call.args.to_string(),
                    }],
                    ..Delta::default()
                },
            });
            self.calls = index + 1;
            if self.plan.single_call {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{AssistantMessage, ChatStream, ChatUsage, Sampling, Tool, ToolCall, collect};

    fn weather() -> Tool {
        Tool {
            name: "get_weather".into(),
            description: Some("Current weather".into()),
            kind: ToolKind::Function {
                parameters: Some(
                    json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                ),
                strict: false,
            },
        }
    }

    fn timer() -> Tool {
        Tool {
            name: "set_timer".into(),
            description: None,
            kind: ToolKind::Function {
                parameters: None,
                strict: false,
            },
        }
    }

    /// Feeds `pieces` through an assembler and collects the events, as the worker does.
    fn assemble(plan: ReplyPlan, pieces: &[&str], hit_limit: bool) -> Vec<ChatEvent> {
        let mut a = ReplyAssembler::new(plan);
        let mut events = Vec::new();
        for p in pieces {
            let (out, done) = a.push(p).unwrap();
            events.extend(out);
            if done {
                break;
            }
        }
        events.extend(a.finish(hit_limit));
        events
    }

    async fn completion(events: Vec<ChatEvent>) -> crate::chat::ChatCompletion {
        let mut events = events;
        events.push(ChatEvent::Usage(ChatUsage::default()));
        let stream: ChatStream = Box::pin(futures::stream::iter(events.into_iter().map(Ok)));
        collect("functiongemma3:270m", 1, stream).await.unwrap()
    }

    #[test]
    fn test_template_inputs_map_a_tool_conversation() {
        let request = ChatRequest {
            messages: vec![
                Message::Developer {
                    content: "You can call functions.".into(),
                    name: None,
                },
                Message::user("Weather in Paris?"),
                Message::Assistant(AssistantMessage {
                    tool_calls: vec![ToolCall {
                        id: "call_0".into(),
                        name: "get_weather".into(),
                        kind: ToolCallKind::Function,
                        input: r#"{"city":"Paris"}"#.into(),
                    }],
                    ..AssistantMessage::default()
                }),
                Message::Tool {
                    tool_call_id: "call_0".into(),
                    content: r#"{"temperature_c": 18}"#.into(),
                },
                Message::Tool {
                    tool_call_id: "call_0".into(),
                    content: "sunny".into(),
                },
            ],
            tools: vec![weather(), timer()],
            ..ChatRequest::default()
        };
        let (messages, tools) = template_inputs(&request).unwrap();
        assert_eq!(
            messages,
            json!([
                {"role": "developer", "content": "You can call functions."},
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "tool_calls": [{"type": "function", "function": {
                    "name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "name": "get_weather", "content": {"temperature_c": 18}},
                {"role": "tool", "name": "get_weather", "content": "sunny"},
            ])
        );
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        assert_eq!(tools[0]["function"]["description"], "Current weather");
        assert_eq!(
            tools[1],
            json!({"type": "function", "function": {"name": "set_timer"}})
        );
    }

    #[test]
    fn test_template_inputs_refuse_a_result_for_an_unknown_call() {
        let request = ChatRequest {
            messages: vec![
                Message::user("hi"),
                Message::Tool {
                    tool_call_id: "call_9".into(),
                    content: "{}".into(),
                },
            ],
            ..ChatRequest::default()
        };
        let err = template_inputs(&request).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidParameter { parameter, .. } if parameter == "messages[1].tool_call_id"),
            "{err}"
        );
    }

    #[test]
    fn test_tool_choice_decides_which_tools_the_model_sees() {
        let base = ChatRequest {
            messages: vec![Message::user("hi")],
            tools: vec![weather(), timer()],
            ..ChatRequest::default()
        };
        let none = ChatRequest {
            tool_choice: ToolChoice::None,
            ..base.clone()
        };
        assert_eq!(template_inputs(&none).unwrap().1, json!([]));
        let allowed = ChatRequest {
            tool_choice: ToolChoice::Allowed {
                mode: crate::chat::AllowedMode::Auto,
                tools: vec!["set_timer".into()],
            },
            ..base.clone()
        };
        let (_, tools) = template_inputs(&allowed).unwrap();
        assert_eq!(tools.as_array().unwrap().len(), 1);
        // With one function offered, a call without a name means it.
        assert_eq!(
            ReplyPlan::for_request(&allowed).sole_function.as_deref(),
            Some("set_timer")
        );
        assert_eq!(ReplyPlan::for_request(&base).sole_function, None);
    }

    #[tokio::test]
    async fn test_reply_assembler_streams_text_and_finishes() {
        let events = assemble(
            ReplyPlan::default(),
            &["Hel", "lo", " wor", "ld", "!", "<end_of_turn>"],
            false,
        );
        let deltas = events
            .iter()
            .filter(|e| matches!(e, ChatEvent::Delta { .. }))
            .count();
        assert!(deltas > 1, "streamed in pieces: {events:?}");
        let c = completion(events).await;
        assert_eq!(
            c.choices[0].message.content.as_deref(),
            Some("Hello world!")
        );
        assert_eq!(c.choices[0].finish_reason, ChatFinishReason::Stop);
    }

    #[tokio::test]
    async fn test_reply_assembler_stops_at_a_stop_string_split_across_pieces() {
        let plan = ReplyPlan {
            stop: vec!["STOP".into()],
            ..ReplyPlan::default()
        };
        let events = assemble(plan, &["one two S", "TO", "P three"], false);
        let c = completion(events).await;
        assert_eq!(c.choices[0].message.content.as_deref(), Some("one two "));
        assert_eq!(c.choices[0].finish_reason, ChatFinishReason::Stop);
    }

    #[tokio::test]
    async fn test_reply_assembler_reports_the_token_limit() {
        let c = completion(assemble(ReplyPlan::default(), &["partial"], true)).await;
        assert_eq!(c.choices[0].message.content.as_deref(), Some("partial"));
        assert_eq!(c.choices[0].finish_reason, ChatFinishReason::Length);
    }

    /// Ids must stay unique across replies, not just within one: a conversation that
    /// calls a tool twice answers both calls, and answering one id twice is invalid.
    #[test]
    fn test_tool_call_ids_are_unique_across_replies() {
        let ids: std::collections::HashSet<String> = (0..100).map(|_| next_call_id()).collect();
        assert_eq!(ids.len(), 100);
    }

    #[tokio::test]
    async fn test_reply_assembler_turns_function_calls_into_tool_calls() {
        let plan = ReplyPlan {
            sole_function: Some("get_weather".into()),
            ..ReplyPlan::default()
        };
        let events = assemble(
            plan,
            &[
                CALL_START,
                "call:get_weather{city:<escape>Paris<escape>}",
                CALL_END,
                CALL_START,
                "call{city:<escape>Lima<escape>}",
                CALL_END,
                "<start_function_response>",
            ],
            false,
        );
        let c = completion(events).await;
        let ch = &c.choices[0];
        assert_eq!(ch.finish_reason, ChatFinishReason::ToolCalls);
        assert_eq!(ch.message.content, None);
        let calls: Vec<(&str, &str)> = ch
            .message
            .tool_calls
            .iter()
            .map(|t| (t.name.as_str(), t.input.as_str()))
            .collect();
        assert_eq!(
            calls,
            [
                ("get_weather", r#"{"city":"Paris"}"#),
                ("get_weather", r#"{"city":"Lima"}"#),
            ]
        );
        let ids: Vec<&str> = ch
            .message
            .tool_calls
            .iter()
            .map(|t| t.id.as_str())
            .collect();
        assert!(ids.iter().all(|id| id.starts_with("call_")), "{ids:?}");
        assert_ne!(ids[0], ids[1], "a reply's calls need distinct ids");
    }

    #[tokio::test]
    async fn test_reply_assembler_stops_after_one_call_when_asked() {
        let plan = ReplyPlan {
            single_call: true,
            ..ReplyPlan::default()
        };
        let mut a = ReplyAssembler::new(plan);
        let (_, done) = a.push("<start_function_call>call:a{x:1}").unwrap();
        assert!(!done);
        let (events, done) = a.push(CALL_END).unwrap();
        assert!(done);
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn test_reply_assembler_refuses_a_malformed_call() {
        let mut a = ReplyAssembler::new(ReplyPlan::default());
        let err = a
            .push("<start_function_call>call:get_weather<end_function_call>")
            .unwrap_err();
        assert!(matches!(err, Error::Inference(_)), "{err}");
    }

    #[test]
    fn test_reply_plan_follows_the_request() {
        let plan = ReplyPlan::for_request(&ChatRequest {
            messages: vec![Message::user("hi")],
            tools: vec![weather()],
            max_completion_tokens: Some(32),
            parallel_tool_calls: Some(false),
            sampling: Sampling {
                stop: vec!["\n".into()],
                ..Sampling::default()
            },
            ..ChatRequest::default()
        });
        assert_eq!(
            plan,
            ReplyPlan {
                max_tokens: Some(32),
                stop: vec!["\n".into()],
                single_call: true,
                sole_function: Some("get_weather".into()),
            }
        );
    }

    #[test]
    fn test_capabilities_refuse_what_functiongemma_cannot_do() {
        let caps = capabilities(1024);
        let refuse = |r: ChatRequest| crate::chat::validate("functiongemma3:270m", &caps, &r);
        let base = ChatRequest {
            messages: vec![Message::user("hi")],
            tools: vec![weather()],
            ..ChatRequest::default()
        };
        assert!(refuse(base.clone()).is_ok());
        for bad in [
            ChatRequest {
                n: 2,
                ..base.clone()
            },
            ChatRequest {
                tool_choice: ToolChoice::Required,
                ..base.clone()
            },
            ChatRequest {
                sampling: Sampling {
                    temperature: Some(0.7),
                    ..Sampling::default()
                },
                ..base.clone()
            },
        ] {
            assert!(
                matches!(refuse(bad), Err(Error::UnsupportedParameter { .. })),
                "accepted what FunctionGemma cannot do"
            );
        }
    }
}
