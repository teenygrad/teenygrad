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

//! A GGUF chat model on the GPUs as a [`ChatModel`]: GigaChat4, and Qwen4 (whose
//! engine and reply format plug in through [`ServeEngine`] and [`Dialect`]).
//! [`Model::load`](crate::models::Model::load) starts a worker thread that owns the
//! GPU engine, and [`GgufChat`] sends it requests and streams the replies back.
//!
//! The prompt is the GGUF's own chat template (`tokenizer.chat_template`), rendered
//! with minijinja. Replies come back as `<think>` reasoning, then text, then tool calls
//! in the model's own layout (GigaChat4's `<｜GCML｜tool_calls>` block, Qwen4's
//! `<tool_call>` elements), which this file turns into reasoning, content and
//! tool-call deltas.
//!
//! Requests run one at a time. A request whose prompt extends the tokens already in the
//! cache (the usual next turn of a conversation) only reads its new tokens.

use std::sync::Arc;
use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};

use futures::channel::{mpsc as async_mpsc, oneshot};
use futures::future::BoxFuture;
use minijinja::{Environment, ErrorKind, context};
use serde_json::{Value, json};

use self::sample::{Defaults, Params, Sampler};
use super::gguf::Gguf;
use super::gpu::Engine;
use crate::chat::{
    Capabilities, ChatEvent, ChatFinishReason, ChatModel, ChatRequest, ChatStream, ChatUsage,
    ContentPart, Delta, Message, ReasoningEffort, ToolCallDelta, ToolCallKind, ToolChoice,
    ToolKind,
};
use crate::models::{LoadOptions, LoadedModel, Model};
use crate::tokenizer::{HfTokenizer, Tokenizer};
use crate::{Error, ModelInfo, Result};

/// The context when [`LoadOptions::context_length`] is not given; its caches fit beside
/// the weights on the two GPUs this was built on.
pub const DEFAULT_CONTEXT: u32 = 32_768;

const THINK_END: &str = "</think>";

/// A GPU engine the worker drives: read tokens, keep and put back its state.
pub(crate) trait ServeEngine: Sized + 'static {
    type Snapshot: Snap;
    fn load(g: &'static Gguf, ctx: usize) -> anyhow::Result<Self>;
    /// Feeds tokens; the logits after the last.
    fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>>;
    /// Feeds tokens whose logits nobody reads: a prompt's pieces before its last.
    fn feed(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        self.forward(tokens).map(drop)
    }
    fn reset(&mut self) -> anyhow::Result<()>;
    /// The positions the caches hold.
    fn context(&self) -> usize;
    /// Prompt tokens to read between checks that the client is still there.
    fn piece(&self) -> usize;
    /// The state a conversation of `n` or fewer tokens overwrites.
    fn save(&self, n: usize) -> anyhow::Result<Self::Snapshot>;
    fn restore(&mut self, snap: &Self::Snapshot) -> anyhow::Result<()>;
    /// Greedy guesses at the tokens after `next` (at most `room`), the engine having
    /// read every token before `next`; none when the engine cannot draft.
    fn draft(&mut self, _next: u32, _room: usize) -> anyhow::Result<Vec<u32>> {
        Ok(Vec::new())
    }
    /// Reads the next token and its drafts; the greedy pick after each.
    fn verify(&mut self, _tokens: &[u32]) -> anyhow::Result<Vec<u32>> {
        anyhow::bail!("this engine does not draft")
    }
    /// Reads the next token and its drafts, as [`Self::verify`]; the logits after each,
    /// for a sampled reply to pick from.
    fn verify_logits(&mut self, _tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        anyhow::bail!("this engine does not draft")
    }
    /// Whether [`Self::verify_logits`] works, so a sampled reply can use drafts.
    fn can_verify_logits(&self) -> bool {
        false
    }
    /// Forgets the last `n` drafts the last verify read.
    fn rollback(&mut self, _n: usize) -> anyhow::Result<()> {
        anyhow::bail!("this engine does not draft")
    }
    /// Sequences the engine can hold at once ([`batch::serve`] runs requests
    /// concurrently when more than one); 1 keeps one request at a time.
    fn batch_slots() -> usize {
        1
    }
    /// The context the server keeps without `--context`.
    fn default_context() -> u32 {
        DEFAULT_CONTEXT
    }
    /// The context a single-sequence server first tries to load, of the `context` it
    /// may grow to.
    fn start_context(context: usize) -> usize {
        context
    }
    /// Whether a snapshot restores into an engine loaded with another context, so a
    /// growing conversation need not be read again.
    fn snapshots_carry_over() -> bool {
        false
    }
    /// An engine with caches for `slots` sequences of `ctx` positions each.
    fn load_slots(g: &'static Gguf, ctx: usize, slots: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(slots == 1, "this engine holds one sequence");
        Self::load(g, ctx)
    }
    /// Makes `slot` the sequence the single-sequence calls work on.
    fn select(&mut self, slot: usize) -> anyhow::Result<()> {
        anyhow::ensure!(slot == 0, "this engine holds one sequence");
        Ok(())
    }
    /// Each `(slot, token)` reads its token; the greedy pick after each, in order.
    fn decode_batch(&mut self, _rows: &[(usize, u32)]) -> anyhow::Result<Vec<u32>> {
        anyhow::bail!("this engine holds one sequence")
    }
    /// Whether [`Self::draft_batch`] and [`Self::verify_batch`] work, so concurrent
    /// requests draft too.
    fn batch_drafts(&self) -> bool {
        false
    }
    /// A greedy guess at the token after each `(slot, next)`, the slot having read
    /// every token before `next`.
    fn draft_batch(&mut self, _rows: &[(usize, u32)]) -> anyhow::Result<Vec<u32>> {
        anyhow::bail!("this engine does not draft in batches")
    }
    /// Each `(slot, tokens)` reads its next token and drafts; the greedy pick after
    /// each token, per slot.
    fn verify_batch(&mut self, _rows: &[(usize, Vec<u32>)]) -> anyhow::Result<Vec<Vec<u32>>> {
        anyhow::bail!("this engine does not draft in batches")
    }
    /// Loads a vision tower from the model's folder when there is one, so prompts can
    /// hold images; whether it did.
    fn load_vision(&mut self, _dir: &std::path::Path) -> anyhow::Result<bool> {
        Ok(false)
    }
    /// An image's rows in a prompt: the id each row carries, and how many rows.
    fn image_tokens(&self, _bytes: &[u8]) -> anyhow::Result<(u32, usize)> {
        anyhow::bail!("this model reads no images")
    }
    /// Embeds image `id` (from [`Self::image_tokens`]) unless its rows are ready.
    fn embed_image(&mut self, _id: u32, _bytes: &[u8]) -> anyhow::Result<()> {
        anyhow::bail!("this model reads no images")
    }
    /// Whether `t` is an image's row rather than a token.
    fn is_image(&self, _t: u32) -> bool {
        false
    }
    /// Whether [`Self::group_feed`] and [`Self::group_collect`] work: two batches in
    /// flight at once, each GPU working on one.
    fn pipelines(&self) -> bool {
        false
    }
    /// Starts batch `g` (0 or 1): each `(slot, tokens)` reads its tokens, kept for
    /// rollbacks when `drafted`; the picks come from [`Self::group_collect`].
    fn group_feed(
        &mut self,
        _g: usize,
        _rows: &[(usize, Vec<u32>)],
        _drafted: bool,
    ) -> anyhow::Result<()> {
        anyhow::bail!("this engine does not pipeline")
    }
    /// Batch `g`'s greedy picks after each token, per slot as fed.
    fn group_collect(&mut self, _g: usize) -> anyhow::Result<Vec<Vec<u32>>> {
        anyhow::bail!("this engine does not pipeline")
    }
    /// Forgets the last `n` drafts slot `slot`'s last verify read.
    fn rollback_slot(&mut self, slot: usize, n: usize) -> anyhow::Result<()> {
        self.select(slot)?;
        self.rollback(n)
    }
}

mod batch;
mod sample;

pub(crate) trait Snap {
    /// The most tokens a conversation may reach before restoring would be wrong.
    fn rows(&self) -> usize;
}

impl ServeEngine for Engine<'static> {
    type Snapshot = super::gpu::Snapshot;
    fn load(g: &'static Gguf, ctx: usize) -> anyhow::Result<Self> {
        Engine::load(g, ctx)
    }
    fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        Engine::forward(self, tokens)
    }
    fn reset(&mut self) -> anyhow::Result<()> {
        Engine::reset(self)
    }
    fn context(&self) -> usize {
        Engine::context(self)
    }
    fn piece(&self) -> usize {
        Engine::piece(self)
    }
    fn save(&self, n: usize) -> anyhow::Result<Self::Snapshot> {
        Engine::save(self, n)
    }
    fn restore(&mut self, snap: &Self::Snapshot) -> anyhow::Result<()> {
        Engine::restore(self, snap)
    }
}

impl Snap for super::gpu::Snapshot {
    fn rows(&self) -> usize {
        super::gpu::Snapshot::rows(self)
    }
}

/// How a model's replies are laid out, and what else differs between the models.
pub(crate) struct Dialect {
    pub owned_by: &'static str,
    /// Set to `off` to have requests that set no `reasoning_effort` answer without
    /// thinking (quicker replies); a request asking for an effort still thinks.
    pub thinking_var: &'static str,
    /// Tokens besides EOS that end the model's turn, by their text.
    pub stops: &'static [&'static str],
    /// Text that ends the reply where it appears.
    pub message_sep: Option<&'static str>,
    pub tools: ToolFormat,
    /// The presence penalty a request that sets none gets, where sampling (which the
    /// GGUF recommends) is on.
    pub presence_penalty: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolFormat {
    /// One `<｜GCML｜tool_calls>` block of `<｜GCML｜invoke>` calls.
    Gcml,
    /// `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`
    /// elements, to the end of the reply (Qwen's coder layout).
    QwenXml,
}

pub(crate) const GIGACHAT4: Dialect = Dialect {
    owned_by: "ai-sage",
    thinking_var: "TEENY_GIGACHAT4_THINKING",
    stops: &["<|message_sep|>"],
    message_sep: Some("<|message_sep|>"),
    tools: ToolFormat::Gcml,
    presence_penalty: None,
};

pub(crate) const QWEN4: Dialect = Dialect {
    owned_by: "qwen",
    thinking_var: "TEENY_QWEN4_THINKING",
    stops: &["<|im_end|>", "<|endoftext|>"],
    message_sep: None,
    tools: ToolFormat::QwenXml,
    // Qwen's model cards suggest a presence penalty against endless repetition, which
    // quantized weights are more prone to; this IQ3 one looped on tool calls.
    presence_penalty: Some(1.0),
};

impl ToolFormat {
    fn start(self) -> &'static str {
        match self {
            Self::Gcml => "<｜GCML｜tool_calls>",
            Self::QwenXml => "<tool_call>",
        }
    }

    /// What closes the calls; None: they run to the end of the reply.
    fn end(self) -> Option<&'static str> {
        match self {
            Self::Gcml => Some("</｜GCML｜tool_calls>"),
            Self::QwenXml => None,
        }
    }
}

fn think_by_default(var: &str) -> Result<bool> {
    match std::env::var(var).as_deref() {
        Err(_) | Ok("on") => Ok(true),
        Ok("off") => Ok(false),
        Ok(other) => Err(Error::Weights(format!(
            "{var} is {other:?}; it takes on or off"
        ))),
    }
}

/// The reasoning's length for a `reasoning_effort`: the template has only on and off,
/// so the levels cap how long the model thinks before it must answer. Unset or high
/// leaves it to the model.
fn think_cap(effort: Option<ReasoningEffort>) -> Option<usize> {
    match effort? {
        ReasoningEffort::Minimal => Some(256),
        ReasoningEffort::Low => Some(1024),
        ReasoningEffort::Medium => Some(4096),
        ReasoningEffort::None | ReasoningEffort::High => None,
    }
}
pub(crate) fn load(model: Model, options: &LoadOptions) -> Result<LoadedModel> {
    load_gguf::<Engine<'static>>(model, options, &GIGACHAT4)
}

/// Loads a GGUF chat model onto the GPUs with engine `E`, replying in `dialect`.
pub(crate) fn load_gguf<E: ServeEngine>(
    model: Model,
    options: &LoadOptions,
    dialect: &'static Dialect,
) -> Result<LoadedModel> {
    let weights = |e: anyhow::Error| Error::Weights(format!("{e:#}"));
    let dir = options.model_dir.as_deref().ok_or_else(|| {
        Error::Weights(format!(
            "{model} loads from a GGUF: pass --model-dir with the .gguf file or its folder"
        ))
    })?;
    let path = Gguf::find(dir).map_err(weights)?;
    options.report(&format!("mapping {}", path.display()));
    // The engine borrows the GGUF for as long as it lives, and the worker keeps the
    // engine until the process ends, so the mapping is leaked rather than owned.
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(&path).map_err(weights)?));
    let parameters = g.tensors.values().map(|t| t.elements() as u64).sum();
    let tokenizer = Arc::new(super::tokenizer::load(g).map_err(weights)?);
    let template = Template::new(g, &tokenizer, dialect).map_err(weights)?;
    let context = options.context_length_for(model, E::default_context())?;
    // Concurrent requests split the context between their slots, fixed up front.
    let slots = E::batch_slots();
    let context = if slots > 1 {
        context / slots as u32
    } else {
        context
    };

    let (jobs, inbox) = mpsc::channel::<Job>();
    let (ready_tx, ready) = mpsc::sync_channel::<Result<bool>>(1);
    let vision_dir = if path.is_file() {
        path.parent()
            .map(std::path::Path::to_path_buf)
            .unwrap_or_default()
    } else {
        path.clone()
    };
    let worker_tok = tokenizer.clone();
    std::thread::Builder::new()
        .name(format!("{model}"))
        .spawn(move || {
            let loaded = if slots > 1 {
                E::load_slots(g, context as usize, slots)
            } else {
                load_start(E::start_context(context as usize), |ctx| E::load(g, ctx))
            };
            let mut engine = match loaded {
                Ok(e) => e,
                Err(e) => {
                    let _ = ready_tx.send(Err(Error::Inference(format!(
                        "loading {model} onto the GPUs: {e:#}"
                    ))));
                    return;
                }
            };
            let vision = match engine.load_vision(&vision_dir) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("no vision: loading the vision tower failed: {e:#}");
                    false
                }
            };
            let mut worker = Worker {
                engine: Some(engine),
                dialect,
                g,
                max: context as usize,
                vision: vision.then(|| vision_dir.clone()),
                tok: worker_tok,
                template,
                cached: Vec::new(),
                cut: std::cell::Cell::new(None),
                saved: None,
                head: None,
                types: Value::Null,
            };
            let _ = ready_tx.send(Ok(vision));
            if slots > 1 {
                batch::serve(worker, slots, inbox);
                return;
            }
            // Runs until every handle is dropped, which closes the channel.
            for job in inbox {
                worker.run(job);
            }
        })
        .map_err(|e| Error::Inference(format!("starting the {model} worker thread: {e}")))?;
    let vision = ready.recv().map_err(|_| {
        Error::Inference(format!(
            "the {model} worker stopped while loading (it panicked)"
        ))
    })??;
    let mut capabilities = capabilities(context);
    capabilities.input.image = vision;
    // The batched path decodes greedily; one sequence at a time samples.
    let defaults = if slots == 1 {
        capabilities.sampling = crate::chat::SamplingSupport {
            temperature: true,
            top_p: true,
            penalties: true,
            logit_bias: true,
            seed: true,
        };
        Defaults {
            presence_penalty: dialect.presence_penalty,
            ..Defaults::read(g)
        }
    } else {
        Defaults::default()
    };
    if defaults.samples() {
        eprintln!("sampling by default as the GGUF recommends: {defaults:?}");
    }
    options.report("ready");

    let chat = Arc::new(GgufChat {
        info: ModelInfo {
            id: options.id_for(model),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            owned_by: dialect.owned_by.to_owned(),
        },
        capabilities,
        defaults,
        jobs,
        think_by_default: think_by_default(dialect.thinking_var)?,
    });
    let tokenizer: Arc<dyn Tokenizer> = tokenizer;
    Ok(LoadedModel::from_chat(chat)
        .with_model(model)
        .with_parameters(parameters)
        .with_tokenizer(tokenizer))
}

/// Text in and out, greedy decoding, one choice, function tools, and reasoning that a
/// `reasoning_effort` of `none` turns off.
pub fn capabilities(context_length: u32) -> Capabilities {
    Capabilities {
        context_length,
        max_choices: 1,
        reasoning: true,
        tools: crate::chat::ToolSupport {
            functions: true,
            custom: false,
            parallel: true,
            forced: false,
            strict: false,
        },
        ..Capabilities::default()
    }
}

pub struct GgufChat {
    info: ModelInfo,
    capabilities: Capabilities,
    /// The sampling a request that sets none gets.
    defaults: Defaults,
    jobs: mpsc::Sender<Job>,
    /// Whether a request that sets no `reasoning_effort` thinks; see
    /// [`Dialect::thinking_var`].
    think_by_default: bool,
}

struct Job {
    messages: Value,
    /// The user messages' images, in order: each image part of `messages` names its
    /// index (`teeny_image`).
    images: Vec<Arc<Vec<u8>>>,
    tools: Value,
    reasoning: bool,
    /// The most tokens the reasoning may take; see [`think_cap`].
    think_cap: Option<usize>,
    max_tokens: Option<u32>,
    sampling: Params,
    started: oneshot::Sender<Result<()>>,
    events: async_mpsc::UnboundedSender<Result<ChatEvent>>,
}

impl ChatModel for GgufChat {
    fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn capabilities(&self) -> Capabilities {
        self.capabilities.clone()
    }

    fn chat(&self, request: ChatRequest) -> BoxFuture<'_, Result<ChatStream>> {
        Box::pin(async move {
            let (messages, images) = template_messages(&request)?;
            let (started, on_start) = oneshot::channel();
            let (events, stream) = async_mpsc::unbounded();
            self.jobs
                .send(Job {
                    messages,
                    images,
                    tools: template_tools(&request),
                    reasoning: match request.reasoning_effort {
                        None => self.think_by_default,
                        Some(e) => e != ReasoningEffort::None,
                    },
                    think_cap: think_cap(request.reasoning_effort),
                    max_tokens: request.max_completion_tokens,
                    sampling: Params::new(&request.sampling, &self.defaults),
                    started,
                    events,
                })
                .map_err(|_| self.stopped())?;
            on_start.await.map_err(|_| self.stopped())??;
            let stream: ChatStream = Box::pin(stream);
            Ok(stream)
        })
    }
}

impl GgufChat {
    fn stopped(&self) -> Error {
        Error::Inference(format!(
            "the {} worker thread has stopped (it panicked); reload the model",
            self.info.id
        ))
    }
}

/// The template's `messages`: OpenAI-style JSON, with tool-call arguments as objects,
/// which the template requires.
/// The bytes of an image sent as a `data:` URL (`data:image/png;base64,...`). Images
/// by `https:` URL would have the server fetch them, which it does not.
fn image_bytes(url: &str) -> std::result::Result<Vec<u8>, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err("only images sent inline, as base64 `data:` URLs, are read".into());
    };
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| "the image `data:` URL has no data".to_string())?;
    if !meta.ends_with(";base64") {
        return Err("the image `data:` URL is not base64".into());
    }
    base64_decode(data).ok_or_else(|| "the image's base64 is malformed".into())
}

/// Standard or URL-safe base64; padding and whitespace optional.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

fn template_messages(request: &ChatRequest) -> Result<(Value, Vec<Arc<Vec<u8>>>)> {
    let mut messages = Vec::with_capacity(request.messages.len());
    let mut images = Vec::new();
    for (i, m) in request.messages.iter().enumerate() {
        let text = |parts: &[ContentPart]| -> Result<String> {
            parts
                .iter()
                .map(|p| match p {
                    ContentPart::Text(t) => Ok(t.as_str()),
                    _ => Err(Error::UnsupportedParameter {
                        model: request.model.clone(),
                        parameter: format!("messages[{i}].content"),
                        detail: "only text content is supported".into(),
                    }),
                })
                .collect()
        };
        messages.push(match m {
            Message::Developer { content, .. } | Message::System { content, .. } => {
                json!({"role": "system", "content": content})
            }
            Message::User { content, .. }
                if content
                    .iter()
                    .any(|p| matches!(p, ContentPart::Image { .. })) =>
            {
                let mut parts = Vec::with_capacity(content.len());
                for (j, p) in content.iter().enumerate() {
                    parts.push(match p {
                        ContentPart::Text(t) => json!({"type": "text", "text": t}),
                        ContentPart::Image { url, .. } => {
                            let bytes =
                                image_bytes(url).map_err(|detail| Error::UnsupportedParameter {
                                    model: request.model.clone(),
                                    parameter: format!("messages[{i}].content[{j}]"),
                                    detail,
                                })?;
                            images.push(Arc::new(bytes));
                            json!({"type": "image", "teeny_image": images.len() - 1})
                        }
                        _ => {
                            return Err(Error::UnsupportedParameter {
                                model: request.model.clone(),
                                parameter: format!("messages[{i}].content[{j}]"),
                                detail: "only text and image content is supported".into(),
                            });
                        }
                    });
                }
                json!({"role": "user", "content": parts})
            }
            Message::User { content, .. } => json!({"role": "user", "content": text(content)?}),
            Message::Assistant(a) => {
                let content = a.content.clone().unwrap_or_default();
                // The template rejects a turn with neither text nor calls; a client
                // replaying an interrupted reply sends one.
                if content.trim().is_empty() && a.tool_calls.is_empty() {
                    continue;
                }
                let mut msg = json!({"role": "assistant", "content": content});
                // Sent back, the reasoning renders as the model wrote it, so the cache
                // that holds the reply can be reused for the next turn.
                if let Some(r) = a.reasoning.as_deref().filter(|r| !r.is_empty()) {
                    msg["reasoning_content"] = json!(r);
                }
                if !a.tool_calls.is_empty() {
                    msg["tool_calls"] = a
                        .tool_calls
                        .iter()
                        .map(|c| {
                            let args = serde_json::from_str::<Value>(&c.input)
                                .ok()
                                .filter(Value::is_object)
                                .unwrap_or_else(|| json!({}));
                            json!({"id": c.id, "type": "function",
                                   "function": {"name": c.name, "arguments": args}})
                        })
                        .collect();
                }
                msg
            }
            Message::Tool {
                tool_call_id,
                content,
            } => json!({"role": "tool", "tool_call_id": tool_call_id, "content": content}),
        });
    }
    Ok((Value::Array(messages), images))
}

/// The function tools the model is shown: none under `tool_choice: none`, only the
/// allowed ones under `allowed_tools`.
fn template_tools(request: &ChatRequest) -> Value {
    let allowed: Option<&[String]> = match &request.tool_choice {
        ToolChoice::None => return Value::Array(Vec::new()),
        ToolChoice::Allowed { tools, .. } => Some(tools),
        _ => None,
    };
    request
        .tools
        .iter()
        .filter(|t| allowed.is_none_or(|a| a.contains(&t.name)))
        .filter_map(|t| match &t.kind {
            ToolKind::Function { parameters, .. } => Some(json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description.clone().unwrap_or_default(),
                    "parameters": parameters.clone()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                },
            })),
            ToolKind::Custom { .. } => None,
        })
        .collect()
}

/// The GGUF's chat template, ready to render.
struct Template {
    env: Environment<'static>,
    bos: String,
    /// Tokens that end the model's turn.
    stop: Vec<u32>,
}

impl Template {
    fn new(g: &Gguf, tok: &HfTokenizer, dialect: &Dialect) -> anyhow::Result<Self> {
        let source = g.str("tokenizer.chat_template")?.to_owned();
        let inner = tok.inner();
        let name = |key: &str| -> anyhow::Result<String> {
            let id = g.usize(key)? as u32;
            inner
                .id_to_token(id)
                .ok_or_else(|| anyhow::anyhow!("{key} {id} is not in the vocabulary"))
        };
        // Qwen4's GGUF has no BOS (its template uses none).
        let bos = name("tokenizer.ggml.bos_token_id").unwrap_or_default();
        let mut stop = vec![g.usize("tokenizer.ggml.eos_token_id")? as u32];
        for s in dialect.stops {
            stop.extend(inner.token_to_id(s).filter(|id| !stop.contains(id)));
        }

        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<(), minijinja::Error> {
                Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_filter("tojson", tojson);
        env.add_function("dict", dict);
        env.add_template_owned("chat", strip_generation(&source))?;
        Ok(Self { env, bos, stop })
    }

    fn render(&self, messages: &Value, tools: &Value, reasoning: bool) -> anyhow::Result<String> {
        let tools = tools.as_array().filter(|t| !t.is_empty());
        Ok(self.env.get_template("chat")?.render(context! {
            messages => messages,
            tools => tools,
            reasoning => reasoning,
            enable_thinking => reasoning,
            add_generation_prompt => true,
            bos_token => self.bos,
        })?)
    }
}

/// The template without Hugging Face's `{% generation %}` / `{% endgeneration %}`
/// tags (Qwen4's), which only mark the training loss and which minijinja lacks.
fn strip_generation(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(i) = rest.find("{%") {
        let Some(j) = rest[i..].find("%}") else { break };
        let tag = &rest[i + 2..i + j];
        let word = tag.trim_matches(|c: char| c == '-' || c.is_whitespace());
        out.push_str(&rest[..i]);
        if word != "generation" && word != "endgeneration" {
            out.push_str(&rest[i..i + j + 2]);
        }
        rest = &rest[i + j + 2..];
    }
    out.push_str(rest);
    out
}

/// Python's `dict(value, **kwargs)`: `value` a mapping or a sequence of `(key, value)`
/// pairs. The template builds its tool-result lookup from pairs, which minijinja's own
/// `dict` does not take.
fn dict(
    value: Option<minijinja::Value>,
    kwargs: minijinja::value::Kwargs,
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    let mut out: Vec<(minijinja::Value, minijinja::Value)> = Vec::new();
    let mut put =
        |k: minijinja::Value, v: minijinja::Value| match out.iter_mut().find(|(o, _)| *o == k) {
            Some(slot) => slot.1 = v,
            None => out.push((k, v)),
        };
    if let Some(value) = value.filter(|v| !v.is_none() && !v.is_undefined()) {
        let is_map = value.kind() == minijinja::value::ValueKind::Map;
        for item in value.try_iter()? {
            if is_map {
                let v = value.get_item(&item)?;
                put(item, v);
            } else {
                let k = item.get_item_by_index(0)?;
                let v = item.get_item_by_index(1)?;
                put(k, v);
            }
        }
    }
    for k in kwargs.args() {
        put(
            minijinja::Value::from(k),
            kwargs.get::<minijinja::Value>(k)?,
        );
    }
    kwargs.assert_all_used()?;
    Ok(out.into_iter().collect())
}

/// `tojson` as Hugging Face renders it: Python's `json.dumps`, whose separators are
/// `", "` and `": "`, with non-ASCII kept (the template always passes
/// `ensure_ascii=False`). minijinja's own is compact and escapes HTML characters.
fn tojson(
    value: minijinja::Value,
    kwargs: minijinja::value::Kwargs,
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    let _: Option<minijinja::Value> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    let v = serde_json::to_value(&value)
        .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    let mut out = String::new();
    dump(&v, &mut out);
    Ok(minijinja::Value::from_safe_string(out))
}

fn dump(v: &Value, out: &mut String) {
    match v {
        Value::Array(items) => {
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, x)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                dump(x, out);
            }
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// Room kept for the reply when a request sets no limit: what the context grows to
/// hold, and what compaction leaves free.
const REPLY_ROOM: usize = 16_384;

/// Conversations at least this long are set aside for short unrelated requests.
const KEEP_ASIDE: usize = 4096;
/// The fewest cache rows a set-aside conversation keeps; see [`Worker::switch`].
const SAVE_ROWS: usize = 16_384;
/// The shortest system prompt worth keeping the state after.
const MIN_HEAD: usize = 1024;

struct Worker<E: ServeEngine> {
    /// None only while it is being replaced by a larger one.
    engine: Option<E>,
    dialect: &'static Dialect,
    g: &'static Gguf,
    /// The context the caches may grow to.
    max: usize,
    /// The vision tower's folder when it loaded, for a grown engine to load it again.
    vision: Option<std::path::PathBuf>,
    tok: Arc<HfTokenizer>,
    template: Template,
    /// The tokens the engine's cache holds, in order.
    cached: Vec<u32>,
    /// Where the last compaction cut its conversation, reused while it still fits so
    /// the compacted prompt keeps its start and the cache stays valid.
    cut: std::cell::Cell<Option<usize>>,
    /// A longer conversation set aside while short unrelated requests (a client's
    /// titles, summaries or subagents) run: its tokens and the state they overwrite.
    saved: Option<(Vec<u32>, E::Snapshot)>,
    /// The state after the last long system prompt (with its tools), read once and
    /// put back for the next conversation that starts with it: a client's new
    /// sessions, and prompts whose compaction moved.
    head: Option<(Vec<u32>, E::Snapshot)>,
    /// The request's tools, whose parameter types the parser reads.
    types: Value,
}

impl<E: ServeEngine> Worker<E> {
    fn run(&mut self, job: Job) {
        // A client that left while this waited in the queue: nothing to do.
        if job.events.is_closed() {
            eprintln!("skipped a request whose client left");
            return;
        }
        self.types = job.tools.clone();
        let events = job.events.clone();
        let send = |e: Result<ChatEvent>| events.unbounded_send(e).is_ok();
        let gone = || events.is_closed();
        let prompt = match self.prompt(&job) {
            Ok(p) => p,
            Err(e) => {
                let _ = job.started.send(Err(e));
                return;
            }
        };
        let room = self.reply_room(&job);
        let head = self.head_len(&job, &prompt);
        if let Err(e) = self.embed_images(&job) {
            let _ = job.started.send(Err(e));
            return;
        }
        let _ = job.started.send(Ok(()));
        // With room for a full reply even when this request asks for less: growing
        // empties the cache, and the next turn of a conversation is longer still.
        if let Err(e) = self.grow(prompt.len() + room.max(REPLY_ROOM)) {
            send(Err(e));
            return;
        }
        if let Err(e) = self.switch(&prompt, room) {
            // Only the set-aside conversation is lost; this request runs from scratch.
            eprintln!("keeping the conversation aside failed: {e}");
            self.saved = None;
        }
        let think_cap = job.think_cap.filter(|_| job.reasoning);
        match self.generate(
            &prompt,
            head,
            job.reasoning,
            think_cap,
            job.max_tokens,
            &job.sampling,
            &send,
            &gone,
        ) {
            Ok((reason, completion, reused)) => {
                send(Ok(ChatEvent::Finish { index: 0, reason }));
                send(Ok(ChatEvent::Usage(ChatUsage {
                    prompt_tokens: count(prompt.len()),
                    completion_tokens: count(completion),
                    cached_prompt_tokens: count(reused),
                    ..ChatUsage::default()
                })));
            }
            Err(e) => {
                // The cache may hold part of a step; start the next request afresh.
                self.cached.clear();
                eprintln!("request failed: {e}");
                send(Err(e));
            }
        }
        // A conversation set aside is only whole while nothing ran past its snapshot.
        if self
            .saved
            .as_ref()
            .is_some_and(|(_, snap)| self.cached.len() > snap.rows())
        {
            eprintln!("a request outgrew the conversation set aside; it is dropped");
            self.saved = None;
        }
    }

    fn encode(&self, messages: &Value, job: &Job) -> Result<Vec<u32>> {
        let text = self
            .template
            .render(messages, &job.tools, job.reasoning)
            .map_err(|e| Error::InvalidRequest(format!("rendering the chat template: {e:#}")))?;
        let ids = self
            .tok
            .inner()
            .encode(text, false)
            .map_err(|e| Error::Inference(format!("tokenizing the prompt: {e}")))?
            .get_ids()
            .to_vec();
        self.expand_images(messages, job, ids)
    }

    /// Each image placeholder of the rendered prompt (the template's `<|image_pad|>`,
    /// one per image part of `messages`, in order) as the image's rows.
    fn expand_images(&self, messages: &Value, job: &Job, ids: Vec<u32>) -> Result<Vec<u32>> {
        if job.images.is_empty() {
            return Ok(ids);
        }
        let order: Vec<usize> = messages
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| m["content"].as_array())
            .flatten()
            .filter_map(|p| p["teeny_image"].as_u64())
            .map(|i| i as usize)
            .collect();
        let pad = self
            .tok
            .inner()
            .token_to_id("<|image_pad|>")
            .ok_or_else(|| {
                Error::InvalidRequest("this model's template has no image placeholder".into())
            })?;
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| Error::Inference("the engine is reloading".into()))?;
        let mut out = Vec::with_capacity(ids.len());
        let mut next = order.iter();
        for id in ids {
            if id != pad {
                out.push(id);
                continue;
            }
            let i = *next.next().ok_or_else(|| {
                Error::InvalidRequest("the prompt has more image placeholders than images".into())
            })?;
            let (image, rows) = engine
                .image_tokens(&job.images[i])
                .map_err(|e| Error::InvalidRequest(format!("reading image {i}: {e:#}")))?;
            out.extend(std::iter::repeat_n(image, rows));
        }
        if next.next().is_some() {
            return Err(Error::InvalidRequest(
                "an image's placeholder is missing from the rendered prompt".into(),
            ));
        }
        Ok(out)
    }

    /// Embeds every image of `job` whose rows are not ready.
    fn embed_images(&mut self, job: &Job) -> Result<()> {
        for bytes in &job.images {
            let e = self.engine();
            let ran = e
                .image_tokens(bytes)
                .and_then(|(id, _)| e.embed_image(id, bytes));
            ran.map_err(|e| Error::Inference(format!("embedding an image: {e:#}")))?;
        }
        Ok(())
    }

    /// How many of the prompt's tokens are its system messages and tools: the length
    /// it shares with the system messages rendered alone.
    fn head_len(&self, job: &Job, prompt: &[u32]) -> usize {
        let Some(all) = job.messages.as_array() else {
            return 0;
        };
        let system: Vec<Value> = all
            .iter()
            .take_while(|m| m["role"] == "system")
            .cloned()
            .collect();
        let Ok(ids) = self.encode(&Value::Array(system), job) else {
            return 0;
        };
        // A token or two back, where the tokenizer may join the end with what follows.
        let same = prompt.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        same.saturating_sub(2)
    }

    /// The reply's room: the request's limit, or REPLY_ROOM.
    fn reply_room(&self, job: &Job) -> usize {
        job.max_tokens
            .map_or(REPLY_ROOM, |m| m as usize)
            .min(self.max / 4)
    }

    /// The prompt's tokens. A conversation too long for the largest context is
    /// compacted: its oldest turns are dropped, a system note saying so, until it fits
    /// with room for the reply.
    fn prompt(&self, job: &Job) -> Result<Vec<u32>> {
        let ids = self.encode(&job.messages, job)?;
        let budget = self.max - self.reply_room(job);
        if ids.len() <= budget {
            return Ok(ids);
        }
        let too_long = |n: usize| {
            Error::InvalidRequest(format!(
                "the prompt is {n} tokens even compacted, and the context holds {budget} \
                 with room for the reply"
            ))
        };
        let Some(all) = job.messages.as_array() else {
            return Err(too_long(ids.len()));
        };
        let first = all
            .iter()
            .position(|m| m["role"] != "system")
            .unwrap_or(all.len());
        // Cuts go before a user or an assistant message, so tool results stay with the
        // calls before them; the last message always stays. An agent's long task is
        // one user message and many calls, so cuts fall inside turns too.
        let cuts: Vec<usize> = (first + 1..all.len())
            .filter(|&i| matches!(all[i]["role"].as_str(), Some("user" | "assistant")))
            .collect();
        let compacted = |cut: usize| -> Result<Vec<u32>> {
            let mut kept: Vec<Value> = all[..first].to_vec();
            // The user message the kept part answers (an agent's task) stays too.
            let task = (first..cut).rev().find(|&i| all[i]["role"] == "user");
            let dropped = cut - first - usize::from(task.is_some());
            let note = format!(
                "[{dropped} earlier messages of this conversation were dropped to fit the context.]"
            );
            match kept.last_mut().and_then(|m| m.get_mut("content")) {
                Some(Value::String(text)) => {
                    text.push_str("\n\n");
                    text.push_str(&note);
                }
                _ => kept.push(json!({ "role": "system", "content": note })),
            }
            if let Some(t) = task.filter(|_| all[cut]["role"] != "user") {
                kept.push(all[t].clone());
            }
            kept.extend_from_slice(&all[cut..]);
            self.encode(&Value::Array(kept), job)
        };
        // The earliest cut that fits `target`, searched by halves since each try
        // renders and tokenizes the whole conversation.
        let earliest = |target: usize| -> Result<Option<(usize, Vec<u32>)>> {
            let Some(&last) = cuts.last() else {
                return Ok(None);
            };
            let shortest = compacted(last)?;
            if shortest.len() > target {
                return Ok(None);
            }
            let (mut lo, mut hi, mut best) = (0, cuts.len() - 1, shortest);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let ids = compacted(cuts[mid])?;
                if ids.len() <= target {
                    best = ids;
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            Ok(Some((cuts[hi], best)))
        };
        // The previous cut, while the conversation still fits after it: moving the cut
        // every turn changes the prompt's start and costs a full re-read.
        if let Some(prev) = self.cut.get().filter(|c| cuts.contains(c)) {
            let ids = compacted(prev)?;
            if ids.len() <= budget {
                return Ok(ids);
            }
        }
        // Compacted to half the budget where it can be, not just under it: the same
        // messages then stay dropped for the next requests, whose prompts keep the
        // cached prefix, until the conversation fills the other half.
        let found = match earliest(budget / 2)? {
            Some(f) => Some(f),
            None => earliest(budget)?,
        };
        let Some((cut, best)) = found else {
            let shortest = match cuts.last() {
                Some(&last) => compacted(last)?.len(),
                None => ids.len(),
            };
            return Err(too_long(shortest));
        };
        self.cut.set(Some(cut));
        eprintln!(
            "compacted a {}-token conversation to {} tokens, dropping messages {first}..{cut}",
            ids.len(),
            best.len(),
        );
        Ok(best)
    }

    /// See [`switch`].
    fn switch(&mut self, prompt: &[u32], room: usize) -> Result<()> {
        let engine = self
            .engine
            .as_mut()
            .expect("the engine is only None while grow replaces it");
        switch(engine, &mut self.cached, &mut self.saved, prompt, room)
            .map_err(|e| Error::Inference(format!("{e:#}")))
    }

    fn engine(&mut self) -> &mut E {
        self.engine
            .as_mut()
            .expect("the engine is only None while grow replaces it")
    }

    /// Loads the vision tower onto a reloaded engine, as the first one had it.
    fn load_vision(&mut self, e: &mut E) {
        if let Some(dir) = &self.vision
            && let Err(err) = e.load_vision(dir)
        {
            eprintln!("no vision after growing: loading the vision tower failed: {err:#}");
            self.vision = None;
        }
    }

    /// Makes the context hold at least `need` positions (up to `max`), reloading the
    /// engine with larger caches. The cached conversation goes over in a snapshot, so a
    /// long one is not read again (a 128k one took 30 s); without one it is gone.
    fn grow(&mut self, need: usize) -> Result<()> {
        let now = self.engine().context();
        if need <= now || now >= self.max {
            return Ok(());
        }
        let ctx = need.next_power_of_two().max(2 * now).min(self.max);
        eprintln!("growing the context from {now} to {ctx}");
        let carried = if self.cached.is_empty() || !E::snapshots_carry_over() {
            None
        } else {
            let n = self.cached.len();
            match self.engine().save(n) {
                Ok(snap) => Some(snap),
                Err(e) => {
                    eprintln!("growing reads the conversation again: saving it failed: {e:#}");
                    None
                }
            }
        };
        // The old caches go first: both rarely fit together.
        self.engine = None;
        self.saved = None;
        self.head = None;
        match E::load(self.g, ctx) {
            Ok(mut e) => {
                match carried.map(|snap| e.restore(&snap)) {
                    Some(Ok(())) => eprintln!("carried {} tokens over", self.cached.len()),
                    Some(Err(err)) => {
                        eprintln!("growing reads the conversation again: {err:#}");
                        self.cached.clear();
                        e.reset().map_err(|r| Error::Inference(format!("{r:#}")))?;
                    }
                    None => self.cached.clear(),
                }
                self.load_vision(&mut e);
                self.engine = Some(e);
                Ok(())
            }
            Err(e) => {
                self.cached.clear();
                // Back to the size that loaded before, so later requests still run.
                let mut back = E::load(self.g, now).map_err(|b| {
                    Error::Inference(format!(
                        "growing the context to {ctx}: {e:#}; reloading at {now}: {b:#}"
                    ))
                })?;
                self.load_vision(&mut back);
                self.engine = Some(back);
                Err(Error::Inference(format!(
                    "growing the context to {ctx}: {e:#}"
                )))
            }
        }
    }

    /// Streams the reply to `prompt`; returns why it stopped, how many tokens it
    /// generated and how many prompt tokens came from the cache.
    fn generate(
        &mut self,
        prompt: &[u32],
        head: usize,
        reasoning: bool,
        think_cap: Option<usize>,
        max_tokens: Option<u32>,
        sampling: &Params,
        send: &dyn Fn(Result<ChatEvent>) -> bool,
        gone: &dyn Fn() -> bool,
    ) -> Result<(ChatFinishReason, usize, usize)> {
        let mut sampler = Sampler::new(sampling.clone());
        let fail = |e: anyhow::Error| Error::Inference(format!("{e:#}"));
        // Reuse the cache when the prompt extends it by at least one token (the engine
        // needs a new token to produce logits from).
        let reused = if prompt.len() > self.cached.len() && prompt.starts_with(&self.cached) {
            self.cached.len()
        } else {
            if !self.cached.is_empty() {
                let same = prompt
                    .iter()
                    .zip(&self.cached)
                    .take_while(|(a, b)| a == b)
                    .count();
                eprintln!(
                    "the cache missed: the prompt ({} tokens) shares {same} of {} cached tokens",
                    prompt.len(),
                    self.cached.len()
                );
            }
            self.engine().reset().map_err(fail)?;
            self.cached.clear();
            match self.head.take() {
                Some((tokens, snap))
                    if prompt.len() > tokens.len() && prompt.starts_with(&tokens) =>
                {
                    let restored = self.engine().restore(&snap);
                    self.head = Some((tokens.clone(), snap));
                    restored.map_err(fail)?;
                    eprintln!("put back the {}-token system prompt", tokens.len());
                    self.cached = tokens;
                    self.cached.len()
                }
                other => {
                    self.head = other;
                    0
                }
            }
        };
        // The prompt in pieces, stopping when the client leaves (closes the stream or
        // presses stop). What was read stays cached, so a retry continues from there.
        let piece = self.engine().piece();
        let mut logits = Vec::new();
        // A new system prompt is read up to its end first, and the state there kept.
        let keep_head = head >= MIN_HEAD
            && head < prompt.len()
            && reused < head
            && self
                .head
                .as_ref()
                .is_none_or(|(t, _)| !prompt.starts_with(t));
        let parts = if keep_head {
            prompt[reused..head]
                .chunks(piece)
                .chain(prompt[head..].chunks(piece))
        } else {
            prompt[reused..]
                .chunks(piece)
                .chain(prompt[..0].chunks(piece))
        };
        let mut parts = parts.peekable();
        while let Some(part) = parts.next() {
            if keep_head && self.cached.len() == head {
                let snap = self.engine().save(head).map_err(fail)?;
                self.head = Some((self.cached.clone(), snap));
            }
            if gone() {
                eprintln!(
                    "stopped reading a prompt at {} of {} tokens: the client left",
                    self.cached.len(),
                    prompt.len()
                );
                return Ok((ChatFinishReason::Stop, 0, reused));
            }
            // Only the last piece's logits are read; the others leave the GPUs running.
            if parts.peek().is_some() {
                self.engine().feed(part).map_err(fail)?;
            } else {
                logits = self.engine().forward(part).map_err(fail)?;
            }
            self.cached.extend_from_slice(part);
        }

        let room = self.max - self.cached.len();
        let limit = max_tokens.map_or(room, |m| (m as usize).min(room));
        let mut parser = Parser::new(reasoning, self.dialect.tools, &self.types);
        let mut out: Vec<u32> = Vec::new();
        // What closes the reasoning when it reaches think_cap, as the model writes it.
        let close: Vec<u32> = match think_cap {
            Some(_) => self
                .tok
                .inner()
                .encode(format!("\n{THINK_END}\n\n"), false)
                .map_err(|e| Error::Inference(format!("tokenizing {THINK_END}: {e}")))?
                .get_ids()
                .to_vec(),
            None => Vec::new(),
        };
        // Drafts the last verify read and found right, each with the pick after it,
        // while the reply still has to take them.
        let mut queued: std::collections::VecDeque<(u32, u32)> = Default::default();
        // The pick a verify made already, in place of the logits'.
        let mut picked: Option<u32> = None;
        let reason = loop {
            let next = picked.take().unwrap_or_else(|| sampler.pick(&logits, &out));
            let stopped = self.template.stop.contains(&next);
            if !stopped {
                out.push(next);
            }
            let text = self
                .tok
                .inner()
                .decode(&out, false)
                .map_err(|e| Error::Inference(format!("decoding: {e}")))?;
            let sep = self.dialect.message_sep;
            let ended = stopped || sep.is_some_and(|m| text.contains(m));
            let done = ended || out.len() >= limit;
            let text = match sep {
                Some(m) => text.split(m).next().unwrap_or_default(),
                None => &text,
            };
            // Also while nothing is streamed (a tool call still being parsed).
            let mut gone = gone();
            for delta in parser.feed(text, done) {
                if !send(Ok(ChatEvent::Delta { index: 0, delta })) {
                    gone = true;
                    break;
                }
            }
            if done || gone {
                break if parser.calls > 0 {
                    ChatFinishReason::ToolCalls
                } else if ended || gone {
                    ChatFinishReason::Stop
                } else {
                    ChatFinishReason::Length
                };
            }
            let mut feed = vec![next];
            if think_cap.is_some_and(|cap| parser.thinking() && out.len() >= cap) {
                // Thought long enough: the reasoning is closed for the model, which
                // then answers; the parser sees the close in the next decode.
                feed.extend_from_slice(&close);
                out.extend_from_slice(&close);
            }
            if let Some(&(d, after)) = queued.front() {
                if feed == [d] {
                    // Read already, by the verify.
                    queued.pop_front();
                    self.cached.push(d);
                    picked = Some(after);
                    continue;
                }
                self.engine().rollback(queued.len()).map_err(fail)?;
                queued.clear();
            }
            self.cached.extend_from_slice(&feed);
            let room = self.engine().context().saturating_sub(self.cached.len());
            // A sampled reply drafts only when it can see the verify's logits.
            let drafts = if feed.len() == 1
                && room > 0
                && (sampler.is_greedy() || self.engine().can_verify_logits())
            {
                self.engine().draft(next, room).map_err(fail)?
            } else {
                Vec::new()
            };
            if !drafts.is_empty() {
                // A draft is right exactly when the model picks it: greedily, or by the
                // sample drawn at its position, which keeps a sampled reply's
                // distribution exactly that of decoding one token at a time.
                let mut tokens = vec![next];
                tokens.extend_from_slice(&drafts);
                let picks = if sampler.is_greedy() {
                    self.engine().verify(&tokens).map_err(fail)?
                } else {
                    let rows = self.engine().verify_logits(&tokens).map_err(fail)?;
                    sampled_picks(&mut sampler, &rows, &drafts, &out)
                };
                let right = drafts
                    .iter()
                    .zip(&picks)
                    .take_while(|(d, p)| d == p)
                    .count();
                if right < drafts.len() {
                    self.engine().rollback(drafts.len() - right).map_err(fail)?;
                }
                queued.extend((0..right).map(|i| (drafts[i], picks[i + 1])));
                picked = Some(picks[0]);
            } else if self.cached.len() > self.engine().context() {
                // Out of room mid-reply: a larger context, which reads the
                // conversation so far again.
                let cached = std::mem::take(&mut self.cached);
                self.grow(cached.len() + REPLY_ROOM)?;
                logits = self.engine().forward(&cached).map_err(fail)?;
                self.cached = cached;
            } else {
                logits = self.engine().forward(&feed).map_err(fail)?;
            }
        };
        if !queued.is_empty() {
            // The reply ended before its last drafts: the engine holds no more than
            // `cached`.
            self.engine().rollback(queued.len()).map_err(fail)?;
        }
        Ok((reason, out.len(), reused))
    }
}

use self::sample::argmax;

/// The picks after a verify's tokens (the next token and `drafts`), sampled from
/// `rows` in order until one differs from its draft: the picks after a wrong draft
/// would follow a token the reply doesn't take. `history` holds the reply so far, the
/// next token included.
fn sampled_picks(
    sampler: &mut Sampler,
    rows: &[Vec<f32>],
    drafts: &[u32],
    history: &[u32],
) -> Vec<u32> {
    let mut seen = history.to_vec();
    let mut picks = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let pick = sampler.pick(row, &seen);
        picks.push(pick);
        match drafts.get(i) {
            Some(&d) if d == pick => seen.push(d),
            _ => break,
        }
    }
    picks
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Think,
    Answer,
    Tools,
}

/// Splits the reply's text, as it grows, into reasoning, content and tool calls.
struct Parser {
    format: ToolFormat,
    /// Per tool, its parameters' JSON types (Qwen's calls give every value as text).
    types: std::collections::HashMap<String, serde_json::Map<String, Value>>,
    phase: Phase,
    /// How much of the text has been handed out (or deliberately skipped).
    seen: usize,
    /// Whether the answer has started; leading blank lines after `</think>` are dropped.
    answering: bool,
    calls: u32,
}

impl Parser {
    fn new(reasoning: bool, format: ToolFormat, tools: &Value) -> Self {
        let types = tools
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|t| {
                let f = &t["function"];
                Some((
                    f["name"].as_str()?.to_owned(),
                    f["parameters"]["properties"].as_object()?.clone(),
                ))
            })
            .collect();
        Self {
            format,
            types,
            phase: if reasoning {
                Phase::Think
            } else {
                Phase::Answer
            },
            seen: 0,
            answering: false,
            calls: 0,
        }
    }

    /// Whether the reply is still in its reasoning.
    fn thinking(&self) -> bool {
        self.phase == Phase::Think
    }

    /// The deltas `text` (the whole reply so far) adds; `done` when it is complete.
    fn feed(&mut self, text: &str, done: bool) -> Vec<Delta> {
        // A token that ends inside a UTF-8 sequence decodes to U+FFFD until the rest
        // arrives.
        let text = if done {
            text
        } else {
            text.trim_end_matches('\u{FFFD}')
        };
        let mut deltas = Vec::new();
        while self.seen < text.len() {
            let rest = &text[self.seen..];
            match self.phase {
                Phase::Think => {
                    if let Some(i) = rest.find(THINK_END) {
                        push(&mut deltas, &rest[..i], true);
                        self.seen += i + THINK_END.len();
                        self.phase = Phase::Answer;
                        continue;
                    }
                    let keep = if done { 0 } else { partial(rest, THINK_END) };
                    push(&mut deltas, &rest[..rest.len() - keep], true);
                    self.seen += rest.len() - keep;
                    break;
                }
                Phase::Answer => {
                    if !self.answering {
                        let trimmed = rest.trim_start();
                        self.seen += rest.len() - trimmed.len();
                        if trimmed.is_empty() {
                            break;
                        }
                        self.answering = true;
                        continue;
                    }
                    let start = self.format.start();
                    if let Some(i) = rest.find(start) {
                        push(&mut deltas, rest[..i].trim_end(), false);
                        self.seen += i + start.len();
                        self.phase = Phase::Tools;
                        continue;
                    }
                    // Held back: what may start the tool-call tag, and trailing
                    // whitespace, which is dropped if that tag follows.
                    let end = if done {
                        rest.len()
                    } else {
                        let tail = rest.len() - partial(rest, start);
                        rest[..tail].trim_end().len()
                    };
                    push(&mut deltas, &rest[..end], false);
                    self.seen += end;
                    break;
                }
                Phase::Tools => {
                    let end = self.format.end().and_then(|e| rest.find(e));
                    if end.is_none() && !done {
                        break;
                    }
                    let block = &rest[..end.unwrap_or(rest.len())];
                    let calls = match self.format {
                        ToolFormat::Gcml => parse_calls(block),
                        ToolFormat::QwenXml => parse_qwen_calls(block, &self.types),
                    };
                    for (name, args) in calls {
                        deltas.push(Delta {
                            tool_calls: vec![ToolCallDelta {
                                index: self.calls,
                                id: Some(format!("call_{}", call_id())),
                                name: Some(name),
                                kind: Some(ToolCallKind::Function),
                                input: args.to_string(),
                            }],
                            ..Delta::default()
                        });
                        self.calls += 1;
                    }
                    // Anything after the block is not part of the reply's layout.
                    self.seen = text.len();
                    break;
                }
            }
        }
        deltas
    }
}

fn push(deltas: &mut Vec<Delta>, s: &str, reasoning: bool) {
    if s.is_empty() {
        return;
    }
    deltas.push(if reasoning {
        Delta {
            reasoning: Some(s.to_owned()),
            ..Delta::default()
        }
    } else {
        Delta {
            content: Some(s.to_owned()),
            ..Delta::default()
        }
    });
}

/// The length of the longest proper prefix of `tag` that `s` ends with.
fn partial(s: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .filter(|&k| tag.is_char_boundary(k))
        .find(|&k| s.ends_with(&tag[..k]))
        .unwrap_or(0)
}

/// A unique-enough suffix for a tool call's id.
fn call_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!(
        "{:x}{:x}",
        nanos & 0xffff_ffff,
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

/// The calls in a `<｜GCML｜tool_calls>` block: each
/// `<｜GCML｜invoke name="…">` holds `<｜GCML｜parameter name="…" string="…">` values,
/// raw text when `string="true"`, JSON otherwise.
fn parse_calls(block: &str) -> Vec<(String, Value)> {
    const INVOKE: &str = "<｜GCML｜invoke name=\"";
    const INVOKE_END: &str = "</｜GCML｜invoke>";
    const PARAM: &str = "<｜GCML｜parameter name=\"";
    const PARAM_END: &str = "</｜GCML｜parameter>";
    let mut calls = Vec::new();
    let mut rest = block;
    while let Some(start) = rest.find(INVOKE) {
        rest = &rest[start + INVOKE.len()..];
        let Some(q) = rest.find("\">") else { break };
        let name = rest[..q].to_owned();
        rest = &rest[q + 2..];
        let body_end = rest.find(INVOKE_END).unwrap_or(rest.len());
        let mut body = &rest[..body_end];
        rest = &rest[(body_end + INVOKE_END.len()).min(rest.len())..];
        let mut args = serde_json::Map::new();
        while let Some(p) = body.find(PARAM) {
            body = &body[p + PARAM.len()..];
            let Some(q) = body.find('"') else { break };
            let key = body[..q].to_owned();
            let Some(open) = body.find('>') else { break };
            let is_string = body[q..open].contains("string=\"true\"");
            body = &body[open + 1..];
            let end = body.find(PARAM_END).unwrap_or(body.len());
            let raw = &body[..end];
            body = &body[(end + PARAM_END.len()).min(body.len())..];
            let value = if is_string {
                Value::String(raw.to_owned())
            } else {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
            };
            args.insert(key, value);
        }
        calls.push((name, Value::Object(args)));
    }
    calls
}

/// The calls of a Qwen reply from its first `<tool_call>` on (that tag taken off):
/// `<function=NAME>` elements of `<parameter=KEY>\nVALUE\n</parameter>`. A value is
/// JSON where the tool declares a parameter of another type than string and it
/// parses, else text.
fn parse_qwen_calls(
    block: &str,
    types: &std::collections::HashMap<String, serde_json::Map<String, Value>>,
) -> Vec<(String, Value)> {
    const FUNCTION: &str = "<function=";
    const FUNCTION_END: &str = "</function>";
    const PARAM: &str = "<parameter=";
    const PARAM_END: &str = "</parameter>";
    let mut calls = Vec::new();
    let mut rest = block;
    while let Some(start) = rest.find(FUNCTION) {
        rest = &rest[start + FUNCTION.len()..];
        let Some(q) = rest.find('>') else { break };
        let name = rest[..q].trim().to_owned();
        rest = &rest[q + 1..];
        let body_end = rest.find(FUNCTION_END).unwrap_or(rest.len());
        let mut body = &rest[..body_end];
        rest = &rest[(body_end + FUNCTION_END.len()).min(rest.len())..];
        let props = types.get(&name);
        let mut args = serde_json::Map::new();
        while let Some(p) = body.find(PARAM) {
            body = &body[p + PARAM.len()..];
            let Some(q) = body.find('>') else { break };
            let key = body[..q].trim().to_owned();
            body = &body[q + 1..];
            let end = body.find(PARAM_END).unwrap_or(body.len());
            // The template writes a newline after the tag and before the close.
            let raw = body[..end].strip_prefix('\n').unwrap_or(&body[..end]);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            body = &body[(end + PARAM_END.len()).min(body.len())..];
            let declared = props
                .and_then(|p| p.get(&key))
                .and_then(|p| p["type"].as_str());
            let value = match declared {
                Some(t) if t != "string" => {
                    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
                }
                _ => Value::String(raw.to_owned()),
            };
            args.insert(key, value);
        }
        calls.push((name, Value::Object(args)));
    }
    calls
}

/// The engine a single-sequence server starts with: caches for the whole `context`
/// when they fit beside the weights, since growing later reloads the engine and reads
/// the conversation again (seconds, mid-request); else caches for
/// [`DEFAULT_CONTEXT`], which grow with the conversation.
fn load_start<E>(context: usize, load: impl Fn(usize) -> anyhow::Result<E>) -> anyhow::Result<E> {
    let first = (DEFAULT_CONTEXT as usize).min(context);
    if context <= first {
        return load(context);
    }
    match load(context) {
        Ok(e) => Ok(e),
        Err(e) => {
            eprintln!("caches for {context} positions do not fit ({e:#}); starting at {first}");
            load(first)
        }
    }
}

/// Before a request whose prompt does not continue the cached conversation: puts
/// back the conversation set aside when the prompt continues that one, or sets the
/// cached one aside when it is long and the request (`room` for its reply) short.
/// `cached` stays the tokens `engine` holds.
fn switch<E: ServeEngine>(
    engine: &mut E,
    cached: &mut Vec<u32>,
    saved: &mut Option<(Vec<u32>, E::Snapshot)>,
    prompt: &[u32],
    room: usize,
) -> anyhow::Result<()> {
    let extends = |t: &[u32]| prompt.len() > t.len() && prompt.starts_with(t);
    if extends(cached) {
        return Ok(());
    }
    if let Some((tokens, snap)) = saved.take() {
        if extends(&tokens) {
            engine.restore(&snap)?;
            eprintln!("restored the {}-token conversation", tokens.len());
            *cached = tokens;
            return Ok(());
        }
        // Another short request: it may run where the last one did.
        if prompt.len() + room <= snap.rows() {
            *saved = Some((tokens, snap));
        }
        return Ok(());
    }
    let need = prompt.len() + room;
    // Only for requests well short of it: a long one may be a new conversation.
    if cached.len() >= KEEP_ASIDE && 2 * need <= cached.len() {
        // At least SAVE_ROWS, so that a few side requests of varying sizes in a row
        // (a title, then a subagent) all fit under one snapshot.
        let rows = need.max(SAVE_ROWS).min(cached.len());
        let snap = engine.save(rows)?;
        // The request runs from the start, over the rows the snapshot keeps. Without
        // this the engine would still hold the conversation while `cached` is empty,
        // and the request would read on after it, past the context when it is long.
        engine.reset()?;
        eprintln!(
            "set the {}-token conversation aside for a {}-token request",
            cached.len(),
            prompt.len()
        );
        *saved = Some((std::mem::take(cached), snap));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Holds token ids in place of caches, so tests can see what a request reads after.
    #[derive(Default)]
    struct FakeEngine {
        held: Vec<u32>,
    }

    struct FakeSnap {
        rows: usize,
        held: Vec<u32>,
    }

    impl Snap for FakeSnap {
        fn rows(&self) -> usize {
            self.rows
        }
    }

    impl ServeEngine for FakeEngine {
        type Snapshot = FakeSnap;
        fn load(_: &'static Gguf, _: usize) -> anyhow::Result<Self> {
            anyhow::bail!("a fake engine loads nothing")
        }
        fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
            anyhow::ensure!(
                self.held.len() + tokens.len() <= self.context(),
                "past the context"
            );
            self.held.extend_from_slice(tokens);
            Ok(Vec::new())
        }
        fn reset(&mut self) -> anyhow::Result<()> {
            self.held.clear();
            Ok(())
        }
        fn context(&self) -> usize {
            65_536
        }
        fn piece(&self) -> usize {
            512
        }
        fn save(&self, n: usize) -> anyhow::Result<FakeSnap> {
            Ok(FakeSnap {
                rows: n,
                held: self.held.clone(),
            })
        }
        fn restore(&mut self, snap: &FakeSnap) -> anyhow::Result<()> {
            self.held.clone_from(&snap.held);
            Ok(())
        }
    }

    #[test]
    fn the_engine_starts_with_the_whole_context_when_it_fits() {
        let fits = |limit: usize| {
            move |ctx: usize| -> anyhow::Result<usize> {
                anyhow::ensure!(ctx <= limit, "out of memory");
                Ok(ctx)
            }
        };
        assert_eq!(load_start(65_536, fits(usize::MAX)).unwrap(), 65_536);
        assert_eq!(
            load_start(65_536, fits(40_000)).unwrap(),
            DEFAULT_CONTEXT as usize
        );
        assert_eq!(load_start(8_192, fits(usize::MAX)).unwrap(), 8_192);
        assert!(load_start(65_536, fits(1_000)).is_err());
    }

    #[test]
    fn a_short_request_after_a_long_conversation_runs_from_the_start_and_puts_it_back() {
        let conversation: Vec<u32> = (0..61_637).collect();
        let mut engine = FakeEngine::default();
        engine.forward(&conversation).unwrap();
        let (mut cached, mut saved) = (conversation.clone(), None);
        let side: Vec<u32> = (1_000_000..1_005_707).collect();
        switch(&mut engine, &mut cached, &mut saved, &side, 256).unwrap();
        assert!(saved.is_some(), "the long conversation is set aside");
        assert_eq!(engine.held, cached, "the engine holds what `cached` says");
        // The request then reads its whole prompt after the cached tokens.
        engine.forward(&side[cached.len()..]).unwrap();
        cached = side.clone();
        let mut next = conversation.clone();
        next.push(7);
        switch(&mut engine, &mut cached, &mut saved, &next, 256).unwrap();
        assert_eq!(cached, conversation);
        assert_eq!(engine.held, conversation, "the conversation is put back");
    }

    #[test]
    fn base64_decodes_standard_and_url_safe_with_or_without_padding() {
        assert_eq!(base64_decode("aGVsbG8=").as_deref(), Some(&b"hello"[..]));
        assert_eq!(base64_decode("aGVsbG8").as_deref(), Some(&b"hello"[..]));
        assert_eq!(base64_decode("+/8=").as_deref(), Some(&[0xfb, 0xff][..]));
        assert_eq!(base64_decode("-_8").as_deref(), Some(&[0xfb, 0xff][..]));
        assert_eq!(base64_decode("aGVs\nbG8="), Some(b"hello".to_vec()));
        assert_eq!(base64_decode("aGV*bG8="), None);
    }

    #[test]
    fn only_base64_data_urls_are_read() {
        assert_eq!(
            image_bytes("data:image/png;base64,aGVsbG8=").unwrap(),
            b"hello"
        );
        assert!(image_bytes("https://example.com/a.png").is_err());
        assert!(image_bytes("data:image/png,hello").is_err());
    }

    fn run(chunks: &[&str], reasoning: bool) -> (String, String, Vec<(String, String)>) {
        let mut p = Parser::new(reasoning, ToolFormat::Gcml, &Value::Null);
        let (mut think, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        let mut whole = String::new();
        for (i, c) in chunks.iter().enumerate() {
            whole.push_str(c);
            for d in p.feed(&whole, i + 1 == chunks.len()) {
                think.push_str(d.reasoning.as_deref().unwrap_or(""));
                text.push_str(d.content.as_deref().unwrap_or(""));
                for c in d.tool_calls {
                    calls.push((c.name.unwrap_or_default(), c.input));
                }
            }
        }
        (think, text, calls)
    }

    #[test]
    fn test_reasoning_then_answer_split_across_tokens() {
        let (think, text, calls) = run(&["Let me", " see.</th", "ink>\n\n", "Hi", " there."], true);
        assert_eq!(think, "Let me see.");
        assert_eq!(text, "Hi there.");
        assert!(calls.is_empty());
    }

    #[test]
    fn test_tool_call_block() {
        let reply = "ok</think>\n\nChecking.\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"read\">\n\
                     <｜GCML｜parameter name=\"path\" string=\"true\">a.rs</｜GCML｜parameter>\n\
                     <｜GCML｜parameter name=\"limit\" string=\"false\">10</｜GCML｜parameter>\n\
                     </｜GCML｜invoke>\n</｜GCML｜tool_calls>";
        let chunks: Vec<String> = reply.chars().map(String::from).collect();
        let chunks: Vec<&str> = chunks.iter().map(String::as_str).collect();
        let (think, text, calls) = run(&chunks, true);
        assert_eq!(think, "ok");
        assert_eq!(text, "Checking.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "read");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args, json!({"path": "a.rs", "limit": 10}));
    }

    #[test]
    fn test_qwen_tool_calls_typed_by_schema() {
        let tools = json!([{"type": "function", "function": {"name": "read", "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}]);
        let reply = "look</think>\n\nReading.\n\n<tool_call>\n<function=read>\n<parameter=path>\n123\n\
                     </parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>\n\
                     <tool_call>\n<function=read>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n</tool_call>";
        let mut p = Parser::new(true, ToolFormat::QwenXml, &tools);
        let (mut think, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        let mut whole = String::new();
        let chars: Vec<char> = reply.chars().collect();
        for (i, c) in chars.iter().enumerate() {
            whole.push(*c);
            for d in p.feed(&whole, i + 1 == chars.len()) {
                think.push_str(d.reasoning.as_deref().unwrap_or(""));
                text.push_str(d.content.as_deref().unwrap_or(""));
                for c in d.tool_calls {
                    calls.push((c.name.unwrap_or_default(), c.input));
                }
            }
        }
        assert_eq!(think, "look");
        assert_eq!(text, "Reading.");
        assert_eq!(calls.len(), 2);
        let first: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(first, json!({"path": "123", "limit": 10}));
        let second: Value = serde_json::from_str(&calls[1].1).unwrap();
        assert_eq!(second, json!({"path": "b.rs"}));
    }

    #[test]
    fn test_strip_generation_keeps_other_tags() {
        let t = "{%- if a -%}x{%- generation -%}y{% endgeneration %}{%- endif -%}";
        assert_eq!(strip_generation(t), "{%- if a -%}xy{%- endif -%}");
    }

    #[test]
    fn test_no_reasoning_mode() {
        let (think, text, _) = run(&["\n\nPlain", " answer"], false);
        assert_eq!(think, "");
        assert_eq!(text, "Plain answer");
    }
}
