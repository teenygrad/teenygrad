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

//! Inkling-2 as a [`ChatModel`]: [`Model::load`](crate::models::Model::load) starts a
//! worker thread that owns the device and the [`Engine`], and [`Inkling2Chat`] sends it
//! requests and streams the replies back.
//!
//! The engine borrows its device, so it never leaves the worker. Requests run one at a
//! time, in the order they arrive. A request that extends the cached conversation only
//! processes its new tokens; any other starts the cache again, since the engine can only
//! take back its latest step.

use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use futures::channel::{mpsc as async_mpsc, oneshot};
use futures::future::BoxFuture;
use serde_json::{Value, json};
use teeny_test::model::runtime;

use super::Inkling2Config;
use super::chat::Chat;
use super::engine::{Engine, MAX_TOKENS};
use super::mtp::Drafter;
use super::weights::Checkpoint;
use crate::chat::{
    Capabilities, ChatEvent, ChatFinishReason, ChatModel, ChatRequest, ChatStream, ChatUsage,
    ContentPart, Delta, Message, ReasoningEffort, ToolCallDelta, ToolCallKind, ToolChoice, ToolKind,
};
use crate::models::{LoadOptions, LoadedModel, Model};
use crate::timings::Recorder;
use crate::tokenizer::{HfTokenizer, Tokenizer};
use crate::{Error, ModelInfo, Result};

/// The KV cache size when [`LoadOptions::context_length`] is not given: the model's
/// sliding window, within which every layer sees the whole conversation.
pub const DEFAULT_CONTEXT: u32 = 1024;

/// The worker thread's stack: compiling the layer graphs recurses more deeply than a
/// spawned thread's default 2 MiB allows for.
const WORKER_STACK: usize = 32 * 1024 * 1024;

/// Loads Inkling-2 for [`Model::load`]: the device, every layer graph and the weights, on
/// a worker thread that then serves chat requests.
///
/// `model_dir` must be a checkpoint converted by `inkling2_convert`; the original
/// checkpoint loads too, but converts on every start.
pub(crate) fn load(model: Model, options: &LoadOptions) -> Result<LoadedModel> {
    let dir = model.locate(options.model_dir.as_deref())?;
    let parameters = model.parameter_count(&dir)?;
    let context = options.context_length_for(model, DEFAULT_CONTEXT)?;
    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(HfTokenizer::from_file(&dir.join("tokenizer.json"))?);

    let (jobs, inbox) = mpsc::channel::<Job>();
    let (ready_tx, ready) = mpsc::sync_channel::<Result<()>>(1);
    let progress = options.clone();
    std::thread::Builder::new()
        .name(format!("{model}"))
        .stack_size(WORKER_STACK)
        .spawn(move || {
            let device = match runtime::open() {
                Ok(d) => d,
                Err(e) => {
                    let _ = ready_tx.send(Err(Error::Inference(format!(
                        "opening the {} device: {e:#}",
                        runtime::BACKEND_NAME
                    ))));
                    return;
                }
            };
            let mut worker = match Worker::start(&device, &dir, context as usize, &progress) {
                Ok(w) => w,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(()));
            // Runs until every handle is dropped, which closes the channel.
            for job in inbox {
                worker.run(&device, job);
            }
        })
        .map_err(|e| Error::Inference(format!("starting the {model} worker thread: {e}")))?;
    ready.recv().map_err(|_| {
        Error::Inference(format!(
            "the {model} worker stopped while loading (it panicked)"
        ))
    })??;
    options.report("ready");

    let chat = Arc::new(Inkling2Chat {
        info: ModelInfo {
            id: model.tag().to_owned(),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            owned_by: "thinkingmachines".to_owned(),
        },
        capabilities: capabilities(context),
        jobs,
    });
    Ok(LoadedModel::from_chat(chat)
        .with_model(model)
        .with_parameters(parameters)
        .with_tokenizer(tokenizer))
}

/// What this Inkling-2 build does: text in and out, greedy decoding, one choice, and
/// the chat template's reasoning effort.
pub fn capabilities(context_length: u32) -> Capabilities {
    Capabilities {
        context_length,
        max_choices: 1,
        reasoning: true,
        // The checkpoint's template declares function tools and the model answers with
        // `<|content_invoke_tool_json|>` calls; it decides for itself when to call.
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

/// Inkling-2, loaded and served by its worker thread.
pub struct Inkling2Chat {
    info: ModelInfo,
    capabilities: Capabilities,
    jobs: mpsc::Sender<Job>,
}

/// A request for the worker.
struct Job {
    /// When the request was accepted, so its timings include waiting for the worker.
    accepted: Instant,
    messages: Value,
    tools: Value,
    effort: Option<&'static str>,
    max_tokens: Option<u32>,
    started: oneshot::Sender<Result<()>>,
    events: async_mpsc::UnboundedSender<Result<ChatEvent>>,
}

impl ChatModel for Inkling2Chat {
    fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn capabilities(&self) -> Capabilities {
        self.capabilities.clone()
    }

    fn chat(&self, request: ChatRequest) -> BoxFuture<'_, Result<ChatStream>> {
        Box::pin(async move {
            let messages = template_messages(&request)?;
            let tools = template_tools(&request);
            let (started, on_start) = oneshot::channel();
            let (events, stream) = async_mpsc::unbounded();
            self.jobs
                .send(Job {
                    accepted: Instant::now(),
                    messages,
                    tools,
                    effort: request.reasoning_effort.map(effort_name),
                    max_tokens: request.max_completion_tokens,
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

impl Inkling2Chat {
    fn stopped(&self) -> Error {
        Error::Inference(format!(
            "the {} worker thread has stopped (it panicked); reload the model",
            self.info.id
        ))
    }
}

/// The name the chat template knows a reasoning effort by.
fn effort_name(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::None => "none",
        ReasoningEffort::Minimal => "minimal",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
    }
}

/// The chat template's `messages` for `request`, as OpenAI-style JSON, with the
/// assistant's tool calls (arguments as parsed objects, as the template requires) and
/// the tool results that answer them.
fn template_messages(request: &ChatRequest) -> Result<Value> {
    let mut call_names: std::collections::HashMap<&str, &str> = Default::default();
    let mut messages = Vec::with_capacity(request.messages.len());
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
            Message::User { content, .. } => json!({"role": "user", "content": text(content)?}),
            Message::Assistant(a) => {
                let mut msg = json!({"role": "assistant", "content": a.content.clone().unwrap_or_default()});
                if !a.tool_calls.is_empty() {
                    for c in &a.tool_calls {
                        call_names.insert(c.id.as_str(), c.name.as_str());
                    }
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
            Message::Tool { tool_call_id, content } => {
                let mut msg = json!({"role": "tool", "tool_call_id": tool_call_id, "content": content});
                if let Some(name) = call_names.get(tool_call_id.as_str()) {
                    msg["name"] = json!(name);
                }
                msg
            }
        });
    }
    Ok(Value::Array(messages))
}

/// The function tools the model is shown, in the template's OpenAI shape: none under
/// `tool_choice: none`, only the allowed ones under `allowed_tools`.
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
            ToolKind::Function { parameters, .. } => {
                let mut f = json!({"name": t.name, "description": t.description.clone().unwrap_or_default()});
                f["parameters"] = parameters.clone().unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                Some(json!({"type": "function", "function": f}))
            }
            ToolKind::Custom { .. } => None,
        })
        .collect()
}

/// The parts of a loaded model that live on its worker thread.
struct Worker<'d> {
    chat: Chat,
    engine: Engine<'d>,
    capacity: usize,
    /// The speculative draft model, when `INKLING2_MTP` names `mtp.safetensors`,
    /// and how many tokens it drafts a step (`INKLING2_MTP_DRAFTS`, 3).
    drafter: Option<(Drafter<'d>, usize)>,
    /// The saved prompts ([`prefix_dir`]), most recently used first: each one's tokens
    /// and file.
    saved: Vec<(Vec<u32>, std::path::PathBuf)>,
    /// What a saved prefix must have been made with: the model, the context and the
    /// draft model.
    fingerprint: String,
}

/// Where marked prompts are kept across requests and restarts: one file each in
/// `INKLING2_PREFIX_CACHE` (a directory; empty turns it off), else
/// `~/.cache/inkling2/prefixes`. A client's system prompt and tools take minutes to
/// read, and they are the same every run; a coding agent has several (OpenCode titles
/// each session with a prompt of its own, and each project adds its instructions).
fn prefix_dir() -> Option<std::path::PathBuf> {
    match std::env::var_os("INKLING2_PREFIX_CACHE") {
        Some(v) if v.is_empty() => None,
        Some(v) => Some(v.into()),
        None => std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".cache/inkling2/prefixes")),
    }
}

/// The single saved prompt earlier servers kept, read as one more entry.
fn legacy_prefix_file() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".cache/inkling2/prefix.bin"))
}

/// How many saved prompts are kept (`INKLING2_PREFIX_ENTRIES`, 8): the least recently
/// used goes. An entry is about 0.6 GB for a 13K-token prompt.
fn prefix_entries() -> usize {
    std::env::var("INKLING2_PREFIX_ENTRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1)
}

/// A file name for a prompt's tokens: their FNV-1a hash.
fn prefix_name(tokens: &[u32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in tokens {
        for b in t.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{h:016x}.bin")
}

const PREFIX_MAGIC: &[u8; 8] = b"INKPFX01";

/// Loads the draft model when `INKLING2_MTP` is set; see [`Drafter`].
fn load_drafter<'d>(
    device: &runtime::Device<'d>,
    dir: &std::path::Path,
) -> anyhow::Result<Option<(Drafter<'d>, usize)>> {
    let Some(mtp) = std::env::var_os("INKLING2_MTP").filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let env = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok());
    let vocab = std::env::var_os("INKLING2_MTP_VOCAB").map(std::path::PathBuf::from);
    let size = env("INKLING2_MTP_VOCAB_SIZE").map_or(32768, |v| v as usize);
    let mut d = Drafter::load(device, dir, std::path::Path::new(&mtp), vocab.as_deref(), size)?;
    if let Some(w) = env("INKLING2_MTP_WINDOW") {
        d.window = w as usize;
    }
    if let Some(b) = env("INKLING2_MTP_BLOCK") {
        d.block = b as usize;
    }
    if let Some(p) = env("INKLING2_MTP_MIN_P") {
        d.min_p = p as f32;
    }
    let drafts = env("INKLING2_MTP_DRAFTS").map_or(3, |v| v as usize);
    Ok(Some((d, drafts)))
}

impl<'d> Worker<'d> {
    /// Reads the config, template and weights and compiles the engine.
    fn start(
        device: &runtime::Device<'d>,
        dir: &std::path::Path,
        capacity: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        let weights = |what: &str, e: anyhow::Error| Error::Weights(format!("{what}: {e:#}"));
        let chat = Chat::load(dir).map_err(|e| weights("reading the chat template", e))?;
        let cfg = Inkling2Config::load(&dir.join("config.json"))
            .map_err(|e| weights("reading config.json", e))?
            .text_config;
        let mut ck = Checkpoint::open(dir).map_err(|e| weights("opening the checkpoint", e))?;
        options.report(&format!(
            "compiling and loading {} layers",
            cfg.num_hidden_layers
        ));
        // The reference applies no muP scaling to the logits, so the multiplier is 1.
        let engine = Engine::load(device, cfg, 1.0, &mut ck, capacity)
            .map_err(|e| weights("loading the engine", e))?;
        if std::env::var_os("INKLING2_MTP").is_some() {
            options.report("loading the speculative draft model");
        }
        let drafter = load_drafter(device, dir).map_err(|e| weights("loading the draft model", e))?;
        let fingerprint = format!(
            "{} capacity {capacity} kv8 {} kv16 {} ring {} mtp {:?} vocab {:?} {:?}",
            dir.display(),
            super::engine::kv8(capacity),
            super::engine::kv16(capacity),
            std::env::var("INKLING2_NO_RING").unwrap_or_default(),
            std::env::var("INKLING2_MTP").unwrap_or_default(),
            std::env::var("INKLING2_MTP_VOCAB").unwrap_or_default(),
            std::env::var("INKLING2_MTP_VOCAB_SIZE").unwrap_or_default(),
        );
        let mut worker = Self {
            chat,
            engine,
            capacity,
            drafter,
            saved: Vec::new(),
            fingerprint,
        };
        worker.index_prefixes();
        if let Some((_, path)) = worker.saved.first().cloned() {
            let t = std::time::Instant::now();
            match worker.load_prefix(&path) {
                Ok(n) => options.report(&format!(
                    "took up the latest of {} saved prompts, {n} tokens, in {:.1} s",
                    worker.saved.len(),
                    t.elapsed().as_secs_f64()
                )),
                Err(e) => {
                    worker.engine.reset();
                    if let Some((d, _)) = worker.drafter.as_mut() {
                        d.truncate(0);
                    }
                    options.report(&format!("not taking up the saved prompt: {e:#}"));
                }
            }
        }
        Ok(worker)
    }

    /// Finds the saved prompts made with this model, context and draft model, most
    /// recently used first, by reading each file's header.
    fn index_prefixes(&mut self) {
        let mut found: Vec<(std::time::SystemTime, Vec<u32>, std::path::PathBuf)> = Vec::new();
        let dir_files = prefix_dir()
            .and_then(|d| std::fs::read_dir(d).ok())
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "bin"));
        for path in dir_files.chain(legacy_prefix_file().filter(|p| p.exists())) {
            let used = std::fs::metadata(&path).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
            match self.prefix_tokens(&path) {
                Ok(tokens) if !found.iter().any(|(_, t, _)| *t == tokens) => found.push((used, tokens, path)),
                Ok(_) => {}
                Err(e) => eprintln!("skipping the saved prompt {}: {e:#}", path.display()),
            }
        }
        found.sort_by(|a, b| b.0.cmp(&a.0));
        self.saved = found.into_iter().map(|(_, t, p)| (t, p)).collect();
    }

    /// The tokens a saved prompt holds, from its header, if it was made with this
    /// model, context and draft model.
    fn prefix_tokens(&self, path: &std::path::Path) -> anyhow::Result<Vec<u32>> {
        use std::io::Read as _;
        let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        anyhow::ensure!(&magic == PREFIX_MAGIC, "not a saved prompt");
        let mut u64b = [0u8; 8];
        r.read_exact(&mut u64b)?;
        let mut fp = vec![0u8; u64::from_le_bytes(u64b) as usize];
        r.read_exact(&mut fp)?;
        anyhow::ensure!(fp == self.fingerprint.as_bytes(), "saved with another model, context or draft model");
        r.read_exact(&mut u64b)?;
        let mut tb = vec![0u8; u64::from_le_bytes(u64b) as usize * 4];
        r.read_exact(&mut tb)?;
        Ok(tb.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
    }

    /// Moves the saved prompt at `i` to the front, as the most recently used, and its
    /// file's time with it, which is what a restart orders them by.
    fn touch_prefix(&mut self, i: usize) {
        let entry = self.saved.remove(i);
        if let Ok(f) = std::fs::File::options().write(true).open(&entry.1) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
        self.saved.insert(0, entry);
    }

    /// Writes the marked prompt to a file of its own in [`prefix_dir`], when it was
    /// marked where a user's message starts and is not saved already, and drops the
    /// least recently used beyond [`prefix_entries`].
    fn save_prefix(&mut self) {
        let (Some(dir), Some(tokens)) = (prefix_dir(), self.engine.marked()) else {
            return;
        };
        let user_id = self.chat.token_id("<|message_user|>");
        if tokens.is_empty() || user_id.is_none_or(|u| tokens.contains(&u)) {
            return;
        }
        if let Some(i) = self.saved.iter().position(|(t, _)| t == tokens) {
            self.touch_prefix(i);
            return;
        }
        let tokens = tokens.to_vec();
        let n = tokens.len();
        if self.drafter.as_ref().is_some_and(|(d, _)| d.len() < n) {
            return;
        }
        let path = dir.join(prefix_name(&tokens));
        let t = std::time::Instant::now();
        let write = || -> anyhow::Result<()> {
            std::fs::create_dir_all(&dir)?;
            let tmp = path.with_extension("tmp");
            let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            use std::io::Write as _;
            w.write_all(PREFIX_MAGIC)?;
            let fp = self.fingerprint.as_bytes();
            w.write_all(&(fp.len() as u64).to_le_bytes())?;
            w.write_all(fp)?;
            w.write_all(&(n as u64).to_le_bytes())?;
            for t in &tokens {
                w.write_all(&t.to_le_bytes())?;
            }
            self.engine.save_mark(self.capacity, &mut w)?;
            if let Some((d, _)) = &self.drafter {
                d.save(n, &mut w)?;
            }
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
            std::fs::rename(&tmp, &path)?;
            Ok(())
        };
        match write() {
            Ok(()) => {
                eprintln!("saved the {n}-token prompt to {} in {:.1} s", path.display(), t.elapsed().as_secs_f64());
                self.saved.insert(0, (tokens, path));
                while self.saved.len() > prefix_entries() {
                    if let Some((_, old)) = self.saved.pop() {
                        let _ = std::fs::remove_file(&old);
                    }
                }
            }
            Err(e) => eprintln!("could not save the prompt to {}: {e:#}", path.display()),
        }
    }

    /// Takes up the prompt [`Self::save_prefix`] wrote; its token count.
    fn load_prefix(&mut self, path: &std::path::Path) -> anyhow::Result<usize> {
        use std::io::Read as _;
        let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        anyhow::ensure!(&magic == PREFIX_MAGIC, "not a saved prompt");
        let mut u64b = [0u8; 8];
        r.read_exact(&mut u64b)?;
        let mut fp = vec![0u8; u64::from_le_bytes(u64b) as usize];
        r.read_exact(&mut fp)?;
        anyhow::ensure!(fp == self.fingerprint.as_bytes(), "saved with another model, context or draft model");
        r.read_exact(&mut u64b)?;
        let n = u64::from_le_bytes(u64b) as usize;
        let mut tb = vec![0u8; n * 4];
        r.read_exact(&mut tb)?;
        let tokens: Vec<u32> = tb.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        self.engine.load_mark(self.capacity, tokens.clone(), &mut r)?;
        if let Some((d, _)) = self.drafter.as_mut() {
            d.load_context(n, &mut r)?;
        }
        Ok(n)
    }

    /// Answers `job`, streaming its events. A client that goes away stops the generation.
    fn run(&mut self, device: &runtime::Device<'d>, job: Job) {
        let Job {
            accepted,
            messages,
            tools,
            effort,
            max_tokens,
            started,
            events,
        } = job;
        let prompt = match self.prompt(&messages, effort, &tools) {
            Ok(p) => p,
            Err(e) => {
                let _ = started.send(Err(e));
                return;
            }
        };
        // Keep the cache when the prompt extends it, with at least one new token to run
        // for the next logits. A conversation's next request usually does not extend
        // it: the reply's reasoning is not sent back, and a tool call is rendered anew.
        // It does extend the previous prompt, where the engine was marked, so the
        // sequence goes back there rather than to the start.
        let extends = |have: &[u32]| have.len() < prompt.len() && prompt.starts_with(have);
        if !extends(&self.engine.tokens) {
            let back = self.engine.marked().is_some_and(|m| extends(m));
            if !back || self.engine.rewind_to_mark().is_err() {
                // The longest saved prompt this one extends: loading it is a fraction
                // of a second, reading it again minutes for a coding agent's system
                // prompt and tools.
                let best = self
                    .saved
                    .iter()
                    .enumerate()
                    .filter(|(_, (t, _))| extends(t))
                    .max_by_key(|(_, (t, _))| t.len())
                    .map(|(i, (_, p))| (i, p.clone()));
                let loaded = best.is_some_and(|(i, path)| {
                    let t = std::time::Instant::now();
                    match self.load_prefix(&path) {
                        Ok(n) => {
                            eprintln!("took up a saved {n}-token prompt in {:.1} s", t.elapsed().as_secs_f64());
                            self.touch_prefix(i);
                            true
                        }
                        Err(e) => {
                            eprintln!("could not take up the saved prompt {}: {e:#}", path.display());
                            false
                        }
                    }
                });
                if !loaded {
                    self.engine.reset();
                }
            }
        }
        let cached = self.engine.len();
        if let Some((d, _)) = self.drafter.as_mut() {
            d.truncate(cached);
        }
        // INKLING2_PROMPT_LOG: how much of each prompt was already read, and where it
        // parted from the marked one, to see why a client's prompt is not reused.
        if std::env::var_os("INKLING2_PROMPT_LOG").is_some() {
            let marked = self.engine.marked().unwrap_or(&[]);
            let same = marked.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
            let around = |ids: &[u32]| {
                let at = same.min(ids.len());
                self.chat.decode(&ids[at.saturating_sub(8)..(at + 24).min(ids.len())]).unwrap_or_default()
            };
            eprintln!(
                "prompt: {} tokens, {cached} cached; mark of {} shares {same}\n  mark:   {:?}\n  prompt: {:?}",
                prompt.len(),
                marked.len(),
                around(marked),
                around(&prompt)
            );
        }

        // Where to mark the prompt for the next request. A tool round's next request
        // extends this whole prompt, so the mark goes at its end. A prompt that ends
        // with a user's message marks where that message starts instead: the system
        // prompt and tools before it are what the next conversation shares (a client
        // can warm them before its user has typed anything), and a tool round after
        // it re-reads only that message.
        let user_id = self.chat.token_id("<|message_user|>");
        let tool_id = self.chat.token_id("<|message_tool|>");
        let last = |id: Option<u32>| id.and_then(|id| prompt.iter().rposition(|&t| t == id));
        let split = match (last(user_id), last(tool_id)) {
            (Some(u), t) if t.is_none_or(|t| u > t) && u >= cached => u,
            _ => prompt.len(),
        };

        let mut timings = Recorder::accepted_at(accepted);
        timings.begin_prompt();
        let mut logits = Vec::new();
        // The system prompt alone, where user messages come before the last one, is
        // marked and saved on the way: the next request with that system prompt takes
        // it up even though its messages differ. OpenCode's session titles send a
        // fixed instruction as a user message before the user's own, so their system
        // prompt, the same every session, was read afresh each time.
        let first_user = user_id.and_then(|id| prompt.iter().position(|&t| t == id));
        let head = first_user.filter(|&f| {
            f > cached && f < split && !self.saved.iter().any(|(t, _)| t.as_slice() == &prompt[..f])
        });
        let head_at = head.unwrap_or(cached);
        // Each chunk of tokens to run, or a point to mark: `Head` where the system
        // prompt ends (saved only), `Split` for the next request.
        #[derive(PartialEq)]
        enum Point {
            Run,
            Head,
            Split,
        }
        let chunks = prompt[cached..head_at]
            .chunks(MAX_TOKENS)
            .map(|c| (c, Point::Run))
            .chain(std::iter::once((&prompt[head_at..head_at], Point::Head)))
            .chain(prompt[head_at..split].chunks(MAX_TOKENS).map(|c| (c, Point::Run)))
            .chain(std::iter::once((&prompt[split..split], Point::Split)))
            .chain(prompt[split..].chunks(MAX_TOKENS).map(|c| (c, Point::Run)));
        for (tokens, point) in chunks {
            if point == Point::Head {
                if head.is_some() {
                    match self.engine.mark() {
                        Ok(()) => self.save_prefix(),
                        Err(e) => eprintln!("could not mark the system prompt: {e:#}"),
                    }
                }
                continue;
            }
            if point == Point::Split {
                if split < prompt.len() {
                    match self.engine.mark() {
                        // Saved as soon as it is marked, not when the reply is done: a
                        // client may close the stream before then (OpenCode does, for
                        // the title of a session), and the saved prompt is this state.
                        Ok(()) => self.save_prefix(),
                        Err(e) => eprintln!("could not mark the prompt for the next request: {e:#}"),
                    }
                }
                continue;
            }
            let stepped = self.engine.step_many(device, tokens).and_then(|l| {
                if let Some((d, _)) = self.drafter.as_mut() {
                    d.append(device, &self.engine.last_taps, tokens.len())?;
                }
                Ok(l)
            });
            logits = match stepped {
                Ok(l) => l,
                Err(e) => {
                    self.engine.reset();
                    let _ = started.send(Err(Error::Inference(format!("{e:#}"))));
                    return;
                }
            };
        }
        timings.end_prompt(prompt.len() - cached, cached);
        if split == prompt.len() {
            if let Err(e) = self.engine.mark() {
                eprintln!("could not mark the prompt for the next request: {e:#}");
            }
        }
        if started.send(Ok(())).is_err() {
            return;
        }

        let room = self.capacity - self.engine.len();
        let limit = max_tokens.map_or(room, |n| (n as usize).min(room));
        let send = |e: Result<ChatEvent>| events.unbounded_send(e).is_ok();
        let mut out: Vec<u32> = Vec::new();
        // The reply is messages on channels: `<|content_thinking|>` opens the
        // reasoning and `<|content_text|>` the answer. Each channel's tokens are
        // decoded apart, reasoning sent as `reasoning` and the rest as `content`.
        let thinking_id = self.chat.token_id("<|content_thinking|>");
        let text_id = self.chat.token_id("<|content_text|>");
        let mut thinking = false;
        // The model often reasons far past its effort level, and the whole context is
        // small, so long reasoning crowds out the call or answer it was working toward.
        // Past a budget set by the effort, the reasoning message is closed for it
        // (`<|end_message|>` fed in) and the model goes on to act.
        let think_budget = think_budget(effort);
        let mut think_n = 0usize;
        let mut channels: [(Vec<u32>, usize); 2] = [(Vec::new(), 0), (Vec::new(), 0)];
        // A tool call is its own message: `<|message_model|>`, the function's name,
        // `<|content_invoke_tool_json|>`, then `{"name": ..., "args": {...}}` up to
        // `<|end_message|>`. The tokens after a `<|message_model|>` are held until it is
        // clear whether they name a call or open ordinary channels.
        let invoke_id = self.chat.token_id("<|content_invoke_tool_json|>");
        let end_message_id = self.chat.token_id("<|end_message|>");
        let turn_id = self.chat.token_id("<|message_model|>");
        let mut held: Option<Vec<u32>> = None;
        let mut call: Option<Vec<u32>> = None;
        let mut call_name = String::new();
        let mut calls = 0u32;
        let call_tag = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        // Tokens a speculative step already checked and put in the cache, still to go
        // through the loop below as if each had been stepped.
        let mut queued: std::collections::VecDeque<u32> = Default::default();
        let outcome = loop {
            let from_queue = !queued.is_empty();
            let tok = queued.pop_front().unwrap_or_else(|| self.engine.pick(&logits));
            timings.token();
            out.push(tok);
            let in_call = if let Some(ids) = call.as_mut() {
                if Some(tok) == end_message_id {
                    let raw = match self.chat.decode_visible(ids) {
                        Ok(t) => t,
                        Err(e) => break Err(Error::Tokenizer(format!("{e:#}"))),
                    };
                    let (name, input) = read_call(&raw, &call_name);
                    let delta = Delta {
                        tool_calls: vec![ToolCallDelta {
                            index: calls,
                            id: Some(format!("call_{call_tag}_{calls}")),
                            name: Some(name),
                            kind: Some(ToolCallKind::Function),
                            input,
                        }],
                        ..Delta::default()
                    };
                    if !send(Ok(ChatEvent::Delta { index: 0, delta })) {
                        return;
                    }
                    calls += 1;
                    call = None;
                } else {
                    ids.push(tok);
                }
                true
            } else if let Some(h) = held.as_mut() {
                if Some(tok) == invoke_id {
                    call_name = self.chat.decode_visible(h).unwrap_or_default().trim().to_owned();
                    held = None;
                    call = Some(Vec::new());
                    true
                } else if Some(tok) == thinking_id || Some(tok) == text_id || h.len() >= 16 {
                    held = None;
                    false
                } else {
                    h.push(tok);
                    true
                }
            } else if Some(tok) == turn_id {
                held = Some(Vec::new());
                true
            } else {
                false
            };
            if in_call {
                // Nothing to show for these tokens.
            } else if Some(tok) == thinking_id {
                thinking = true;
                think_n = 0;
            } else if Some(tok) == text_id {
                thinking = false;
            }
            let (ids, shown) = &mut channels[usize::from(thinking)];
            if !in_call {
                ids.push(tok);
            }
            // Decoded whole each time, as a token can end partway through a character.
            let text = match self.chat.decode_visible(ids) {
                Ok(t) => t,
                Err(e) => break Err(Error::Tokenizer(format!("{e:#}"))),
            };
            if text.len() > *shown && text.is_char_boundary(*shown) {
                let piece = Some(text[*shown..].to_owned());
                let delta = if thinking {
                    Delta { reasoning: piece, ..Delta::default() }
                } else {
                    Delta { content: piece, ..Delta::default() }
                };
                if !send(Ok(ChatEvent::Delta { index: 0, delta })) {
                    // The client went away: stop generating.
                    return;
                }
                *shown = text.len();
            }
            if tok == self.chat.eos {
                break Ok(if calls > 0 { ChatFinishReason::ToolCalls } else { ChatFinishReason::Stop });
            }
            if out.len() >= limit {
                break Ok(ChatFinishReason::Length);
            }
            if from_queue {
                // Already in the cache; the drafts were capped so none crosses the
                // thinking budget.
                if thinking && !in_call {
                    think_n += 1;
                }
                continue;
            }
            // Drafts may not run past the reply's limit, the context, or the point
            // where the thinking budget closes the reasoning.
            let mut drafts = self.drafter.as_ref().map_or(0, |(_, k)| *k);
            drafts = drafts.min(limit.saturating_sub(out.len() + 1));
            drafts = drafts.min(self.capacity.saturating_sub(self.engine.len() + 1));
            if let (true, Some(budget)) = (thinking && !in_call, think_budget) {
                drafts = drafts.min(budget.saturating_sub(think_n + 2));
            }
            let stepped = match self.drafter.as_mut() {
                Some((d, _)) => (|| -> anyhow::Result<Vec<f32>> {
                    d.truncate(self.engine.len());
                    let draft = d.draft(device, &mut self.engine, tok, drafts)?;
                    let (ok, l) = self.engine.step_speculative(device, tok, &draft)?;
                    d.append(device, &self.engine.last_taps, 1 + ok.len())?;
                    queued.extend(ok);
                    Ok(l)
                })(),
                None => self.engine.step(device, tok),
            };
            logits = match stepped {
                Ok(l) => l,
                Err(e) => break Err(Error::Inference(format!("{e:#}"))),
            };
            if thinking && !in_call {
                think_n += 1;
                if let (Some(budget), Some(end)) = (think_budget, end_message_id) {
                    if think_n >= budget && out.len() + 1 < limit && queued.is_empty() {
                        thinking = false;
                        out.push(end);
                        let stepped = self.engine.step(device, end).and_then(|l| {
                            if let Some((d, _)) = self.drafter.as_mut() {
                                d.append(device, &self.engine.last_taps, 1)?;
                            }
                            Ok(l)
                        });
                        logits = match stepped {
                            Ok(l) => l,
                            Err(e) => break Err(Error::Inference(format!("{e:#}"))),
                        };
                    }
                }
            }
        };
        match outcome {
            Ok(reason) => {
                send(Ok(ChatEvent::Finish { index: 0, reason }));
                send(Ok(ChatEvent::Timings(timings.finish())));
                send(Ok(ChatEvent::Usage(ChatUsage {
                    prompt_tokens: count(prompt.len()),
                    completion_tokens: count(out.len()),
                    cached_prompt_tokens: count(cached),
                    ..ChatUsage::default()
                })));
                self.save_prefix();
            }
            Err(e) => {
                // The cache holds a partial reply nobody will extend.
                self.engine.reset();
                send(Err(e));
            }
        }
    }

    /// The prompt's token ids, refused if it leaves no room in the context for a reply.
    fn prompt(&self, messages: &Value, effort: Option<&str>, tools: &Value) -> Result<Vec<u32>> {
        let prompt = self
            .chat
            .prompt_with_tools(messages, effort, tools)
            .map_err(|e| Error::InvalidRequest(format!("rendering the chat template: {e:#}")))?;
        if prompt.len() >= self.capacity {
            return Err(Error::InvalidRequest(format!(
                "the conversation is {} tokens, which leaves no room for a reply in the \
                 model's {}-token context; shorten it or load the model with a longer context",
                prompt.len(),
                self.capacity
            )));
        }
        Ok(prompt)
    }
}

/// A call's function name and JSON arguments from what the model wrote after
/// `<|content_invoke_tool_json|>`: `{"name": ..., "args": {...}}`. A small model gets
/// the shape slightly wrong at times (an unbalanced closing brace, or an argument
/// beside `args` rather than in it), so those are mended; `fallback` is the name that
/// opened the call's message.
fn read_call(raw: &str, fallback: &str) -> (String, String) {
    let text = raw.trim();
    let parsed = serde_json::from_str::<Value>(text).ok().or_else(|| {
        // Drop unbalanced closing braces from the end, one at a time.
        let mut t = text;
        while let Some(shorter) = t.strip_suffix('}') {
            t = shorter.trim_end();
            if let Ok(v) = serde_json::from_str::<Value>(t) {
                return Some(v);
            }
        }
        None
    });
    let Some(Value::Object(mut obj)) = parsed else {
        return (fallback.to_owned(), text.to_owned());
    };
    let name = match obj.remove("name") {
        Some(Value::String(n)) if !n.is_empty() => n,
        _ => fallback.to_owned(),
    };
    let mut args = match obj.remove("args") {
        Some(Value::Object(a)) => a,
        _ => serde_json::Map::new(),
    };
    // Anything else at the top level was meant as an argument.
    for (k, v) in obj {
        args.entry(k).or_insert(v);
    }
    (name, Value::Object(args).to_string())
}

/// How many tokens of reasoning a reply may spend before its reasoning is closed,
/// by effort; none at `high` and above. A request that names no effort gets
/// `medium`'s: clients such as OpenCode send none, and greedy decoding can loop in
/// its reasoning without end.
fn think_budget(effort: Option<&str>) -> Option<usize> {
    match effort.unwrap_or("medium") {
        "none" => Some(32),
        "minimal" => Some(64),
        "low" => Some(160),
        "medium" => Some(400),
        _ => None,
    }
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}
