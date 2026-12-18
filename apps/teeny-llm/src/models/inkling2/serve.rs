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

//! Inkling-2 as a chat model, served by `models::serving`: its engine (on one
//! device, or split across a GPU and the CPU) and its chat format.
//!
//! A request that extends the cached conversation only processes its new tokens; any
//! other starts the cache again, since the engine can only take back its latest step.

use std::path::Path;

use serde_json::{Value, json};
use teeny_runtime as runtime;

use super::Inkling2Config;
use super::chat::Chat;
use super::engine::{Engine, MAX_TOKENS, On};
use super::weights::Checkpoint;
use crate::chat::{
    Capabilities, ChatEvent, ChatFinishReason, ChatRequest, ContentPart, Delta, Message,
    ReasoningEffort,
};
use crate::models::serving::{self, ChatFormat, Reply, Serve, Served};
use crate::models::{LoadOptions, LoadedModel, Model};
use crate::{Error, Result};

/// The KV cache size when [`LoadOptions::context_length`] is not given: the model's
/// sliding window, within which every layer sees the whole conversation.
pub const DEFAULT_CONTEXT: u32 = 1024;

/// Loads Inkling-2 for [`Model::load`]: compiles and loads the engine on a worker thread,
/// on one device or across several as [`LoadOptions::split`] says, which then serves chat
/// requests.
pub(crate) fn load(model: Model, options: &LoadOptions) -> Result<LoadedModel> {
    serving::load(
        model,
        options,
        Served {
            default_context: DEFAULT_CONTEXT,
            owned_by: "thinkingmachines",
            capabilities,
        },
        InklingFormat::load,
        start,
    )
}

/// What this Inkling-2 build does: text in and out, greedy decoding, one choice, and
/// the chat template's reasoning effort.
pub fn capabilities(context_length: u32) -> Capabilities {
    Capabilities {
        context_length,
        max_choices: 1,
        reasoning: true,
        ..Capabilities::default()
    }
}

fn weights_error(what: &str, e: anyhow::Error) -> Error {
    Error::Weights(format!("{what}: {e:#}"))
}

/// The worker: opens the device (or devices), loads the engine, then serves requests.
fn start(serve: Serve<InklingFormat>, dir: &Path, capacity: usize, options: &LoadOptions) {
    if let Some(split) = options.split.clone() {
        return serve_split(serve, &split, dir, capacity, options);
    }
    let device = match runtime::open() {
        Ok(d) => d,
        Err(e) => {
            return serve.fail(Error::Inference(format!(
                "opening the {} device: {e:#}",
                runtime::BACKEND_NAME
            )));
        }
    };
    let engine = match load_engine(&device, dir, capacity, options) {
        Ok(e) => e,
        Err(e) => return serve.fail(e),
    };
    serve.run(
        &mut InklingEngine {
            engine,
            on: (&device).into(),
            capacity,
        },
        // No drafters yet: speculative decoding comes with #226.
        None,
    );
}

/// Reads the config and compiles and loads the engine on `device`.
fn load_engine<'d>(
    device: &runtime::Device<'d>,
    dir: &Path,
    capacity: usize,
    options: &LoadOptions,
) -> Result<Engine<'d>> {
    let cfg = Inkling2Config::load(&dir.join("config.json"))
        .map_err(|e| weights_error("reading config.json", e))?
        .text_config;
    let mut ck = Checkpoint::open(dir).map_err(|e| weights_error("opening the checkpoint", e))?;
    options.report(&format!(
        "compiling and loading {} layers",
        cfg.num_hidden_layers
    ));
    // The reference applies no muP scaling to the logits, so the multiplier is 1.
    Engine::load(device, cfg, 1.0, &mut ck, capacity)
        .map_err(|e| weights_error("loading the engine", e))
}

/// [`start`] across devices: opens them, loads the engine split across them as `split`
/// says, then serves requests.
#[cfg(any(feature = "cuda", feature = "x86"))]
fn serve_split(
    serve: Serve<InklingFormat>,
    split: &crate::models::SplitOptions,
    dir: &Path,
    capacity: usize,
    options: &LoadOptions,
) {
    let fail = |what: &str, e: anyhow::Error| Error::Inference(format!("{what}: {e:#}"));
    let devices = match runtime::split::SplitDevices::open(&split.devices) {
        Ok(d) => d,
        Err(e) => return serve.fail(fail(&format!("opening {}", split.devices), e)),
    };
    let sides = match devices.sides() {
        Ok(s) => s,
        Err(e) => return serve.fail(fail("preparing the devices", e)),
    };
    let refs: Vec<&dyn runtime::split::SplitDevice<'_>> =
        sides.iter().map(|s| s.as_ref()).collect();
    let engine = match load_split_engine(&refs, split, dir, capacity, options) {
        Ok(e) => e,
        Err(e) => return serve.fail(e),
    };
    serve.run(
        &mut InklingEngine {
            engine,
            on: On::Split,
            capacity,
        },
        // No drafters yet: speculative decoding comes with #226.
        None,
    );
}

/// [`start`] across devices, in a build that can't open them.
#[cfg(not(any(feature = "cuda", feature = "x86")))]
fn serve_split(
    serve: Serve<InklingFormat>,
    split: &crate::models::SplitOptions,
    _dir: &Path,
    _capacity: usize,
    _options: &LoadOptions,
) {
    serve.fail(Error::InvalidParameter {
        parameter: "split".into(),
        detail: format!(
            "this build can't open {}: splitting needs a build with cuda and x86",
            split.devices
        ),
    });
}

/// [`load_engine`] across `devices`, a GPU and the CPU, the ops on the CPU as `split`
/// says. Reports what went where and the GPU memory the weights hold.
#[cfg(any(feature = "cuda", feature = "x86"))]
fn load_split_engine<'d>(
    devices: &[&dyn runtime::split::SplitDevice<'d>],
    split: &crate::models::SplitOptions,
    dir: &Path,
    capacity: usize,
    options: &LoadOptions,
) -> Result<Engine<'d>> {
    use super::engine::{SplitPlan, plan_offload};
    use crate::models::SplitPlacement;
    let weights = |what: &str, e: anyhow::Error| Error::Weights(format!("{what}: {e:#}"));
    let failed = |what: &str, e: anyhow::Error| Error::Inference(format!("{what}: {e:#}"));
    let cfg = Inkling2Config::load(&dir.join("config.json"))
        .map_err(|e| weights("reading config.json", e))?
        .text_config;
    let gpu = devices
        .iter()
        .map(|d| d.name().to_string())
        .find(|n| n.contains(':'))
        .ok_or_else(|| Error::InvalidParameter {
            parameter: "split".into(),
            detail: format!("{} names no GPU", split.devices),
        })?;
    let plan = match &split.placement {
        SplitPlacement::CpuExperts(n) => {
            let plan = SplitPlan::cpu_experts(&cfg, *n).map_err(|e| failed("placing", e))?;
            if let SplitPlan::CpuExperts(layers) = &plan {
                options.report(&format!("the experts of layers {layers:?} on the CPU"));
            }
            plan
        }
        SplitPlacement::AllOnCpu => SplitPlan::AllOn(teeny_runtime::offload::Side::Host),
        SplitPlacement::Auto { headroom, table } => {
            let limits = runtime::memory::MemoryLimits::from_env()
                .map_err(|e| failed("reading TEENY_MEMORY", e))?;
            let limit = limits.limit(&gpu).ok_or_else(|| Error::InvalidParameter {
                parameter: "split".into(),
                detail: format!(
                    "placing automatically needs a limit on {gpu}: set TEENY_MEMORY={gpu}:10GiB"
                ),
            })?;
            let budget = limit.saturating_sub(*headroom);
            options.report(&format!(
                "placing under {} of weights and KV caches on {gpu} ({} less {} of headroom)",
                runtime::memory::gib(budget),
                runtime::memory::gib(limit),
                runtime::memory::gib(*headroom)
            ));
            let (plan, report) = plan_offload(
                devices,
                &cfg,
                capacity,
                1.0,
                budget,
                &runtime::tune::TuneOptions::default(),
                &|what| options.report(what),
            )
            .map_err(|e| failed("placing across the devices", e))?;
            options.report(&format!(
                "placed {} of {} ops on the CPU, {} of weights; {} stay on {gpu}; \
                 an estimated {:.1} ms a token",
                report.host_ops,
                report.ops,
                runtime::memory::gib(report.host_bytes),
                runtime::memory::gib(report.placement.gpu_bytes),
                report.placement.total_ns / 1e6
            ));
            if let Some(path) = table {
                std::fs::write(path, report.table_tsv()).map_err(|e| {
                    Error::Inference(format!(
                        "writing the placement's timings to {}: {e}",
                        path.display()
                    ))
                })?;
                options.report(&format!(
                    "wrote each op's timings and side to {}",
                    path.display()
                ));
            }
            plan
        }
    };
    let mut ck = Checkpoint::open(dir).map_err(|e| weights("opening the checkpoint", e))?;
    options.report(&format!(
        "compiling and loading {} layers across {}",
        cfg.num_hidden_layers, split.devices
    ));
    let engine = Engine::load_split(devices, &plan, cfg, 1.0, &mut ck, capacity)
        .map_err(|e| weights("loading the engine", e))?;
    let (segments, crossings) = engine.token_segments();
    options.report(&format!(
        "{gpu} holds {}; a token runs {segments} segments, passing {crossings} values \
         between them through host memory",
        runtime::memory::gib(runtime::memory::held(&gpu))
    ));
    Ok(engine)
}

/// The engine on the device (or devices) it was loaded on.
struct InklingEngine<'r, 'd: 'r> {
    engine: Engine<'d>,
    on: On<'r, 'd>,
    capacity: usize,
}

impl serving::Engine for InklingEngine<'_, '_> {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn len(&self) -> usize {
        self.engine.len()
    }

    fn prefill(&mut self, prompt: &[u32]) -> anyhow::Result<(Vec<f32>, usize)> {
        // Keep the cache only when the prompt extends it, with at least one new token to
        // run for the next logits.
        let shared = self
            .engine
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        if shared < self.engine.tokens.len() || shared == prompt.len() {
            self.engine.reset();
        }
        let cached = self.engine.len();
        let mut logits = Vec::new();
        for tokens in prompt[cached..].chunks(MAX_TOKENS) {
            logits = match self.engine.step_many(self.on, tokens) {
                Ok(l) => l,
                Err(e) => {
                    self.engine.reset();
                    return Err(e);
                }
            };
        }
        Ok((logits, cached))
    }

    fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        self.engine.step(self.on, token)
    }

    fn pick(&self, logits: &[f32]) -> u32 {
        self.engine.pick(logits)
    }

    /// The cache holds a partial reply nobody will extend.
    fn abandon(&mut self) {
        self.engine.reset();
    }

    /// Keeps what [`Engine::truncate`] needs to take back a step's rejected drafts. Its
    /// graphs don't output hidden states yet, so a drafter that reads them is refused.
    fn start_verifying(&mut self, hidden_layers: &[usize]) -> usize {
        if !hidden_layers.is_empty() {
            return 0;
        }
        self.engine.keep_undo(true);
        MAX_TOKENS
    }

    fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.engine.step_many_logits(self.on, tokens)
    }

    fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
        self.engine.truncate(len)
    }
}

/// Inkling-2's chat template and reasoning effort; its replies are plain text.
struct InklingFormat {
    chat: Chat,
}

impl InklingFormat {
    fn load(dir: &Path) -> Result<Self> {
        let chat = Chat::load(dir).map_err(|e| weights_error("reading the chat template", e))?;
        Ok(Self { chat })
    }
}

impl ChatFormat for InklingFormat {
    type Plan = ();

    fn prepare(&self, request: &ChatRequest) -> Result<(Vec<u32>, ())> {
        let messages = template_messages(request)?;
        let effort = request.reasoning_effort.map(effort_name);
        let prompt = self
            .chat
            .prompt(&messages, effort)
            .map_err(|e| Error::InvalidRequest(format!("rendering the chat template: {e:#}")))?;
        Ok((prompt, ()))
    }

    fn reply<'a>(&'a self, (): ()) -> Box<dyn Reply + 'a> {
        Box::new(InklingReply {
            chat: &self.chat,
            out: Vec::new(),
            shown: 0,
        })
    }
}

/// A reply as it is generated, its visible text sent as it grows.
struct InklingReply<'a> {
    chat: &'a Chat,
    /// The tokens generated so far.
    out: Vec<u32>,
    /// The bytes of the visible text sent so far.
    shown: usize,
}

impl Reply for InklingReply<'_> {
    fn push(&mut self, token: u32) -> Result<(Vec<ChatEvent>, bool)> {
        self.out.push(token);
        // Decoded whole each time, as a token can end partway through a character.
        let text = self
            .chat
            .decode_visible(&self.out)
            .map_err(|e| Error::Tokenizer(format!("{e:#}")))?;
        let mut events = Vec::new();
        if text.len() > self.shown && text.is_char_boundary(self.shown) {
            events.push(ChatEvent::Delta {
                index: 0,
                delta: Delta {
                    content: Some(text[self.shown..].to_owned()),
                    ..Delta::default()
                },
            });
            self.shown = text.len();
        }
        Ok((events, token == self.chat.eos))
    }

    fn finish(self: Box<Self>, hit_limit: bool) -> Vec<ChatEvent> {
        let reason = if hit_limit {
            ChatFinishReason::Length
        } else {
            ChatFinishReason::Stop
        };
        vec![ChatEvent::Finish { index: 0, reason }]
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

/// The chat template's `messages` for `request`, as OpenAI-style JSON.
fn template_messages(request: &ChatRequest) -> Result<Value> {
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
                json!({"role": "assistant", "content": a.content.clone().unwrap_or_default()})
            }
            _ => {
                return Err(Error::UnsupportedParameter {
                    model: request.model.clone(),
                    parameter: format!("messages[{i}].role"),
                    detail: format!("{} messages are not supported", m.role()),
                });
            }
        });
    }
    Ok(Value::Array(messages))
}
