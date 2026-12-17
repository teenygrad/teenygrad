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

//! The serving path every chat model shares: a worker thread that owns the device and
//! the model's [`Engine`], and a [`ChatModel`] that sends it requests and streams the
//! replies back.
//!
//! A model supplies two things:
//!
//! - an [`Engine`]: runs tokens through the model and keeps its KV cache;
//! - a [`ChatFormat`]: turns a request into prompt tokens, and the generated tokens
//!   into chat events ([`Reply`]), with whatever the model's output needs (tool calls,
//!   stop strings, special tokens to hide).
//!
//! [`load`] does the rest: it opens the model folder, starts the worker, and runs every
//! request through one generation loop, with the timings and usage every model reports.
//!
//! Engines borrow their device, so they never leave the worker. The model's start
//! function opens the device and builds the engine on the worker thread, then hands it
//! to [`Serve::run`]. Requests run one at a time, in the order they arrive.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use futures::channel::{mpsc as async_mpsc, oneshot};
use futures::future::BoxFuture;

use crate::chat::{Capabilities, ChatEvent, ChatModel, ChatRequest, ChatStream, ChatUsage};
use crate::models::{LoadOptions, LoadedModel, Model};
use crate::timings::Recorder;
use crate::tokenizer::{HfTokenizer, Tokenizer};
use crate::{Error, ModelInfo, Result};

/// The worker thread's stack: building a step graph recurses deeply.
const WORKER_STACK: usize = 32 * 1024 * 1024;

/// A model loaded on a device, with its KV cache: what the generation loop drives.
pub(crate) trait Engine {
    /// The most tokens the cache holds.
    fn capacity(&self) -> usize;

    /// The tokens in the cache.
    fn len(&self) -> usize;

    /// Brings the cache up to `prompt` and returns its last token's logits, and how many
    /// of `prompt`'s tokens were already in the cache. At least one token runs.
    fn prefill(&mut self, prompt: &[u32]) -> anyhow::Result<(Vec<f32>, usize)>;

    /// Runs `token` at the end of the cache and returns its logits.
    fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>>;

    /// The token to generate from `logits`.
    fn pick(&self, logits: &[f32]) -> u32;

    /// Called when a reply fails after its prompt ran. An engine whose cache a later
    /// request can't safely extend clears it here.
    fn abandon(&mut self) {}
}

/// How a model's conversations are written as tokens, and its output read back.
pub(crate) trait ChatFormat: Send + Sync + 'static {
    /// What [`Self::reply`] needs from the request, carried to the worker.
    type Plan: Send + 'static;

    /// The request's prompt tokens, and its plan. Runs on the caller's thread, so a bad
    /// request fails before it waits for the worker.
    fn prepare(&self, request: &ChatRequest) -> Result<(Vec<u32>, Self::Plan)>;

    /// The reader of the reply `plan` asked for.
    fn reply<'a>(&'a self, plan: Self::Plan) -> Box<dyn Reply + 'a>;
}

/// Turns a reply's tokens, as they are generated, into chat events.
pub(crate) trait Reply {
    /// Takes the next generated token. Returns the events it completes, and whether the
    /// reply is over (an end-of-turn token, a stop string, ...).
    fn push(&mut self, token: u32) -> Result<(Vec<ChatEvent>, bool)>;

    /// The events that end the reply, its finish among them. `hit_limit` is whether
    /// generation ran out of tokens.
    fn finish(self: Box<Self>, hit_limit: bool) -> Vec<ChatEvent>;
}

/// Who a model is, for [`ModelInfo`] and its capabilities.
pub(crate) struct Served {
    /// The context when [`LoadOptions::context_length`] is not given.
    pub default_context: u32,
    /// [`ModelInfo::owned_by`].
    pub owned_by: &'static str,
    /// What the model does, given its context length.
    pub capabilities: fn(u32) -> Capabilities,
}

/// Loads `model` and serves it from a worker thread.
///
/// `format` reads the chat template (and anything else the format needs) from the model
/// folder. `start` runs on the worker: it gets the folder, the context length and the
/// options, builds the engine, and hands it to [`Serve::run`], or reports why it
/// couldn't with [`Serve::fail`].
pub(crate) fn load<F, S>(
    model: Model,
    options: &LoadOptions,
    served: Served,
    format: impl FnOnce(&Path) -> Result<F>,
    start: S,
) -> Result<LoadedModel>
where
    F: ChatFormat,
    S: FnOnce(Serve<F>, &Path, usize, &LoadOptions) + Send + 'static,
{
    let dir = model.prepare(options)?;
    let parameters = model.parameter_count(&dir)?;
    let context = options.context_length_for(model, served.default_context)?;
    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(HfTokenizer::from_file(&dir.join("tokenizer.json"))?);
    let format = Arc::new(format(&dir)?);

    let (jobs, inbox) = mpsc::channel::<Job<F::Plan>>();
    let (ready_tx, ready) = mpsc::sync_channel::<Result<()>>(1);
    let progress = options.clone();
    let serve = Serve {
        ready: ready_tx,
        inbox,
        format: format.clone(),
    };
    let worker = std::thread::Builder::new()
        .name(format!("{model}"))
        .stack_size(WORKER_STACK)
        .spawn(move || {
            let dir: PathBuf = dir;
            start(serve, &dir, context as usize, &progress);
        })
        .map_err(|e| Error::Inference(format!("starting the {model} worker thread: {e}")))?;
    ready.recv().map_err(|_| {
        Error::Inference(format!(
            "the {model} worker stopped while loading (it panicked)"
        ))
    })??;
    options.report("ready");

    let chat = Arc::new(WorkerChat {
        info: ModelInfo {
            id: model.tag().to_owned(),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            owned_by: served.owned_by.to_owned(),
        },
        capabilities: (served.capabilities)(context),
        capacity: context as usize,
        format,
        jobs,
        worker: Some(worker),
    });
    Ok(LoadedModel::from_chat(chat)
        .with_model(model)
        .with_parameters(parameters)
        .with_tokenizer(tokenizer))
}

/// A request for the worker.
struct Job<P> {
    /// When the request was accepted, so its timings include waiting for the worker.
    accepted: Instant,
    prompt: Vec<u32>,
    plan: P,
    /// Most tokens to generate; `None` is whatever the context leaves.
    max_tokens: Option<usize>,
    started: oneshot::Sender<Result<()>>,
    events: async_mpsc::UnboundedSender<Result<ChatEvent>>,
}

/// The worker's end of [`load`]: reports whether loading worked, then serves requests.
pub(crate) struct Serve<F: ChatFormat> {
    ready: mpsc::SyncSender<Result<()>>,
    inbox: mpsc::Receiver<Job<F::Plan>>,
    format: Arc<F>,
}

impl<F: ChatFormat> Serve<F> {
    /// Reports that loading failed with `e`, which [`load`] returns.
    pub(crate) fn fail(self, e: Error) {
        let _ = self.ready.send(Err(e));
    }

    /// Reports the model ready, then answers requests with `engine` until every handle to
    /// the model is dropped.
    pub(crate) fn run(self, engine: &mut dyn Engine) {
        let _ = self.ready.send(Ok(()));
        for job in self.inbox {
            answer(engine, &*self.format, job);
        }
    }
}

/// Answers `job`, streaming its events. A client that goes away stops the generation.
fn answer<F: ChatFormat>(engine: &mut dyn Engine, format: &F, job: Job<F::Plan>) {
    let Job {
        accepted,
        prompt,
        plan,
        max_tokens,
        started,
        events,
    } = job;
    let mut timings = Recorder::accepted_at(accepted);
    timings.begin_prompt();
    let (mut logits, cached) = match engine.prefill(&prompt) {
        Ok(r) => r,
        Err(e) => {
            let _ = started.send(Err(Error::Inference(format!("{e:#}"))));
            return;
        }
    };
    timings.end_prompt(prompt.len() - cached, cached);
    if started.send(Ok(())).is_err() {
        return;
    }

    let room = engine.capacity() - engine.len();
    let limit = max_tokens.map_or(room, |n| n.min(room));
    let mut reply = format.reply(plan);
    let mut generated = 0usize;
    let send = |e: Result<ChatEvent>| events.unbounded_send(e).is_ok();
    let outcome = loop {
        let tok = engine.pick(&logits);
        timings.token();
        generated += 1;
        let (out, done) = match reply.push(tok) {
            Ok(r) => r,
            Err(e) => break Err(e),
        };
        if !out.into_iter().all(|e| send(Ok(e))) {
            // The client went away: stop generating.
            return;
        }
        if done {
            break Ok(false);
        }
        if generated >= limit {
            break Ok(true);
        }
        logits = match engine.step(tok) {
            Ok(l) => l,
            Err(e) => break Err(Error::Inference(format!("{e:#}"))),
        };
    };
    match outcome {
        Ok(hit_limit) => {
            for e in reply.finish(hit_limit) {
                send(Ok(e));
            }
            send(Ok(ChatEvent::Timings(timings.finish())));
            send(Ok(ChatEvent::Usage(ChatUsage {
                prompt_tokens: count(prompt.len()),
                completion_tokens: count(generated),
                cached_prompt_tokens: count(cached),
                ..ChatUsage::default()
            })));
        }
        Err(e) => {
            engine.abandon();
            send(Err(e));
        }
    }
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// A model served by its worker thread.
struct WorkerChat<F: ChatFormat> {
    info: ModelInfo,
    capabilities: Capabilities,
    /// The context length: a prompt must leave room in it for a reply.
    capacity: usize,
    format: Arc<F>,
    jobs: mpsc::Sender<Job<F::Plan>>,
    /// The worker thread, joined when the last handle goes.
    worker: Option<std::thread::JoinHandle<()>>,
}

impl<F: ChatFormat> Drop for WorkerChat<F> {
    /// Closes the job channel, which ends the worker, and waits for it to free the device.
    /// Without the wait, a process that drops the model and exits races the worker's
    /// cleanup against the driver's own shutdown.
    fn drop(&mut self) {
        let (closed, _) = mpsc::channel();
        drop(std::mem::replace(&mut self.jobs, closed));
        if let Some(worker) = self.worker.take() {
            // A worker that panicked has nothing left to free.
            let _ = worker.join();
        }
    }
}

impl<F: ChatFormat> ChatModel for WorkerChat<F> {
    fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn capabilities(&self) -> Capabilities {
        self.capabilities.clone()
    }

    fn chat(&self, request: ChatRequest) -> BoxFuture<'_, Result<ChatStream>> {
        Box::pin(async move {
            let accepted = Instant::now();
            let (prompt, plan) = self.format.prepare(&request)?;
            if prompt.len() >= self.capacity {
                return Err(Error::InvalidRequest(format!(
                    "the conversation is {} tokens, which leaves no room for a reply in the \
                     model's {}-token context; shorten it or load the model with a longer \
                     context",
                    prompt.len(),
                    self.capacity
                )));
            }
            let (started, on_start) = oneshot::channel();
            let (events, stream) = async_mpsc::unbounded();
            self.jobs
                .send(Job {
                    accepted,
                    prompt,
                    plan,
                    max_tokens: request.max_completion_tokens.map(|n| n as usize),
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

impl<F: ChatFormat> WorkerChat<F> {
    fn stopped(&self) -> Error {
        Error::Inference(format!(
            "the {} worker thread has stopped (it panicked); reload the model",
            self.info.id
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::chat::{ChatCompletion, ChatFinishReason, Delta, Message, collect};

    /// Generates a fixed script of tokens, whatever it is given. Its logits are the
    /// token it means, and its cache is every token it has run.
    struct Scripted {
        capacity: usize,
        script: Vec<u32>,
        next: usize,
        cache: Vec<u32>,
        /// The step that fails, counted from the first after the prompt.
        fail_at: Option<usize>,
        abandoned: Arc<AtomicBool>,
    }

    impl Engine for Scripted {
        fn capacity(&self) -> usize {
            self.capacity
        }

        fn len(&self) -> usize {
            self.cache.len()
        }

        fn prefill(&mut self, prompt: &[u32]) -> anyhow::Result<(Vec<f32>, usize)> {
            let cached = self
                .cache
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count();
            self.cache = prompt.to_vec();
            self.next = 0;
            Ok((vec![self.script[0] as f32], cached))
        }

        fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
            self.cache.push(token);
            self.next += 1;
            if self.fail_at == Some(self.next) {
                anyhow::bail!("step {} failed", self.next);
            }
            Ok(vec![self.script[self.next] as f32])
        }

        fn pick(&self, logits: &[f32]) -> u32 {
            logits[0] as u32
        }

        fn abandon(&mut self) {
            self.abandoned.store(true, Ordering::SeqCst);
        }
    }

    /// A token per message for prompts; replies are the tokens' numbers, ended by 0.
    struct Numbers;

    impl ChatFormat for Numbers {
        type Plan = ();

        fn prepare(&self, request: &ChatRequest) -> Result<(Vec<u32>, ())> {
            Ok((
                (0..request.messages.len() as u32)
                    .map(|i| 100 + i)
                    .collect(),
                (),
            ))
        }

        fn reply<'a>(&'a self, (): ()) -> Box<dyn Reply + 'a> {
            Box::new(NumberReply)
        }
    }

    struct NumberReply;

    impl Reply for NumberReply {
        fn push(&mut self, token: u32) -> Result<(Vec<ChatEvent>, bool)> {
            let delta = ChatEvent::Delta {
                index: 0,
                delta: Delta {
                    content: Some(token.to_string()),
                    ..Delta::default()
                },
            };
            Ok((vec![delta], token == 0))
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

    /// The script `5 6 0 7`, served with room for `capacity` tokens.
    fn served(capacity: usize, fail_at: Option<usize>) -> (WorkerChat<Numbers>, Arc<AtomicBool>) {
        let abandoned = Arc::new(AtomicBool::new(false));
        let mut engine = Scripted {
            capacity,
            script: vec![5, 6, 0, 7],
            next: 0,
            cache: Vec::new(),
            fail_at,
            abandoned: abandoned.clone(),
        };
        let format = Arc::new(Numbers);
        let (jobs, inbox) = mpsc::channel();
        let (ready_tx, ready) = mpsc::sync_channel(1);
        let serve = Serve {
            ready: ready_tx,
            inbox,
            format: format.clone(),
        };
        let worker = std::thread::spawn(move || serve.run(&mut engine));
        ready.recv().expect("the worker starts").expect("serving");
        let chat = WorkerChat {
            info: ModelInfo {
                id: "scripted".into(),
                created: 0,
                owned_by: "test".into(),
            },
            capabilities: Capabilities::default(),
            capacity,
            format,
            jobs,
            worker: Some(worker),
        };
        (chat, abandoned)
    }

    fn request(messages: usize, max_tokens: Option<u32>) -> ChatRequest {
        ChatRequest {
            messages: (0..messages)
                .map(|i| Message::user(format!("{i}")))
                .collect(),
            max_completion_tokens: max_tokens,
            ..ChatRequest::default()
        }
    }

    async fn ask(chat: &WorkerChat<Numbers>, request: ChatRequest) -> Result<ChatCompletion> {
        let stream = chat.chat(request).await?;
        collect("scripted", 1, stream).await
    }

    #[tokio::test]
    async fn test_a_reply_runs_until_the_format_ends_it() {
        let (chat, _) = served(64, None);
        let done = ask(&chat, request(2, None)).await.expect("a reply");
        let choice = &done.choices[0];
        assert_eq!(choice.message.content.as_deref(), Some("560"));
        assert_eq!(choice.finish_reason, ChatFinishReason::Stop);
        assert_eq!(done.usage.prompt_tokens, 2);
        assert_eq!(done.usage.completion_tokens, 3);
        assert!(done.timings.is_some(), "every reply reports its timings");
    }

    #[tokio::test]
    async fn test_max_completion_tokens_ends_a_reply_at_its_length() {
        let (chat, _) = served(64, None);
        let done = ask(&chat, request(2, Some(2))).await.expect("a reply");
        assert_eq!(done.choices[0].message.content.as_deref(), Some("56"));
        assert_eq!(done.choices[0].finish_reason, ChatFinishReason::Length);
    }

    #[tokio::test]
    async fn test_the_context_left_after_the_prompt_bounds_a_reply() {
        let (chat, _) = served(4, None);
        let done = ask(&chat, request(2, None)).await.expect("a reply");
        assert_eq!(done.choices[0].message.content.as_deref(), Some("56"));
        assert_eq!(done.choices[0].finish_reason, ChatFinishReason::Length);
    }

    #[tokio::test]
    async fn test_a_prompt_that_fills_the_context_is_refused() {
        let (chat, _) = served(2, None);
        let err = ask(&chat, request(2, None)).await.expect_err("no room");
        assert!(
            matches!(&err, Error::InvalidRequest(m) if m.contains("2-token context")),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_a_failed_step_ends_the_reply_with_its_error_and_abandons_the_cache() {
        let (chat, abandoned) = served(64, Some(1));
        let err = ask(&chat, request(2, None))
            .await
            .expect_err("the step fails");
        assert!(err.to_string().contains("step 1 failed"), "{err}");
        assert!(abandoned.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_usage_counts_the_prompt_tokens_the_engine_kept() {
        let (chat, _) = served(64, None);
        ask(&chat, request(2, None)).await.expect("a first reply");
        let done = ask(&chat, request(3, None)).await.expect("a second reply");
        assert_eq!(done.usage.prompt_tokens, 3);
        assert_eq!(done.usage.cached_prompt_tokens, 2);
    }
}
