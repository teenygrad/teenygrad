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

    /// Readies the engine to check drafted tokens ([`Self::verify`] and
    /// [`Self::truncate`]) and to keep the hidden states of `hidden_layers` (decoder
    /// layers' outputs, counted from 0) for [`Self::hidden_states`]. Returns the most
    /// tokens one check may run: 0 for an engine that can't check drafts or keep those
    /// layers, which serves without speculation. Called once, when a [`SpecDecoder`] is
    /// attached, with its [`SpecDecoder::hidden_layers`].
    fn start_verifying(&mut self, hidden_layers: &[usize]) -> usize {
        let _ = hidden_layers;
        0
    }

    /// Runs `tokens` at the end of the cache in one step and returns every token's logits,
    /// in order: row `i` is the prediction for the token after `tokens[i]`.
    fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        anyhow::bail!(
            "this engine can't check {} drafted tokens: it can't verify",
            tokens.len()
        )
    }

    /// Takes the cache back to `len` tokens, within the latest [`Self::verify`]: how
    /// rejected drafts are dropped.
    fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
        anyhow::bail!("this engine can't truncate its cache to {len} tokens")
    }

    /// The hidden states, of the layers [`Self::start_verifying`] was given, of the tokens
    /// the latest [`Self::prefill`], [`Self::step`] or [`Self::verify`] ran: a row per
    /// token, oldest first, for drafters that read the target model's features (MTP,
    /// DFlash, EAGLE-3). A step's and a check's cover every token they ran; a prefill's
    /// may cover only its last tokens (an engine that runs a prompt in chunks keeps the
    /// last chunk's). [`Self::truncate`] leaves them alone. `None` while no layers are
    /// kept.
    fn hidden_states(&self) -> Option<HiddenStates<'_>> {
        None
    }
}

/// The target model's hidden states for a run of tokens: a row of [`Self::width`] floats
/// per token, oldest first. A row holds each kept layer's output in turn, in the order the
/// drafter asked for them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HiddenStates<'a> {
    width: usize,
    data: &'a [f32],
}

// Engines and drafters that read hidden states come with the drafters (#226, #521, #520,
// #247, #525); until then only the tests build them.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "no engine keeps hidden states yet")
)]
impl<'a> HiddenStates<'a> {
    /// Rows of `width` floats in `data`; `None` unless `data` is whole rows of a nonzero
    /// width.
    pub(crate) fn new(width: usize, data: &'a [f32]) -> Option<Self> {
        (width > 0 && data.len().is_multiple_of(width)).then_some(Self { width, data })
    }

    /// The floats in a row.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// The tokens covered.
    pub(crate) fn rows(&self) -> usize {
        self.data.len() / self.width
    }

    /// Token `i`'s row, if there is one.
    pub(crate) fn row(&self, i: usize) -> Option<&'a [f32]> {
        self.data.chunks_exact(self.width).nth(i)
    }

    /// The first `n` tokens' rows; `None` if there are fewer.
    pub(crate) fn first(&self, n: usize) -> Option<Self> {
        self.data.get(..n * self.width).map(|data| Self {
            width: self.width,
            data,
        })
    }

    /// Every row, one after another.
    pub(crate) fn as_slice(&self) -> &'a [f32] {
        self.data
    }
}

/// A speculative decoder's drafter: proposes tokens for the target model to check in
/// one step, so several can be accepted for the cost of one target step.
///
/// The worker drives it the same way whatever drafts the tokens (n-gram lookup, a draft
/// model, the target's own heads): [`Self::begin`] with the prompt, then for each token
/// picked, [`Self::draft`] the tokens to follow it, which the engine checks against its
/// own picks (greedily). The longest run that matches is kept, the cache is taken back
/// past the first mismatch, and [`Self::accept`] tells the drafter what joined the
/// context. Output is the same as decoding without a drafter; only the speed differs.
///
/// A drafter that reads the target's features names the layers in
/// [`Self::hidden_layers`], and gets their hidden states for every token that joins the
/// context, a row per token, through [`Self::begin`] and [`Self::accept`].
pub(crate) trait SpecDecoder {
    /// The target's layers whose hidden states the drafter reads (decoder layers'
    /// outputs, counted from 0), in the order it wants them in a row. None by default.
    fn hidden_layers(&self) -> &[usize] {
        &[]
    }

    /// A request starts: `prompt` is all in the target's cache. `hidden` covers the last
    /// [`HiddenStates::rows`] of `prompt`'s tokens, those the target ran for it, or fewer;
    /// `None` when no layers are kept.
    fn begin(&mut self, prompt: &[u32], hidden: Option<HiddenStates<'_>>);

    /// Up to `max` tokens to follow `last`, the latest token picked, which is not yet in
    /// the target's cache: every token before it has come through [`Self::begin`] or
    /// [`Self::accept`]. Fewer, or none, is fine.
    fn draft(&mut self, last: u32, max: usize) -> anyhow::Result<Vec<u32>>;

    /// `tokens` joined the context: the token drafted from, then the drafts accepted.
    /// `hidden` has a row for each of them; `None` when no layers are kept.
    fn accept(&mut self, tokens: &[u32], hidden: Option<HiddenStates<'_>>);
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
    /// the model is dropped, speculating with `drafter` when one is given and the engine
    /// can verify drafts.
    pub(crate) fn run(self, engine: &mut dyn Engine, drafter: Option<&mut dyn SpecDecoder>) {
        let mut drafter = drafter.and_then(|d| {
            let most = engine.start_verifying(d.hidden_layers());
            // A check runs the picked token and at least one draft.
            (most >= 2).then_some(Speculation { drafter: d, most })
        });
        let _ = self.ready.send(Ok(()));
        for job in self.inbox {
            answer(engine, drafter.as_mut(), &*self.format, job);
        }
    }
}

/// A drafter, and the most tokens its engine checks at once.
struct Speculation<'a> {
    drafter: &'a mut dyn SpecDecoder,
    most: usize,
}

/// What taking a generated token led to.
enum Next {
    /// Generate another.
    Go,
    /// The reply is over; `hit_limit` is whether it ran out of tokens.
    Done {
        hit_limit: bool,
    },
    /// The client went away.
    Gone,
    Failed(Error),
}

/// The hidden states of the first `n` tokens the engine's latest step or check ran, for
/// the drafter's [`SpecDecoder::accept`].
fn kept_hidden(engine: &dyn Engine, n: usize) -> anyhow::Result<Option<HiddenStates<'_>>> {
    let Some(h) = engine.hidden_states() else {
        return Ok(None);
    };
    match h.first(n) {
        Some(first) => Ok(Some(first)),
        None => anyhow::bail!(
            "the engine kept hidden states for {} tokens, but {n} joined the context",
            h.rows()
        ),
    }
}

/// Answers `job`, streaming its events. A client that goes away stops the generation.
fn answer<F: ChatFormat>(
    engine: &mut dyn Engine,
    mut spec: Option<&mut Speculation<'_>>,
    format: &F,
    job: Job<F::Plan>,
) {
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
    let (logits, cached) = match engine.prefill(&prompt) {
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
    if let Some(s) = spec.as_deref_mut() {
        s.drafter.begin(&prompt, engine.hidden_states());
    }

    let room = engine.capacity() - engine.len();
    let limit = max_tokens.map_or(room, |n| n.min(room));
    let mut reply = format.reply(plan);
    // Read while `take`, which counts it, is alive.
    let generated = std::cell::Cell::new(0usize);
    let send = |e: Result<ChatEvent>| events.unbounded_send(e).is_ok();
    let mut take = |tok: u32, timings: &mut Recorder| -> Next {
        timings.token();
        generated.set(generated.get() + 1);
        let (out, done) = match reply.push(tok) {
            Ok(r) => r,
            Err(e) => return Next::Failed(e),
        };
        if !out.into_iter().all(|e| send(Ok(e))) {
            return Next::Gone;
        }
        if done {
            Next::Done { hit_limit: false }
        } else if generated.get() >= limit {
            Next::Done { hit_limit: true }
        } else {
            Next::Go
        }
    };
    let failed = |e: anyhow::Error| Error::Inference(format!("{e:#}"));

    let mut tok = engine.pick(&logits);
    let outcome = 'generate: loop {
        match take(tok, &mut timings) {
            Next::Go => {}
            Next::Done { hit_limit } => break Ok(hit_limit),
            // The client went away: stop generating.
            Next::Gone => return,
            Next::Failed(e) => break Err(e),
        }
        if let Some(s) = spec.as_deref_mut() {
            // Room for the drafts and the token after them, in the reply, the cache and
            // one check.
            let left = limit - generated.get();
            let most = left
                .min(engine.capacity() - engine.len())
                .min(s.most)
                .saturating_sub(1);
            let mut drafts = match s.drafter.draft(tok, most) {
                Ok(d) => d,
                Err(e) => break Err(Error::Inference(format!("drafting: {e:#}"))),
            };
            drafts.truncate(most);
            if !drafts.is_empty() {
                let start = engine.len();
                let mut run = Vec::with_capacity(1 + drafts.len());
                run.push(tok);
                run.extend_from_slice(&drafts);
                let rows = match engine.verify(&run) {
                    Ok(r) => r,
                    Err(e) => break Err(failed(e)),
                };
                let kept = drafts
                    .iter()
                    .zip(&rows)
                    .take_while(|(d, row)| engine.pick(row) == **d)
                    .count();
                let hidden = match kept_hidden(engine, 1 + kept) {
                    Ok(h) => h,
                    Err(e) => break Err(failed(e)),
                };
                s.drafter.accept(&run[..1 + kept], hidden);
                if let Err(e) = engine.truncate(start + 1 + kept) {
                    break Err(failed(e));
                }
                timings.drafted(drafts.len(), kept);
                for &d in &drafts[..kept] {
                    match take(d, &mut timings) {
                        Next::Go => {}
                        Next::Done { hit_limit } => break 'generate Ok(hit_limit),
                        Next::Gone => return,
                        Next::Failed(e) => break 'generate Err(e),
                    }
                }
                tok = engine.pick(&rows[kept]);
                continue;
            }
        }
        let logits = match engine.step(tok) {
            Ok(l) => l,
            Err(e) => break Err(failed(e)),
        };
        if let Some(s) = spec.as_deref_mut() {
            match kept_hidden(engine, 1) {
                Ok(hidden) => s.drafter.accept(&[tok], hidden),
                Err(e) => break Err(failed(e)),
            }
        }
        tok = engine.pick(&logits);
    };
    match outcome {
        Ok(hit_limit) => {
            for e in reply.finish(hit_limit) {
                send(Ok(e));
            }
            send(Ok(ChatEvent::Timings(timings.finish())));
            send(Ok(ChatEvent::Usage(ChatUsage {
                prompt_tokens: count(prompt.len()),
                completion_tokens: count(generated.get()),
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
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::chat::{ChatCompletion, ChatFinishReason, Delta, Message, collect};

    /// Generates a fixed script of tokens, whatever it is given: the token after the
    /// `n`th generated is `script[n]`, so a step and a check of drafts agree. Its logits are
    /// the token it means, and its cache is every token it has run. Its hidden state for
    /// token `t` at layer `l` is `100t + l`.
    struct Scripted {
        capacity: usize,
        script: Vec<u32>,
        prompt_len: usize,
        cache: Vec<u32>,
        /// The step that fails, counted from the first after the prompt.
        fail_at: Option<usize>,
        /// The most tokens a check runs; 0 for an engine that can't check drafts.
        verify_most: usize,
        abandoned: Arc<AtomicBool>,
        /// Steps and checks run, each one pass of the model.
        passes: Arc<AtomicUsize>,
        /// The layers whose hidden states it can keep.
        layers: usize,
        /// The layers it keeps.
        kept: Vec<usize>,
        /// The kept hidden states of the tokens it ran last.
        hidden: Vec<f32>,
    }

    impl Scripted {
        fn next(&self) -> f32 {
            self.script[self.cache.len() - self.prompt_len] as f32
        }

        /// Keeps the hidden states of `tokens`, run last.
        fn ran(&mut self, tokens: &[u32]) {
            let kept = &self.kept;
            self.hidden = tokens
                .iter()
                .flat_map(|&t| kept.iter().map(move |&l| (100 * t as usize + l) as f32))
                .collect();
        }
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
            self.prompt_len = prompt.len();
            self.ran(prompt);
            Ok((vec![self.next()], cached))
        }

        fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
            self.passes.fetch_add(1, Ordering::SeqCst);
            self.cache.push(token);
            self.ran(&[token]);
            let n = self.cache.len() - self.prompt_len;
            if self.fail_at == Some(n) {
                anyhow::bail!("step {n} failed");
            }
            Ok(vec![self.next()])
        }

        fn pick(&self, logits: &[f32]) -> u32 {
            logits[0] as u32
        }

        fn abandon(&mut self) {
            self.abandoned.store(true, Ordering::SeqCst);
        }

        fn start_verifying(&mut self, hidden_layers: &[usize]) -> usize {
            if hidden_layers.iter().any(|&l| l >= self.layers) {
                return 0;
            }
            self.kept = hidden_layers.to_vec();
            self.verify_most
        }

        fn hidden_states(&self) -> Option<HiddenStates<'_>> {
            HiddenStates::new(self.kept.len(), &self.hidden)
        }

        fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
            assert!(tokens.len() <= self.verify_most, "{tokens:?} in one check");
            self.passes.fetch_add(1, Ordering::SeqCst);
            let mut rows = Vec::new();
            for &t in tokens {
                self.cache.push(t);
                rows.push(vec![self.next()]);
            }
            self.ran(tokens);
            Ok(rows)
        }

        fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
            assert!(len <= self.cache.len());
            self.cache.truncate(len);
            Ok(())
        }
    }

    /// The tokens a drafter was given hidden states for, with them.
    type Seen = Arc<Mutex<Vec<(u32, Vec<f32>)>>>;

    /// Drafts from its own guess at the script: the drafts after the `n`th generated token
    /// are `guess[n + 1..]`. Reads the hidden states of `layers`, and records each token
    /// it is given a row for, with the row.
    struct Guesser {
        guess: Vec<u32>,
        context: Vec<u32>,
        prompt_len: usize,
        layers: Vec<usize>,
        seen: Seen,
    }

    impl Guesser {
        /// Records the rows in `hidden`, which are the last of `tokens`'.
        fn see(&self, tokens: &[u32], hidden: Option<HiddenStates<'_>>) {
            let Some(h) = hidden else { return };
            assert_eq!(h.width(), self.layers.len());
            let tokens = &tokens[tokens.len() - h.rows()..];
            let mut seen = self.seen.lock().expect("the record");
            for (i, &t) in tokens.iter().enumerate() {
                seen.push((t, h.row(i).expect("a row per token").to_vec()));
            }
        }
    }

    impl SpecDecoder for Guesser {
        fn hidden_layers(&self) -> &[usize] {
            &self.layers
        }

        fn begin(&mut self, prompt: &[u32], hidden: Option<HiddenStates<'_>>) {
            self.see(prompt, hidden);
            self.context = prompt.to_vec();
            self.prompt_len = prompt.len();
        }

        fn draft(&mut self, _last: u32, max: usize) -> anyhow::Result<Vec<u32>> {
            let n = self.context.len() - self.prompt_len;
            Ok(self.guess.iter().skip(n + 1).take(max).copied().collect())
        }

        fn accept(&mut self, tokens: &[u32], hidden: Option<HiddenStates<'_>>) {
            if let Some(h) = hidden {
                assert_eq!(h.rows(), tokens.len(), "a row per token accepted");
            }
            self.see(tokens, hidden);
            self.context.extend_from_slice(tokens);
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

    /// How [`served_with`] serves.
    struct Setup {
        capacity: usize,
        script: Vec<u32>,
        fail_at: Option<usize>,
        verify_most: usize,
        /// The drafter's guess at the script; `None` for no drafter.
        guess: Option<Vec<u32>>,
        /// The layers whose hidden states the engine can keep.
        engine_layers: usize,
        /// The layers whose hidden states the drafter reads.
        drafter_layers: Vec<usize>,
    }

    impl Default for Setup {
        fn default() -> Self {
            Self {
                capacity: 64,
                script: vec![5, 6, 0, 7],
                fail_at: None,
                verify_most: 0,
                guess: None,
                engine_layers: 4,
                drafter_layers: Vec::new(),
            }
        }
    }

    struct Served {
        chat: WorkerChat<Numbers>,
        abandoned: Arc<AtomicBool>,
        passes: Arc<AtomicUsize>,
        /// The tokens the drafter was given hidden states for, with them.
        seen: Seen,
    }

    fn served_with(setup: Setup) -> Served {
        let abandoned = Arc::new(AtomicBool::new(false));
        let passes = Arc::new(AtomicUsize::new(0));
        let mut engine = Scripted {
            capacity: setup.capacity,
            script: setup.script,
            prompt_len: 0,
            cache: Vec::new(),
            fail_at: setup.fail_at,
            verify_most: setup.verify_most,
            abandoned: abandoned.clone(),
            passes: passes.clone(),
            layers: setup.engine_layers,
            kept: Vec::new(),
            hidden: Vec::new(),
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drafter = setup.guess.map(|guess| Guesser {
            guess,
            context: Vec::new(),
            prompt_len: 0,
            layers: setup.drafter_layers,
            seen: seen.clone(),
        });
        let format = Arc::new(Numbers);
        let (jobs, inbox) = mpsc::channel();
        let (ready_tx, ready) = mpsc::sync_channel(1);
        let serve = Serve {
            ready: ready_tx,
            inbox,
            format: format.clone(),
        };
        let worker = std::thread::spawn(move || {
            serve.run(
                &mut engine,
                drafter.as_mut().map(|d| d as &mut dyn SpecDecoder),
            )
        });
        ready.recv().expect("the worker starts").expect("serving");
        let chat = WorkerChat {
            info: ModelInfo {
                id: "scripted".into(),
                created: 0,
                owned_by: "test".into(),
            },
            capabilities: Capabilities::default(),
            capacity: setup.capacity,
            format,
            jobs,
            worker: Some(worker),
        };
        Served {
            chat,
            abandoned,
            passes,
            seen,
        }
    }

    /// The script `5 6 0 7`, served with room for `capacity` tokens.
    fn served(capacity: usize, fail_at: Option<usize>) -> (WorkerChat<Numbers>, Arc<AtomicBool>) {
        let s = served_with(Setup {
            capacity,
            fail_at,
            ..Setup::default()
        });
        (s.chat, s.abandoned)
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

    /// A script the drafter mostly guesses: it gets `8` wrong. The `7` after the end is
    /// what a check of drafts up to the end predicts next.
    fn speculating(guess: Option<Vec<u32>>, verify_most: usize) -> Served {
        served_with(Setup {
            script: vec![5, 6, 7, 8, 9, 0, 7],
            verify_most,
            guess,
            ..Setup::default()
        })
    }

    #[tokio::test]
    async fn test_speculation_gives_the_same_reply_in_fewer_passes() {
        let plain = speculating(None, 0);
        let alone = ask(&plain.chat, request(2, None)).await.expect("a reply");
        let spec = speculating(Some(vec![5, 6, 7, 3, 9, 0]), 4);
        let sped = ask(&spec.chat, request(2, None)).await.expect("a reply");

        assert_eq!(alone.choices[0].message.content.as_deref(), Some("567890"));
        assert_eq!(sped.choices, alone.choices);
        assert_eq!(sped.usage, alone.usage);
        // After 5: drafts 6 7 3, of which 6 7 are kept and 8 replaces 3. After 8:
        // drafts 9 0, both kept. Two checks where plain decoding takes five steps.
        let t = sped.timings.expect("timings");
        assert_eq!((t.draft_tokens, t.accepted_draft_tokens), (5, 4));
        assert_eq!(t.generated_tokens, 6);
        assert_eq!(plain.passes.load(Ordering::SeqCst), 5);
        assert_eq!(spec.passes.load(Ordering::SeqCst), 2);
        let t = alone.timings.expect("timings");
        assert_eq!((t.draft_tokens, t.accepted_draft_tokens), (0, 0));
    }

    #[tokio::test]
    async fn test_a_drafter_is_unused_when_its_engine_cannot_verify() {
        let spec = speculating(Some(vec![5, 6, 7, 8, 9, 0]), 0);
        let done = ask(&spec.chat, request(2, None)).await.expect("a reply");
        assert_eq!(done.choices[0].message.content.as_deref(), Some("567890"));
        assert_eq!(done.timings.expect("timings").draft_tokens, 0);
        assert_eq!(spec.passes.load(Ordering::SeqCst), 5);
    }

    #[tokio::test]
    async fn test_drafts_never_run_past_the_reply_s_token_limit() {
        let spec = speculating(Some(vec![5, 6, 7, 8, 9, 0]), 16);
        let done = ask(&spec.chat, request(2, Some(3))).await.expect("a reply");
        assert_eq!(done.choices[0].message.content.as_deref(), Some("567"));
        assert_eq!(done.choices[0].finish_reason, ChatFinishReason::Length);
        // After 5, room for two more tokens: one draft, and the token after it.
        assert_eq!(done.timings.expect("timings").draft_tokens, 1);
    }

    /// Serves `5 6 7 8 9 0`, guessing `5 6 7 3`: one check keeps `6 7`, then nothing is
    /// left to draft, so `8` and `9` each take a step.
    fn reading_layers(engine_layers: usize, drafter_layers: Vec<usize>) -> Served {
        served_with(Setup {
            script: vec![5, 6, 7, 8, 9, 0, 7],
            verify_most: 4,
            guess: Some(vec![5, 6, 7, 3]),
            engine_layers,
            drafter_layers,
            ..Setup::default()
        })
    }

    #[tokio::test]
    async fn test_a_drafter_gets_the_hidden_states_of_every_token_in_the_context() {
        let spec = reading_layers(4, vec![3, 0]);
        let done = ask(&spec.chat, request(2, None)).await.expect("a reply");
        assert_eq!(done.choices[0].message.content.as_deref(), Some("567890"));
        assert_eq!(done.timings.expect("timings").draft_tokens, 3);

        let seen = spec.seen.lock().expect("the record").clone();
        let tokens: Vec<u32> = seen.iter().map(|(t, _)| *t).collect();
        // The prompt, the check's 5 6 7, then 8 and 9 a step each; 0 ends the reply
        // without running.
        assert_eq!(tokens, [100, 101, 5, 6, 7, 8, 9]);
        for (t, row) in &seen {
            let t = *t as f32;
            assert_eq!(row, &[100.0 * t + 3.0, 100.0 * t], "token {t}'s row");
        }
    }

    #[tokio::test]
    async fn test_a_drafter_is_unused_when_its_engine_cannot_keep_its_layers() {
        let spec = reading_layers(4, vec![4]);
        let done = ask(&spec.chat, request(2, None)).await.expect("a reply");
        assert_eq!(done.choices[0].message.content.as_deref(), Some("567890"));
        assert_eq!(done.timings.expect("timings").draft_tokens, 0);
        assert_eq!(spec.passes.load(Ordering::SeqCst), 5);
        assert!(spec.seen.lock().expect("the record").is_empty());
    }

    #[test]
    fn test_hidden_states_are_split_into_rows_of_their_width() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let h = HiddenStates::new(2, &data).expect("whole rows");
        assert_eq!(h.rows(), 3);
        assert_eq!(h.row(1), Some(&[3.0, 4.0][..]));
        assert_eq!(h.row(3), None);
        assert_eq!(h.first(2).map(|f| f.as_slice()), Some(&data[..4]));
        assert_eq!(h.first(4), None);
        assert_eq!(HiddenStates::new(4, &data), None);
        assert_eq!(HiddenStates::new(0, &data), None);
    }
}
