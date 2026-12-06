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

//! Concurrent requests, for an engine with several sequence slots
//! ([`ServeEngine::batch_slots`]). Each request takes a slot ("lane") for its
//! conversation, and the replying requests step together through
//! [`ServeEngine::decode_batch`], which reads the weights once for all of them. A
//! request replying alone drafts and verifies as [`Worker::generate`] does.
//!
//! A lane keeps its tokens after its request ends, so a conversation's next turn (or
//! a request sharing its start) continues where it stopped. Prompts are read a piece
//! at a time between decode steps, so a long prompt holds the replies back by a piece
//! rather than by all of it.

use std::collections::VecDeque;
use std::sync::mpsc;

use futures::channel::mpsc as async_mpsc;

use super::{
    ChatEvent, ChatFinishReason, ChatUsage, Error, Job, Parser, Result, ServeEngine, THINK_END,
    Worker, argmax, count,
};

/// Prompt tokens read between decode steps while others are replying: each piece
/// holds them back, so it is short. Alone, a prompt goes in the engine's own pieces.
const SHARED_PIECE: usize = 512;

/// A slot of the engine and the tokens its caches hold.
struct Lane {
    cached: Vec<u32>,
    busy: bool,
    /// When it last took a request, for picking which free lane to reuse.
    used: u64,
}

/// A request in a lane: reading its prompt, then replying.
struct Req {
    events: async_mpsc::UnboundedSender<Result<ChatEvent>>,
    lane: usize,
    prompt: Vec<u32>,
    reused: usize,
    /// The token to emit next (the model's pick), once the prompt is read.
    next: Option<u32>,
    out: Vec<u32>,
    parser: Parser,
    limit: usize,
    think_cap: Option<usize>,
    close: Vec<u32>,
    /// Drafts the last verify read and found right, each with the pick after it.
    queued: VecDeque<(u32, u32)>,
    /// The pipeline group reading its token (and drafts) now.
    flight: Option<Flight>,
    /// The prompt's images, embedded as their rows come up.
    images: Vec<std::sync::Arc<Vec<u8>>>,
    done: bool,
}

/// A request's step in a pipeline group, its picks not back yet.
struct Flight {
    group: usize,
    token: u32,
    drafts: Vec<u32>,
}

/// Turns of an engine that [pipelines](ServeEngine::pipelines): the replying
/// requests split into two groups that take turns, each GPU working on one while
/// the other works on the other.
struct Pipe {
    turn: usize,
}

/// What a replying request reads in a decode step.
enum Feed {
    /// Its token: the draft the last verify read already, or one to read now.
    One(u32),
    /// Several (the reasoning's close appended), read on their own.
    Many(Vec<u32>),
}

/// Runs the worker's requests concurrently over `slots` lanes until every handle is
/// dropped.
pub(super) fn serve<E: ServeEngine>(mut w: Worker<E>, slots: usize, inbox: mpsc::Receiver<Job>) {
    let mut lanes: Vec<Lane> = (0..slots)
        .map(|_| Lane {
            cached: Vec::new(),
            busy: false,
            used: 0,
        })
        .collect();
    let mut waiting: VecDeque<Job> = VecDeque::new();
    let mut reqs: Vec<Req> = Vec::new();
    let mut clock = 0u64;
    let mut pipe = w.engine().pipelines().then_some(Pipe { turn: 0 });
    loop {
        // New requests: wait for one when there is nothing else to do.
        if reqs.is_empty() && waiting.is_empty() {
            match inbox.recv() {
                Ok(job) => waiting.push_back(job),
                Err(_) => return,
            }
        }
        while let Ok(job) = inbox.try_recv() {
            waiting.push_back(job);
        }
        while lanes.iter().any(|l| !l.busy) {
            let Some(job) = waiting.pop_front() else {
                break;
            };
            clock += 1;
            if let Some(r) = admit(&mut w, &mut lanes, job, clock) {
                reqs.push(r);
            }
        }
        // A piece of one prompt, then a decode step of every replying request.
        let replying = reqs.iter().any(|r| r.next.is_some() || r.flight.is_some());
        if let Some(r) = reqs
            .iter_mut()
            .find(|r| r.next.is_none() && r.flight.is_none())
        {
            let piece = if replying {
                SHARED_PIECE
            } else {
                w.engine().piece()
            };
            if let Err(e) = prefill(&mut w, &mut lanes, r, piece, !replying) {
                end_with(&mut lanes, r, &Error::Inference(format!("{e:#}")));
            }
        }
        step(&mut w, &mut lanes, &mut reqs, pipe.as_mut());
        reqs.retain(|r| !r.done);
    }
}

/// Starts `job` in a free lane: the one whose tokens its prompt continues furthest,
/// else an empty one, else the one used longest ago. None when it ends at once.
fn admit<E: ServeEngine>(
    w: &mut Worker<E>,
    lanes: &mut [Lane],
    job: Job,
    clock: u64,
) -> Option<Req> {
    if job.events.is_closed() {
        eprintln!("skipped a request whose client left");
        return None;
    }
    let prompt = match w.prompt(&job) {
        Ok(p) => p,
        Err(e) => {
            let _ = job.started.send(Err(e));
            return None;
        }
    };
    let close = match job.think_cap.filter(|_| job.reasoning) {
        Some(_) => match w.tok.inner().encode(format!("\n{THINK_END}\n\n"), false) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                let msg = format!("tokenizing {THINK_END}: {e}");
                let _ = job.started.send(Err(Error::Inference(msg)));
                return None;
            }
        },
        None => Vec::new(),
    };
    let extends = |t: &[u32]| prompt.len() > t.len() && prompt.starts_with(t);
    let free = || lanes.iter().enumerate().filter(|(_, l)| !l.busy);
    let lane = free()
        .filter(|(_, l)| !l.cached.is_empty() && extends(&l.cached))
        .max_by_key(|(_, l)| l.cached.len())
        .or_else(|| free().min_by_key(|(_, l)| (!l.cached.is_empty(), l.used)))
        .map(|(i, _)| i)?;
    let l = &mut lanes[lane];
    let reused = if extends(&l.cached) {
        l.cached.len()
    } else {
        if !l.cached.is_empty() {
            eprintln!(
                "lane {lane}: the prompt ({} tokens) does not continue its {} cached tokens",
                prompt.len(),
                l.cached.len()
            );
        }
        l.cached.clear();
        0
    };
    l.busy = true;
    l.used = clock;
    let room = w.max.saturating_sub(prompt.len());
    let _ = job.started.send(Ok(()));
    Some(Req {
        events: job.events,
        lane,
        reused,
        next: None,
        out: Vec::new(),
        parser: Parser::new(job.reasoning, w.dialect.tools, &job.tools),
        limit: job.max_tokens.map_or(room, |m| (m as usize).min(room)),
        think_cap: job.think_cap.filter(|_| job.reasoning),
        close,
        queued: VecDeque::new(),
        flight: None,
        images: job.images.clone(),
        done: false,
        prompt,
    })
}

/// Reads up to `piece` more of `r`'s prompt into its lane; its first pick once all of
/// it is read. `alone` (nothing replying, so the next work is this prompt's next piece)
/// feeds pieces before the last without their logits, leaving the GPUs running.
fn prefill<E: ServeEngine>(
    w: &mut Worker<E>,
    lanes: &mut [Lane],
    r: &mut Req,
    piece: usize,
    alone: bool,
) -> anyhow::Result<()> {
    let lane = &mut lanes[r.lane];
    if r.events.is_closed() {
        eprintln!(
            "stopped reading a prompt at {} of {} tokens: the client left",
            lane.cached.len(),
            r.prompt.len()
        );
        lane.busy = false;
        r.done = true;
        return Ok(());
    }
    let e = w.engine();
    e.select(r.lane)?;
    if lane.cached.is_empty() {
        e.reset()?;
    }
    let from = lane.cached.len();
    let part = &r.prompt[from..(from + piece).min(r.prompt.len())];
    // The images whose rows this piece reads go through the vision tower first.
    let mut seen = Vec::new();
    for &t in part {
        if !e.is_image(t) || seen.contains(&t) {
            continue;
        }
        seen.push(t);
        let bytes = r
            .images
            .iter()
            .find(|b| e.image_tokens(b).is_ok_and(|(id, _)| id == t))
            .ok_or_else(|| anyhow::anyhow!("the bytes of image {t:#x} are missing"))?;
        e.embed_image(t, bytes)?;
    }
    if alone && from + part.len() < r.prompt.len() {
        e.feed(part)?;
        lane.cached.extend_from_slice(part);
        return Ok(());
    }
    let logits = e.forward(part)?;
    lane.cached.extend_from_slice(part);
    if lane.cached.len() == r.prompt.len() {
        r.next = Some(argmax(&logits));
    }
    Ok(())
}

/// One decode step of every replying request: each emits its pick, and those going on
/// read their next token, together or (alone) with drafts.
fn step<E: ServeEngine>(
    w: &mut Worker<E>,
    lanes: &mut [Lane],
    reqs: &mut [Req],
    pipe: Option<&mut Pipe>,
) {
    let drafting = w.engine().batch_drafts();
    // This turn's group: its last step's picks come back, then it takes at most half
    // the replying requests (the rest wait a turn), so the groups stay even.
    let group = pipe.map(|p| {
        let g = p.turn % 2;
        p.turn += 1;
        collect(w, lanes, reqs, g);
        g
    });
    let mut cap = usize::MAX;
    if group.is_some() {
        let replying = reqs
            .iter()
            .filter(|r| !r.done && (r.next.is_some() || r.flight.is_some()))
            .count();
        cap = replying.div_ceil(2);
    }
    let mut feeds: Vec<(usize, Feed)> = Vec::new();
    for (i, r) in reqs.iter_mut().enumerate() {
        if r.next.is_none() {
            continue;
        }
        if cap == 0 {
            continue;
        }
        cap -= 1;
        let Some(mut next) = r.next.take() else {
            continue;
        };
        loop {
            match emit(w, r, next) {
                // A right draft the batch's verify read: taken now, so the request
                // joins this step's batch rather than sitting it out.
                Ok(Some(Feed::One(t)))
                    if drafting && r.queued.front().is_some_and(|&(d, _)| d == t) =>
                {
                    let (_, after) = r.queued.pop_front().expect("checked above");
                    lanes[r.lane].cached.push(t);
                    next = after;
                }
                Ok(Some(feed)) => {
                    feeds.push((i, feed));
                    break;
                }
                Ok(None) => {
                    finish(w, lanes, r);
                    break;
                }
                Err(e) => {
                    end_with(lanes, r, &e);
                    break;
                }
            }
        }
    }
    // Alone: no other reply and no prompt waiting for the engine.
    // The feeding request's own `next` was taken above, so it is left out by index.
    let alone = match feeds.as_slice() {
        [(only, _)] => reqs.iter().enumerate().all(|(i, r)| i == *only || r.done),
        _ => false,
    };
    let mut batch: Vec<(usize, u32)> = Vec::new();
    for (i, feed) in feeds {
        let r = &mut reqs[i];
        let lane = &mut lanes[r.lane];
        let ran = match feed {
            Feed::One(t)
                if r.queued.front().is_some_and(|&(d, _)| d == t) && (alone || drafting) =>
            {
                // Read already, by the last verify.
                let (_, after) = r.queued.pop_front().expect("checked above");
                lane.cached.push(t);
                r.next = Some(after);
                Ok(())
            }
            feed => {
                // Drafts the engine read past this token, or that company would
                // keep from being used: taken back before anything else runs.
                let mut ran = Ok(());
                if !r.queued.is_empty() {
                    let n = r.queued.len();
                    r.queued.clear();
                    let e = w.engine();
                    ran = e.select(r.lane).and_then(|()| e.rollback(n));
                }
                ran.and_then(|()| match feed {
                    Feed::One(t) if alone => lone(w, lane, r, t),
                    Feed::One(t) => {
                        batch.push((i, t));
                        Ok(())
                    }
                    Feed::Many(v) => {
                        let e = w.engine();
                        e.select(r.lane)?;
                        let logits = e.forward(&v)?;
                        lane.cached.extend_from_slice(&v);
                        r.next = Some(argmax(&logits));
                        Ok(())
                    }
                })
            }
        };
        if let Err(e) = ran {
            end_with(lanes, r, &Error::Inference(format!("{e:#}")));
        }
    }
    if batch.is_empty() {
        return;
    }
    let rows: Vec<(usize, u32)> = batch.iter().map(|&(i, t)| (reqs[i].lane, t)).collect();
    if let Some(g) = group {
        if let Err(e) = start_group(w, lanes, reqs, &batch, g, drafting) {
            let e = Error::Inference(format!("{e:#}"));
            for &(i, _) in &batch {
                end_with(lanes, &mut reqs[i], &e);
            }
        }
        return;
    }
    if drafting {
        if let Err(e) = speculate(w, lanes, reqs, &batch) {
            let e = Error::Inference(format!("{e:#}"));
            for &(i, _) in &batch {
                end_with(lanes, &mut reqs[i], &e);
            }
        }
        return;
    }
    match w.engine().decode_batch(&rows) {
        Ok(picks) => {
            for (&(i, t), p) in batch.iter().zip(picks) {
                lanes[reqs[i].lane].cached.push(t);
                reqs[i].next = Some(p);
            }
        }
        Err(e) => {
            let e = Error::Inference(format!("{e:#}"));
            for &(i, _) in &batch {
                end_with(lanes, &mut reqs[i], &e);
            }
        }
    }
}

/// [`speculate`]'s drafts (or none, `drafting` off) for the batch's `(request, next
/// token)`s, its verify started as pipeline group `g` without waiting for it.
fn start_group<E: ServeEngine>(
    w: &mut Worker<E>,
    lanes: &[Lane],
    reqs: &mut [Req],
    batch: &[(usize, u32)],
    g: usize,
    drafting: bool,
) -> anyhow::Result<()> {
    let e = w.engine();
    let ctx = e.context();
    let room: Vec<bool> = batch
        .iter()
        .map(|&(i, _)| drafting && lanes[reqs[i].lane].cached.len() + 2 <= ctx)
        .collect();
    let asks: Vec<(usize, u32)> = batch
        .iter()
        .zip(&room)
        .filter(|(_, room)| **room)
        .map(|(&(i, t), _)| (reqs[i].lane, t))
        .collect();
    let mut drafts = if asks.is_empty() {
        Vec::new()
    } else {
        e.draft_batch(&asks)?
    }
    .into_iter();
    let rows: Vec<(usize, Vec<u32>)> = batch
        .iter()
        .zip(&room)
        .map(|(&(i, t), &room)| {
            let mut toks = vec![t];
            toks.extend(room.then(|| drafts.next()).flatten());
            (reqs[i].lane, toks)
        })
        .collect();
    e.group_feed(g, &rows, drafting)?;
    for (&(i, t), (_, toks)) in batch.iter().zip(rows) {
        reqs[i].flight = Some(Flight {
            group: g,
            token: t,
            drafts: toks[1..].to_vec(),
        });
    }
    Ok(())
}

/// Pipeline group `g`'s picks, taken as [`speculate`] takes a verify's.
fn collect<E: ServeEngine>(w: &mut Worker<E>, lanes: &mut [Lane], reqs: &mut [Req], g: usize) {
    let fed: Vec<usize> = (0..reqs.len())
        .filter(|&i| reqs[i].flight.as_ref().is_some_and(|f| f.group == g))
        .collect();
    if fed.is_empty() {
        return;
    }
    let e = w.engine();
    let ran = e.group_collect(g).and_then(|picks| {
        anyhow::ensure!(picks.len() == fed.len(), "a group's picks went astray");
        for (&i, picks) in fed.iter().zip(picks) {
            let r = &mut reqs[i];
            let f = r.flight.take().expect("filtered above");
            lanes[r.lane].cached.push(f.token);
            let right = f
                .drafts
                .iter()
                .zip(&picks)
                .take_while(|(d, p)| d == p)
                .count();
            if right < f.drafts.len() {
                e.rollback_slot(r.lane, f.drafts.len() - right)?;
            }
            r.queued
                .extend((0..right).map(|j| (f.drafts[j], picks[j + 1])));
            r.next = Some(picks[0]);
        }
        Ok(())
    });
    if let Err(err) = ran {
        let err = Error::Inference(format!("{err:#}"));
        for i in fed {
            reqs[i].flight = None;
            end_with(lanes, &mut reqs[i], &err);
        }
    }
}

/// The batch's `(request, next token)`s with a draft each (where its context has
/// room): one pass of the drafter for all, then one verify of every next token and
/// draft; a right draft is queued as a lone request's are.
fn speculate<E: ServeEngine>(
    w: &mut Worker<E>,
    lanes: &mut [Lane],
    reqs: &mut [Req],
    batch: &[(usize, u32)],
) -> anyhow::Result<()> {
    let e = w.engine();
    let ctx = e.context();
    let room: Vec<bool> = batch
        .iter()
        .map(|&(i, _)| lanes[reqs[i].lane].cached.len() + 2 <= ctx)
        .collect();
    let asks: Vec<(usize, u32)> = batch
        .iter()
        .zip(&room)
        .filter(|(_, room)| **room)
        .map(|(&(i, t), _)| (reqs[i].lane, t))
        .collect();
    let mut drafts = if asks.is_empty() {
        Vec::new()
    } else {
        e.draft_batch(&asks)?
    }
    .into_iter();
    let rows: Vec<(usize, Vec<u32>)> = batch
        .iter()
        .zip(&room)
        .map(|(&(i, t), &room)| {
            let mut toks = vec![t];
            toks.extend(room.then(|| drafts.next()).flatten());
            (reqs[i].lane, toks)
        })
        .collect();
    let picks = e.verify_batch(&rows)?;
    for ((&(i, t), (lane, toks)), picks) in batch.iter().zip(&rows).zip(picks) {
        let r = &mut reqs[i];
        lanes[*lane].cached.push(t);
        let drafted = &toks[1..];
        let right = drafted
            .iter()
            .zip(&picks)
            .take_while(|(d, p)| d == p)
            .count();
        if right < drafted.len() {
            e.rollback_slot(*lane, drafted.len() - right)?;
        }
        r.queued
            .extend((0..right).map(|j| (drafted[j], picks[j + 1])));
        r.next = Some(picks[0]);
    }
    Ok(())
}

/// A lone request's next token with drafts, as [`Worker::generate`] reads it.
fn lone<E: ServeEngine>(
    w: &mut Worker<E>,
    lane: &mut Lane,
    r: &mut Req,
    next: u32,
) -> anyhow::Result<()> {
    let e = w.engine();
    e.select(r.lane)?;
    let room = e.context().saturating_sub(lane.cached.len() + 1);
    let drafts = if room > 0 {
        e.draft(next, room)?
    } else {
        Vec::new()
    };
    if drafts.is_empty() {
        let logits = e.forward(&[next])?;
        lane.cached.push(next);
        r.next = Some(argmax(&logits));
        return Ok(());
    }
    let mut tokens = vec![next];
    tokens.extend_from_slice(&drafts);
    let picks = e.verify(&tokens)?;
    lane.cached.push(next);
    let right = drafts
        .iter()
        .zip(&picks)
        .take_while(|(d, p)| d == p)
        .count();
    if right < drafts.len() {
        e.rollback(drafts.len() - right)?;
    }
    r.queued
        .extend((0..right).map(|i| (drafts[i], picks[i + 1])));
    r.next = Some(picks[0]);
    Ok(())
}

/// Emits `next` to `r`'s client; what it reads next, or None when its reply is over
/// (its finish and usage sent).
fn emit<E: ServeEngine>(w: &Worker<E>, r: &mut Req, next: u32) -> Result<Option<Feed>> {
    let stopped = w.template.stop.contains(&next);
    if !stopped {
        r.out.push(next);
    }
    let text = w
        .tok
        .inner()
        .decode(&r.out, false)
        .map_err(|e| Error::Inference(format!("decoding: {e}")))?;
    let sep = w.dialect.message_sep;
    let ended = stopped || sep.is_some_and(|m| text.contains(m));
    let done = ended || r.out.len() >= r.limit;
    let text = match sep {
        Some(m) => text.split(m).next().unwrap_or_default(),
        None => &text,
    };
    // Also while nothing is streamed (a tool call still being parsed).
    let mut gone = r.events.is_closed();
    for delta in r.parser.feed(text, done) {
        if r.events
            .unbounded_send(Ok(ChatEvent::Delta { index: 0, delta }))
            .is_err()
        {
            gone = true;
            break;
        }
    }
    if done || gone {
        let reason = if r.parser.calls > 0 {
            ChatFinishReason::ToolCalls
        } else if ended || gone {
            ChatFinishReason::Stop
        } else {
            ChatFinishReason::Length
        };
        let _ = r
            .events
            .unbounded_send(Ok(ChatEvent::Finish { index: 0, reason }));
        let _ = r.events.unbounded_send(Ok(ChatEvent::Usage(ChatUsage {
            prompt_tokens: count(r.prompt.len()),
            completion_tokens: count(r.out.len()),
            cached_prompt_tokens: count(r.reused),
            ..ChatUsage::default()
        })));
        return Ok(None);
    }
    if r.think_cap
        .is_some_and(|cap| r.parser.thinking() && r.out.len() >= cap)
    {
        // Thought long enough: the reasoning is closed for the model, which then
        // answers; the parser sees the close in the next decode.
        let mut feed = vec![next];
        feed.extend_from_slice(&r.close);
        r.out.extend_from_slice(&r.close);
        return Ok(Some(Feed::Many(feed)));
    }
    Ok(Some(Feed::One(next)))
}

/// Frees `r`'s lane after its reply, taking back drafts read past the reply's end.
fn finish<E: ServeEngine>(w: &mut Worker<E>, lanes: &mut [Lane], r: &mut Req) {
    let lane = &mut lanes[r.lane];
    if !r.queued.is_empty() {
        let n = r.queued.len();
        r.queued.clear();
        let e = w.engine();
        if let Err(err) = e.select(r.lane).and_then(|()| e.rollback(n)) {
            eprintln!("taking back drafts after a reply: {err:#}");
            lane.cached.clear();
        }
    }
    lane.busy = false;
    r.done = true;
}

/// Ends `r` with an error. Its lane may hold part of a step, so the next request there
/// starts afresh.
fn end_with(lanes: &mut [Lane], r: &mut Req, e: &Error) {
    eprintln!("request failed: {e}");
    let _ = r
        .events
        .unbounded_send(Err(Error::Inference(e.to_string())));
    lanes[r.lane].cached.clear();
    lanes[r.lane].busy = false;
    r.done = true;
}
