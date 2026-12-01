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

//! A terminal chat with Inkling-2, one token at a time.
//!
//! Loading is the slow part and happens once: around 22 GB of parameters go into 24
//! layer graphs plus the embedding, the messages and the head. After that a token is 48
//! layer executions, a few seconds on a RISC-V board.
//!
//! The reply opens with a thinking block: the checkpoint's own chat template injects a
//! "Thinking effort level" system turn, so the model reasons before it answers. Pass
//! `--effort none` to ask for the least of it.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use serde_json::json;
use teeny_llm::models::inkling2::Inkling2Config;
use teeny_llm::models::inkling2::chat::Chat;
use teeny_llm::models::inkling2::engine::Engine;
use teeny_llm::models::inkling2::mtp::Drafter;
use teeny_llm::models::inkling2::weights::Checkpoint;
use teeny_test::model::runtime;

#[derive(Parser, Debug)]
#[command(about = "Chat with Inkling-2 in the terminal")]
struct Args {
    /// The checkpoint folder: config.json, the safetensors shards, tokenizer.json.
    /// Defaults to $INKLING2_MODEL_DIR.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Stop after this many generated tokens. Without it a reply runs until the
    /// model ends it, or the context is full.
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Room for the whole conversation, in tokens. The default is the model's
    /// sliding window, within which every layer sees the whole conversation.
    #[arg(long, default_value_t = 1024)]
    context: usize,
    /// One prompt, answered and then exit. Without it, the chat is interactive.
    #[arg(long)]
    prompt: Option<String>,
    /// How much the model should think: none, minimal, low, medium, high, xhigh, max.
    #[arg(long)]
    effort: Option<String>,
    /// Prompt tokens per engine step, up to the engine's maximum: a chunk reads each
    /// weight once for all its tokens. 1 feeds the prompt a token at a time.
    #[arg(long, default_value_t = teeny_llm::models::inkling2::engine::MAX_TOKENS)]
    prompt_chunk: usize,
    /// Check rollback: step each generated token together with two junk tokens, keep
    /// the first row's logits and truncate the junk away. The output must be the
    /// same as without it.
    #[arg(long)]
    rewind_check: bool,
    /// Greedy speculative decoding: draft up to this many tokens from the context
    /// (prompt lookup) and check them in one step. 0 is off. The output is what plain
    /// greedy decoding gives.
    #[arg(long, default_value_t = 0)]
    speculate: usize,
    /// Greedy speculative decoding with the draft model: draft up to this many tokens
    /// (at most 7) and check them in one step. Needs INKLING2_MTP=<mtp.safetensors>;
    /// INKLING2_MTP_VOCAB names the draft vocabulary (token ids, most frequent first)
    /// and INKLING2_MTP_VOCAB_SIZE its size (32768). The output is plain greedy's.
    #[arg(long, default_value_t = 0)]
    mtp: usize,
    /// A system turn to open the conversation with.
    #[arg(long)]
    system: Option<String>,
}

fn read_line(prompt: &str) -> anyhow::Result<Option<String>> {
    print!("{prompt}");
    std::io::stdout().flush()?;
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line)? == 0 {
        return Ok(None);
    }
    Ok(Some(line.trim_end().to_string()))
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let dir = match args.model.clone() {
        Some(d) => d,
        None => PathBuf::from(
            std::env::var("INKLING2_MODEL_DIR")
                .map_err(|_| anyhow::anyhow!("pass --model or set INKLING2_MODEL_DIR"))?,
        ),
    };
    let chat = Chat::load(&dir)?;
    let full = Inkling2Config::load(&dir.join("config.json"))?;
    let cfg = full.text_config.clone();
    let mut ck = Checkpoint::open(&dir)?;

    let device = runtime::open()?;
    eprint!("loading {} layers ... ", cfg.num_hidden_layers);
    std::io::stderr().flush()?;
    let t0 = Instant::now();
    // The reference applies no muP scaling to the logits: it is the unembedding then
    // the softcap, so the multiplier is 1.
    let mut engine = Engine::load(&device, cfg, 1.0, &mut ck, args.context)?;
    // Greedy picks on the device, as the server makes them; INKLING2_HOST_PICK=1
    // argmaxes the logits on the host instead, for comparing the two.
    engine.set_greedy(std::env::var_os("INKLING2_HOST_PICK").is_none());
    eprintln!(
        "{:.1} s, {} executions per token",
        t0.elapsed().as_secs_f64(),
        engine.executions()
    );

    let mut drafter = if args.mtp > 0 {
        let mtp = std::env::var_os("INKLING2_MTP")
            .filter(|v| !v.is_empty())
            .ok_or_else(|| anyhow::anyhow!("--mtp needs INKLING2_MTP=<mtp.safetensors>"))?;
        let vocab = std::env::var_os("INKLING2_MTP_VOCAB").map(PathBuf::from);
        let size = std::env::var("INKLING2_MTP_VOCAB_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32768);
        let t = Instant::now();
        let mut d = Drafter::load(&device, &dir, std::path::Path::new(&mtp), vocab.as_deref(), size)?;
        if let Some(w) = std::env::var("INKLING2_MTP_WINDOW").ok().and_then(|v| v.parse().ok()) {
            d.window = w;
        }
        if let Some(b) = std::env::var("INKLING2_MTP_BLOCK").ok().and_then(|v| v.parse().ok()) {
            d.block = b;
        }
        if let Some(p) = std::env::var("INKLING2_MTP_MIN_P").ok().and_then(|v| v.parse().ok()) {
            d.min_p = p;
        }
        eprintln!("draft model loaded in {:.1} s", t.elapsed().as_secs_f64());
        Some(d)
    } else {
        None
    };

    let mut messages: Vec<serde_json::Value> = Vec::new();
    if let Some(system) = &args.system {
        messages.push(json!({"role": "system", "content": system}));
    }
    let mut one_shot = args.prompt.clone();

    loop {
        let line = match one_shot.take() {
            Some(p) => p,
            None => match read_line("\nyou> ")? {
                None => break,
                Some(l) if l.is_empty() => continue,
                Some(l) if l == "/quit" => break,
                Some(l) => l,
            },
        };
        messages.push(json!({"role": "user", "content": line}));
        let prompt = chat.prompt(&json!(messages), args.effort.as_deref())?;

        // The cache is kept when the prompt extends it. The template re-renders earlier
        // replies without their thinking, so a later turn usually diverges from what the
        // model generated; then the cache starts again and the whole conversation runs.
        let shared = engine
            .tokens
            .iter()
            .zip(&prompt)
            .take_while(|(a, b)| *a == *b)
            .count();
        if shared < engine.tokens.len() || shared == prompt.len() {
            engine.reset();
        }
        if let Some(d) = drafter.as_mut() {
            d.truncate(engine.len());
        }
        let fresh = prompt.len() - engine.tokens.len();
        anyhow::ensure!(
            prompt.len() < args.context,
            "conversation needs more than --context {} tokens",
            args.context
        );

        let t_prompt = Instant::now();
        let mut logits = Vec::new();
        let chunk = args
            .prompt_chunk
            .clamp(1, teeny_llm::models::inkling2::engine::MAX_TOKENS);
        let mut done = 0usize;
        for tokens in prompt[engine.tokens.len()..].chunks(chunk) {
            logits = engine.step_many(&device, tokens)?;
            if let Some(d) = drafter.as_mut() {
                d.append(&device, &engine.last_taps, tokens.len())?;
            }
            done += tokens.len();
            eprint!("\r  prompt {done}/{fresh}");
            std::io::stderr().flush()?;
        }
        let prompt_s = t_prompt.elapsed().as_secs_f64();
        eprintln!(
            "\r  prompt {fresh} tokens in {prompt_s:.1} s ({:.2} tokens/s)",
            fresh as f64 / prompt_s.max(1e-9)
        );

        print!("model> ");
        std::io::stdout().flush()?;
        let t_gen = Instant::now();
        let mut out: Vec<u32> = Vec::new();
        let mut shown = 0usize;
        // Tokens already checked by a speculative step, still to be shown.
        let mut queued: std::collections::VecDeque<u32> = Default::default();
        let (mut steps, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
        let (mut draft_s, mut verify_s, mut append_s) = (0f64, 0f64, 0f64);
        loop {
            let from_queue = !queued.is_empty();
            let next = queued.pop_front().unwrap_or_else(|| engine.pick(&logits));
            out.push(next);
            let text = chat.decode(&out)?;
            if text.len() > shown && text.is_char_boundary(shown) {
                print!("{}", &text[shown..]);
                std::io::stdout().flush()?;
                shown = text.len();
            }
            if next == chat.eos || args.max_tokens.is_some_and(|m| out.len() >= m) {
                break;
            }
            if engine.len() >= args.context {
                eprintln!("\n  [out of context]");
                break;
            }
            // A token a speculative step accepted is already in the cache.
            if from_queue {
                continue;
            }
            if let Some(d) = drafter.as_mut() {
                let room = args.context.saturating_sub(engine.len() + 1);
                let t = Instant::now();
                d.truncate(engine.len());
                let draft = d.draft(&device, &mut engine, next, args.mtp.min(room))?;
                draft_s += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let (ok, l) = engine.step_speculative(&device, next, &draft)?;
                verify_s += t.elapsed().as_secs_f64();
                let t = Instant::now();
                d.append(&device, &engine.last_taps, 1 + ok.len())?;
                append_s += t.elapsed().as_secs_f64();
                steps += 1;
                drafted += draft.len();
                accepted += ok.len();
                queued.extend(ok);
                logits = l;
            } else if args.speculate > 0 {
                let room = args.context.saturating_sub(engine.len() + 1);
                let draft = engine.lookup_draft(next, args.speculate.min(room));
                let (ok, l) = engine.step_speculative(&device, next, &draft)?;
                steps += 1;
                drafted += draft.len().min(teeny_llm::models::inkling2::engine::MAX_TOKENS - 1);
                accepted += ok.len();
                queued.extend(ok);
                logits = l;
            } else if args.rewind_check {
                engine.keep_undo(true);
                let mut rows = engine.step_many_logits(&device, &[next, 13, 42])?;
                engine.truncate(engine.len() - 2)?;
                logits = rows.swap_remove(0);
            } else {
                logits = engine.step(&device, next)?;
            }
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        println!();
        if drafter.is_some() {
            eprintln!(
                "  [mtp: {steps} steps, {accepted} of {drafted} drafted tokens accepted, drafting {:.1} ms, checking {:.1} ms, context {:.1} ms a step]",
                1e3 * draft_s / steps.max(1) as f64,
                1e3 * verify_s / steps.max(1) as f64,
                1e3 * append_s / steps.max(1) as f64
            );
        }
        if args.speculate > 0 {
            eprintln!("  [speculative: {steps} steps, {accepted} of {drafted} drafted tokens accepted]");
        }
        eprintln!(
            "  [{} tokens in {gen_s:.1} s, {:.2} tokens/s; context {}/{}]",
            out.len(),
            out.len() as f64 / gen_s.max(1e-9),
            engine.len(),
            args.context
        );
        messages.push(json!({"role": "assistant", "content": chat.decode_visible(&out)?}));
        if args.prompt.is_some() {
            break;
        }
    }
    Ok(())
}
