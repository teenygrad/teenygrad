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

//! Runs Qwen4 on the GPUs: checks a prompt token by token, and as one chunk, against
//! the CPU reference's top tokens, then times decoding.
//!
//! `cargo run --release --example qwen4_gpu --features qwen4-cuda -- <model.gguf> <id,id,...|@ids-file> [--ctx N] [--decode N] [--prompt N] [--no-ref] [--spec [--drafts 1|2]]`
//!
//! `--spec` then decodes again with the MTP block's drafts (greedy, so the ids should
//! match), and reports how many drafts were taken.

use std::path::Path;
use std::time::Instant;

use teeny_llm::models::gigachat4::gguf::Gguf;
use teeny_llm::models::qwen4::gpu::Engine;
use teeny_llm::models::qwen4::reference::Reference;

fn top(logits: &[f32], n: usize) -> Vec<(usize, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    order[..n]
        .iter()
        .map(|&k| (k, (logits[k] - max).exp() / total))
        .collect()
}

fn show(t: &[(usize, f32)]) -> String {
    t.iter()
        .map(|(k, p)| format!("{k}:{p:.4}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The top probability's lead over the second.
fn lead(logits: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &l in logits {
        if l > a {
            (a, b) = (l, a);
        } else if l > b {
            b = l;
        }
    }
    let total: f32 = logits.iter().map(|v| (v - a).exp()).sum();
    (1.0 - (b - a).exp()) / total
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// The first of the largest, as the GPU's greedy pick.
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Batched drafting as two groups (odd and even slots) taking turns: each GPU works
/// on one group while the other works on the other.
fn pipelined(
    gpu: &mut Engine,
    prompts: &[&[u32]],
    together: &[Vec<u32>],
    decode: usize,
) -> anyhow::Result<()> {
    let n = prompts.len();
    let mut next = Vec::new();
    for (slot, p) in prompts.iter().enumerate() {
        gpu.select(slot)?;
        gpu.reset()?;
        next.push(argmax(&gpu.forward(p)?));
    }
    let start = Instant::now();
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut fed: [Vec<(usize, u32)>; 2] = [Vec::new(), Vec::new()];
    let (mut taken, mut turns) = (0, 0);
    for turn in 0.. {
        let g = turn % 2;
        if !fed[g].is_empty() {
            let picks = gpu.group_collect(g)?;
            for (&(slot, d), p) in fed[g].iter().zip(&picks) {
                if p[0] == d {
                    taken += 1;
                    outs[slot].extend_from_slice(&p[..2]);
                    next[slot] = p[1];
                } else {
                    gpu.rollback_slot(slot, 1)?;
                    outs[slot].push(p[0]);
                    next[slot] = p[0];
                }
            }
            fed[g].clear();
        }
        let rows: Vec<(usize, u32)> = (g..n)
            .step_by(2)
            .filter(|&slot| outs[slot].len() < decode)
            .map(|slot| (slot, next[slot]))
            .collect();
        if rows.is_empty() {
            if fed[1 - g].is_empty() {
                break;
            }
            continue;
        }
        let drafts = gpu.draft_batch(&rows)?;
        let feeds: Vec<(usize, Vec<u32>)> = rows
            .iter()
            .zip(&drafts)
            .map(|(&(slot, t), &d)| (slot, vec![t, d]))
            .collect();
        gpu.group_feed(g, &feeds, true)?;
        fed[g] = rows
            .iter()
            .zip(&drafts)
            .map(|(&(slot, _), &d)| (slot, d))
            .collect();
        turns += 1;
    }
    let s = start.elapsed().as_secs_f32();
    let made: usize = outs.iter().map(Vec::len).sum();
    println!(
        "pipelined drafting, two groups: {turns} turns in {s:.2} s, {taken} drafts taken: \
         {:.1} tokens/s in all",
        made as f32 / s
    );
    for (slot, o) in outs.iter().enumerate() {
        let same = o
            .iter()
            .zip(&together[slot])
            .take_while(|(a, b)| a == b)
            .count();
        println!("slot {slot}: first {same} of {decode} pipelined ids match the plain batch");
    }
    Ok(())
}

/// `--batch N`: N slots read the prompt cut at different lengths, decode together,
/// and each slot's ids are checked against the same prompt decoded alone.
fn batched(gpu: &mut Engine, tokens: &[u32], n: usize, decode: usize) -> anyhow::Result<()> {
    let prompts: Vec<&[u32]> = (0..n).map(|i| &tokens[..tokens.len() - 7 * i]).collect();
    let mut next = Vec::new();
    for (slot, p) in prompts.iter().enumerate() {
        gpu.select(slot)?;
        gpu.reset()?;
        next.push(argmax(&gpu.forward(p)?));
    }
    let start = Instant::now();
    let mut together: Vec<Vec<u32>> = vec![Vec::new(); n];
    for _ in 0..decode {
        let rows: Vec<(usize, u32)> = next.iter().copied().enumerate().collect();
        next = gpu.decode_batch(&rows)?;
        for (out, &t) in together.iter_mut().zip(&next) {
            out.push(t);
        }
    }
    let s = start.elapsed().as_secs_f32();
    println!(
        "batch of {n}: {decode} steps in {s:.2} s: {:.1} steps/s, {:.1} tokens/s in all",
        decode as f32 / s,
        (n * decode) as f32 / s
    );
    let start = Instant::now();
    for (slot, p) in prompts.iter().enumerate() {
        gpu.select(slot)?;
        gpu.reset()?;
        let mut t = argmax(&gpu.forward(p)?);
        let mut alone = Vec::new();
        for _ in 0..decode {
            t = argmax(&gpu.forward(&[t])?);
            alone.push(t);
        }
        let same = alone
            .iter()
            .zip(&together[slot])
            .take_while(|(a, b)| a == b)
            .count();
        println!("slot {slot}: first {same} of {decode} ids match decoding alone");
    }
    let s = start.elapsed().as_secs_f32();
    println!(
        "alone, one after another (with their prompts): {:.1} tokens/s",
        (n * decode) as f32 / s
    );
    if gpu.can_draft() {
        // Drafting in batches must give each slot the ids it decodes to alone.
        let mut next = Vec::new();
        for (slot, p) in prompts.iter().enumerate() {
            gpu.select(slot)?;
            gpu.reset()?;
            next.push(argmax(&gpu.forward(p)?));
        }
        let start = Instant::now();
        let (mut outs, mut taken, mut steps) = (vec![Vec::new(); n], 0, 0);
        let (mut td, mut tv) = (0f32, 0f32);
        while outs.iter().any(|o: &Vec<u32>| o.len() < decode) {
            let rows: Vec<(usize, u32)> = next.iter().copied().enumerate().collect();
            let t0 = Instant::now();
            let drafts = gpu.draft_batch(&rows)?;
            let t1 = Instant::now();
            td += (t1 - t0).as_secs_f32();
            let feeds: Vec<(usize, Vec<u32>)> = rows
                .iter()
                .zip(&drafts)
                .map(|(&(slot, t), &d)| (slot, vec![t, d]))
                .collect();
            let picks = gpu.verify_batch(&feeds)?;
            tv += t1.elapsed().as_secs_f32();
            for (slot, (p, &d)) in picks.iter().zip(&drafts).enumerate() {
                if p[0] == d {
                    taken += 1;
                    outs[slot].extend_from_slice(&p[..2]);
                    next[slot] = p[1];
                } else {
                    gpu.rollback_slot(slot, 1)?;
                    outs[slot].push(p[0]);
                    next[slot] = p[0];
                }
            }
            steps += 1;
        }
        let s = start.elapsed().as_secs_f32();
        let made: usize = outs.iter().map(Vec::len).sum();
        println!(
            "drafting in a batch of {n}: {steps} steps in {s:.2} s, {taken} drafts taken: \
             {:.1} tokens/s in all",
            made as f32 / s
        );
        println!(
            "  drafts {:.1} ms a step, verifies {:.1} ms",
            1e3 * td / steps as f32,
            1e3 * tv / steps as f32
        );
        for (slot, o) in outs.iter().enumerate() {
            let same = o
                .iter()
                .zip(&together[slot])
                .take_while(|(a, b)| a == b)
                .count();
            println!("slot {slot}: first {same} of {decode} drafted ids match the plain batch");
        }
        if n >= 2 && gpu.can_pipeline() {
            pipelined(gpu, &prompts, &together, decode)?;
        }
    }
    {
        // Drafting after the batch must go as after decoding the same tokens alone.
        let read = |gpu: &mut Engine, batch: bool, k: usize| -> anyhow::Result<(Vec<u32>, usize)> {
            let p = &prompts[0];
            let last = *together[0].last().expect("decode > 0");
            if batch {
                gpu.select(0)?;
                gpu.reset()?;
                let first = argmax(&gpu.forward(p)?);
                gpu.select(1)?;
                gpu.reset()?;
                let mut next = vec![first, argmax(&gpu.forward(&prompts[1])?)];
                for _ in 0..decode {
                    let rows: Vec<(usize, u32)> = next.iter().copied().enumerate().collect();
                    next = gpu.decode_batch(&rows)?;
                }
                gpu.select(0)?;
            } else {
                gpu.select(0)?;
                gpu.reset()?;
                let mut read = vec![argmax(&gpu.forward(p)?)];
                read.extend_from_slice(&together[0][..decode - 1]);
                // One at a time, as the batch read them (a chunk sums in another order).
                for t in read {
                    gpu.forward(&[t])?;
                }
            }
            speculate(gpu, last, k, 128)
        };
        let (plain, _) = read(gpu, false, 0)?;
        let (c, _) = read(gpu, true, 0)?;
        println!(
            "plain after the batch: ids {}",
            if c == plain { "match" } else { "differ" }
        );
        if !gpu.can_draft() {
            return Ok(());
        }
        let (a, ra) = read(gpu, false, 2)?;
        let (b, rb) = read(gpu, true, 2)?;
        let ok = |x: &[u32]| if x == plain { "match" } else { "differ" };
        println!(
            "drafting after: alone {ra}, after the batch {rb} drafts taken; ids {} and {} \
             plain decoding",
            ok(&a),
            ok(&b)
        );
    }
    Ok(())
}

/// `n` greedy ids after `next` with `k` drafts a step, and how many drafts were right.
fn speculate(
    gpu: &mut Engine,
    mut next: u32,
    k: usize,
    n: usize,
) -> anyhow::Result<(Vec<u32>, usize)> {
    let (mut out, mut taken) = (Vec::new(), 0);
    while out.len() < n {
        if k == 0 {
            next = argmax(&gpu.forward(&[next])?);
            out.push(next);
            continue;
        }
        let drafts = gpu.draft_picks(next, k)?;
        let mut feed = vec![next];
        feed.extend_from_slice(&drafts);
        let picks = gpu.verify_picks(&feed)?;
        let right = drafts
            .iter()
            .zip(&picks)
            .take_while(|(d, p)| d == p)
            .count();
        if right < k {
            gpu.rollback(k - right)?;
        }
        taken += right;
        out.extend_from_slice(&picks[..=right]);
        next = picks[right];
    }
    out.truncate(n);
    Ok((out, taken))
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        args.len() >= 3,
        "usage: qwen4_gpu <model.gguf> <id,id,...|@ids-file> [options]"
    );
    let opt = |name: &str, default: usize| -> anyhow::Result<usize> {
        match args.iter().position(|a| a == name) {
            Some(i) => Ok(args[i + 1].parse()?),
            None => Ok(default),
        }
    };
    let g = Gguf::open(Path::new(&args[1]))?;
    // `@file` reads the ids from a file (a long prompt outgrows one argument).
    let ids = match args[2].strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path)?,
        None => args[2].clone(),
    };
    let tokens: Vec<u32> = ids
        .split(',')
        .map(|t| t.trim().parse())
        .collect::<Result<_, _>>()?;
    let ctx = opt("--ctx", 8192)?;
    let decode = opt("--decode", 64)?;
    let prompt = opt("--prompt", 0)?;
    let start = Instant::now();
    let batch = opt("--batch", 0)?;
    let mut gpu = if batch > 0 {
        Engine::load_slots(&g, ctx, batch)?
    } else {
        Engine::load(&g, ctx)?
    };
    eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());
    if batch > 0 {
        return batched(&mut gpu, &tokens, batch, decode);
    }

    if !args.iter().any(|a| a == "--no-ref") {
        let mut cpu = Reference::new(&g)?;
        let mut worst = 0f32;
        for (i, &t) in tokens.iter().enumerate() {
            let a = gpu.forward(&[t])?;
            let b = cpu.step(t)?;
            let diff = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            worst = worst.max(diff);
            println!("pos {i}: gpu {}", show(&top(&a, 5)));
            println!(
                "       cpu {}  max |logit diff| {diff:.3}",
                show(&top(&b, 5))
            );
        }
        gpu.reset()?;
        let a = gpu.forward(&tokens)?;
        println!("as one chunk: {}", show(&top(&a, 5)));
        println!("worst token-by-token logit diff {worst:.3}");
    }

    if prompt > 0 {
        gpu.reset()?;
        let long: Vec<u32> = (0..prompt).map(|i| tokens[i % tokens.len()]).collect();
        // `--piece N` reads it N tokens a call, as the server does between its checks
        // that the client is still there.
        let piece = opt("--piece", prompt)?.max(1);
        let start = Instant::now();
        let parts: Vec<&[u32]> = long.chunks(piece).collect();
        for (i, part) in parts.iter().enumerate() {
            if i + 1 < parts.len() {
                gpu.feed(part)?;
            } else {
                gpu.forward(part)?;
            }
        }
        let s = start.elapsed().as_secs_f32();
        println!(
            "read {prompt} tokens in {s:.2} s: {:.0} tokens/s",
            prompt as f32 / s
        );
    }
    let mut next = if prompt > 0 {
        argmax(&gpu.forward(&[tokens[tokens.len() - 1]])?)
    } else {
        // The given tokens as the prompt: the next token's top 5, then greedy from there.
        gpu.reset()?;
        let start = Instant::now();
        let logits = gpu.forward(&tokens)?;
        let s = start.elapsed().as_secs_f32();
        println!(
            "read {} tokens in {s:.2} s: {:.0} tokens/s",
            tokens.len(),
            tokens.len() as f32 / s
        );
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = logits.iter().map(|&l| (l - mx).exp()).sum();
        let mut top: Vec<usize> = (0..logits.len()).collect();
        top.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let shown: Vec<String> = top[..5]
            .iter()
            .map(|&i| format!("{i}:{:.4}", (logits[i] - mx).exp() / z))
            .collect();
        println!("next {}", shown.join(" "));
        argmax(&logits)
    };
    if prompt == 0 {
        print!("first {next} ");
    }
    let start = Instant::now();
    let mut out = Vec::new();
    for _ in 0..decode {
        let logits = gpu.forward(&[next])?;
        next = argmax(&logits);
        out.push(next);
    }
    let s = start.elapsed().as_secs_f32();
    println!(
        "decoded {decode} tokens in {s:.2} s: {:.1} tokens/s",
        decode as f32 / s
    );
    println!("ids {:?}", &out[..out.len().min(24)]);

    if args.iter().any(|a| a == "--spec") {
        let k = opt("--drafts", 1)?;
        // Verifies against lone decodes, and rollbacks against never having read the
        // wrong drafts. The prompt goes in token by token: a chunk's split-K sums vary
        // from run to run.
        let prime = |gpu: &mut Engine| -> anyhow::Result<Vec<f32>> {
            let mut l = Vec::new();
            for &t in &tokens {
                l = gpu.forward(&[t])?;
            }
            Ok(l)
        };
        gpu.reset()?;
        let a = argmax(&prime(&mut gpu)?);
        let l1 = gpu.forward(&[a])?;
        let b = argmax(&l1);
        let l2 = gpu.forward(&[b])?;
        let c = argmax(&l2);
        let l3 = gpu.forward(&[c])?;
        // The same again, which should match exactly.
        gpu.reset()?;
        prime(&mut gpu)?;
        let n1 = gpu.forward(&[a])?;
        let again = max_diff(&l1, &n1);
        let mut worst = [0f32; 3];
        for (i, toks) in [vec![a, b], vec![a, b, c]].iter().enumerate() {
            gpu.reset()?;
            prime(&mut gpu)?;
            let v = gpu.verify(toks)?;
            let d = v.iter().zip([&l1, &l2, &l3]).map(|(x, y)| max_diff(x, y));
            worst[i] = d.fold(0f32, f32::max);
        }
        // Take back the last one, then the last two, and read the right tokens.
        gpu.reset()?;
        prime(&mut gpu)?;
        gpu.verify(&[a, b, c ^ 1])?;
        gpu.rollback(1)?;
        let r1 = max_diff(&l3, &gpu.forward(&[c])?);
        gpu.reset()?;
        prime(&mut gpu)?;
        gpu.verify(&[a, b ^ 1, c])?;
        gpu.rollback(2)?;
        let r2 = max_diff(&l2, &gpu.forward(&[b])?);
        gpu.forward(&[c])?;
        worst[2] = r1.max(r2);
        println!(
            "max |logit diff|: decode again {again:.4}, 2-token verify {:.4}, 3-token verify {:.4}, after rollbacks {:.4}",
            worst[0], worst[1], worst[2]
        );
        // Plain greedy from the same exact prompt state, for the ids to match.
        gpu.reset()?;
        let first = argmax(&prime(&mut gpu)?);
        let (mut want, mut margin, mut next) = (Vec::new(), Vec::new(), first);
        for _ in 0..decode {
            let logits = gpu.forward(&[next])?;
            next = argmax(&logits);
            margin.push(lead(&logits));
            want.push(next);
        }
        gpu.reset()?;
        prime(&mut gpu)?;
        let mut next = first;
        let start = Instant::now();
        let (mut spec, mut steps) = (Vec::new(), 0);
        let mut taken = vec![0usize; k];
        let (mut t_draft, mut t_verify) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        while spec.len() < decode {
            let t0 = Instant::now();
            let drafts = gpu.draft_picks(next, k)?;
            let t1 = Instant::now();
            let mut feed = vec![next];
            feed.extend_from_slice(&drafts);
            let picks = gpu.verify_picks(&feed)?;
            t_draft += t1 - t0;
            t_verify += t1.elapsed();
            steps += 1;
            let right = drafts
                .iter()
                .zip(&picks)
                .take_while(|(d, p)| d == p)
                .count();
            for n in taken.iter_mut().take(right) {
                *n += 1;
            }
            if right < k {
                gpu.rollback(k - right)?;
            }
            spec.extend_from_slice(&picks[..=right]);
            next = picks[right];
        }
        let s = start.elapsed().as_secs_f32();
        spec.truncate(decode);
        let same = spec.iter().zip(&want).take_while(|(a, b)| a == b).count();
        if same < decode {
            // A near tie may go either way between sums rounded differently.
            println!(
                "first difference at {same}: plain greedy's pick led by {:.4} probability",
                margin[same]
            );
        }
        println!(
            "speculative, {k} drafts: {decode} tokens in {s:.2} s: {:.1} tokens/s, {steps} steps, drafts taken by place {taken:?}, first {same} ids match",
            decode as f32 / s
        );
        println!(
            "per step: draft {:.2} ms, verify {:.2} ms",
            t_draft.as_secs_f64() * 1e3 / steps as f64,
            t_verify.as_secs_f64() * 1e3 / steps as f64
        );
    }
    Ok(())
}
