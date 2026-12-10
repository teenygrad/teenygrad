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

//! Qwen4 on CUDA GPUs: the reference's forward pass (reference.rs) on teeny-cuda's
//! native kernels (native/qwen4.cu, the shared gemv kernels and the i-quant expert
//! projections).
//!
//! - **Weights stay in their GGUF formats** where a kernel reads them (IQ3_S and Q4_K,
//!   for the experts and for dense projections, through the expert kernels with one
//!   expert): re-quantising the dense weights to int8 would double the bytes each token
//!   reads. The rest (odd shapes, the output head) is re-quantised to Q8_0.
//! - **Layers** go to the GPUs in order, most free memory first; the residual crosses
//!   between them through the host.
//! - **The n-gram table** (20B values) stays in host memory: each token's 16 rows are
//!   decoded on the CPU and uploaded.
//!
//! - **The MTP block** (spec 8) drafts the token after next for speculative decoding
//!   ([`Engine::draft`], [`Engine::verify`], [`Engine::rollback`]).

use teeny_core::device::context::Context;
use teeny_cuda::device::graph::{self, Event, StepGraph};
use teeny_cuda::device::{CudaDevice, context::Cuda, mem, synchronize};
use teeny_cuda::native::{Function, Module, launch_bytes, launch_bytes_shared};

use anyhow::Context as _;

use super::config::Config;
use crate::gguf::Gguf;
use crate::gguf::quants::Kind;

type Ptr = u64;

#[path = "vision.rs"]
mod vision;

pub use vision::Grid;

/// Token ids from here on are an image's rows: every row of an image carries the same
/// id, derived from its bytes ([`Engine::image_tokens`]), so a conversation's cache is
/// reused only for the same image.
pub const IMAGE_ID: u32 = 0x8000_0000;

/// Whether `t` is an image's row rather than a token.
pub fn is_image(t: u32) -> bool {
    t >= IMAGE_ID
}

/// Rows past a sequence's end whose rope positions [`Engine::write_rope`] writes too,
/// for the MTP block's drafts there.
const ROPE_AHEAD: usize = 8;

/// Images whose embeddings are kept for their rows to be read again.
const KEPT_IMAGES: usize = 8;

/// An image the engine has seen: its grid, and its rows of embeddings while kept.
struct Image {
    grid: Grid,
    emb: Option<Vec<f32>>,
}

/// Space left free on each GPU for what is allocated after the layers (the vision
/// tower, its working set while it reads an image) and the driver. A 105k-token prompt
/// then an image peaked at 400 MiB over the loaded size on the output GPU, nothing on
/// the other; 1 GiB cost 20k tokens of context.
const RESERVE: usize = 512 << 20;

/// Tokens a forward pass takes at once.
pub const CHUNK: usize = 1024;

/// The most splits one token's attention is spread over.
const MAX_SPLITS: usize = 32;
/// The fewest keys a decoded token's attention split takes (qwen4_attn_split): a
/// context of a thousand tokens then fills 8 splits rather than 2, as each split's
/// keys are a chain of dependent steps.
const SPLIT_KEYS: usize = 128;
/// Keys per split of qwen4_attn_fa: past this, a prompt chunk's attention splits its keys.
const FA_SPLIT_KEYS: usize = 4096;

/// Token-splits the attention scratch holds: a chunk of many tokens takes fewer splits.
const SPLIT_ROWS: usize = 256 * MAX_SPLITS;

/// Below this many tokens a native projection runs a pass per token; at or above it,
/// on tensor cores once for all of them.
const TC_FROM: usize = 16;
/// Dynamic shared memory of qwen4_i8.cu's dense kernels (asserted there).
const I8D_SMEM_IQ3S: u32 = 82432;
const I8D_SMEM_Q4K: u32 = 86528;
/// Blocks a dense int8 projection aims for (split-K fills up to it): about two waves on
/// the larger GPU at one block an SM.
const DENSE_BLOCKS: usize = 140;

/// Floats of split-K partial sums a GPU keeps: the K split stops below 2 * 340 blocks
/// of 64 rows by 128 slots (2 * DENSE_BLOCKS of 128 by 128 for the dense kernel), so
/// the parts never hold more.
const SPLITK_LEN: usize = 2 * 340 * 64 * 128;
/// Cache rows past the context, for qwen4_attn_fa's key tiles.
const KV_PAD: usize = 64;

/// One kernel argument.
#[derive(Clone, Copy)]
enum A {
    P(Ptr),
    I(i32),
    F(f32),
}

/// Launches `f`, or records it when a decode step's graph is recording. Each kernel
/// below is called with its C signature's arguments, and every pointer is a live
/// allocation of the size the kernel reads or writes.
fn run(f: Function, grid: [u32; 3], block: u32, args: &[A]) -> anyhow::Result<()> {
    let bytes = args
        .iter()
        .map(|a| match a {
            A::P(p) => p.to_ne_bytes().to_vec(),
            A::I(i) => i.to_ne_bytes().to_vec(),
            A::F(f) => f.to_ne_bytes().to_vec(),
        })
        .collect();
    launch_bytes(f, grid, block, bytes)
}

/// `run` with `shared` bytes of dynamic shared memory.
fn run_shared(
    f: Function,
    grid: [u32; 3],
    block: u32,
    shared: u32,
    args: &[A],
) -> anyhow::Result<()> {
    let bytes = args
        .iter()
        .map(|a| match a {
            A::P(p) => p.to_ne_bytes().to_vec(),
            A::I(i) => i.to_ne_bytes().to_vec(),
            A::F(f) => f.to_ne_bytes().to_vec(),
        })
        .collect();
    launch_bytes_shared(f, grid, block, shared, bytes)
}

/// A dense int8 kernel, allowed the dynamic shared memory it launches with.
fn dense_i8(m: &Module, name: &str, shared: u32) -> anyhow::Result<Function> {
    let f = m.function(name)?;
    f.set_max_shared(shared)?;
    Ok(f)
}

fn upload<T: Copy>(v: &[T]) -> anyhow::Result<Ptr> {
    let p = mem::alloc(std::mem::size_of_val(v).max(4))?;
    // Safety: `p` holds `v`.
    unsafe { mem::copy_h_to_d(p, v.as_ptr(), v.len())? };
    Ok(p)
}

fn zeros(words: usize) -> anyhow::Result<Ptr> {
    let p = mem::alloc(words.max(1) * 4)?;
    // Safety: `p` holds `words` words.
    unsafe { mem::zero_words(p, words.max(1))? };
    Ok(p)
}

/// A zeroed KV cache of `bytes`, its first `near` bytes on the current GPU and the rest
/// in host memory when that is less than all (the allocation kept in `spills`).
fn kv_buf(bytes: usize, near: usize, spills: &mut Vec<mem::Spilled>) -> anyhow::Result<Ptr> {
    if near >= bytes {
        return zeros(bytes / 4);
    }
    let gran = mem::spill_granularity()?;
    anyhow::ensure!(
        near.is_multiple_of(gran),
        "{near} device bytes of a spilled cache"
    );
    let host = (bytes - near).next_multiple_of(gran);
    ensure_host_room(host)?;
    let s = mem::alloc_spilled(near, host)?;
    let p = s.ptr();
    // Safety: the range holds near + host bytes.
    unsafe { mem::zero_words(p, (near + host) / 4)? };
    spills.push(s);
    Ok(p)
}

/// Host memory a spill must leave free: pinned pages can't be reclaimed or swapped, so a
/// cache that pins nearly all of it starves the rest of the machine (a 1M-context test
/// ran the machine out of memory and the OOM killer took down other programs).
const HOST_FLOOR: usize = 8 << 30;
/// ... and at least 1/HOST_FLOOR_SHARE of all of it.
const HOST_FLOOR_SHARE: usize = 6;

/// `(MemTotal, MemAvailable)` from /proc/meminfo, in bytes.
fn host_memory() -> anyhow::Result<(usize, usize)> {
    let info = std::fs::read_to_string("/proc/meminfo")?;
    let field = |name: &str| -> anyhow::Result<usize> {
        let kib = info
            .lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(':'))
            .and_then(|v| v.trim().strip_suffix("kB")?.trim().parse::<usize>().ok())
            .ok_or_else(|| anyhow::anyhow!("/proc/meminfo has no {name}"))?;
        Ok(kib << 10)
    };
    Ok((field("MemTotal")?, field("MemAvailable")?))
}

/// Fails unless pinning `host` more bytes leaves the floor free. Checked before each
/// spill, so earlier spills of the same engine already count against what is available.
fn ensure_host_room(host: usize) -> anyhow::Result<()> {
    let (total, available) = host_memory()?;
    let floor = HOST_FLOOR.max(total / HOST_FLOOR_SHARE);
    anyhow::ensure!(
        available.saturating_sub(host) >= floor,
        "this context needs {} MiB more pinned host memory for KV rows, but {} MiB is \
         available and {} MiB must stay free; use a smaller --context",
        host >> 20,
        available >> 20,
        floor >> 20
    );
    Ok(())
}

/// The current GPU's host-to-device copy rate, in bytes a second.
fn host_link_rate() -> anyhow::Result<f64> {
    const BYTES: usize = 64 << 20;
    let host = mem::alloc_host::<u8>(BYTES)?;
    let dev = mem::alloc(BYTES)?;
    // Safety: both hold BYTES; the first copy wakes the link from its idle speed.
    let rate = unsafe {
        mem::copy_h_to_d(dev, host, BYTES)?;
        let t = std::time::Instant::now();
        mem::copy_h_to_d(dev, host, BYTES)?;
        BYTES as f64 / t.elapsed().as_secs_f64()
    };
    mem::free(dev)?;
    // Safety: from alloc_host above.
    unsafe { mem::free_host(host)? };
    Ok(rate)
}

fn put<T: Copy>(dst: Ptr, v: &[T]) -> anyhow::Result<()> {
    // Safety: the callers' buffers hold at least `v`.
    unsafe { mem::copy_h_to_d(dst, v.as_ptr(), v.len()) }
}

/// A pinned host buffer a GPU's prompt uploads go through, and the mark after its last
/// copy. A waited upload from pageable memory held the host until that GPU's queue
/// drained, so in a prompt the first GPU idled while the last read the chunk before.
struct Staging {
    host: *mut f32,
    words: usize,
    copied: Event,
}

impl Staging {
    fn new(words: usize) -> anyhow::Result<Self> {
        Ok(Self {
            host: mem::alloc_host::<f32>(words)?,
            words,
            copied: Event::new()?,
        })
    }
}

// Safety: the buffer is owned and only touched by the engine's thread, as its GPUs are.
unsafe impl Send for Staging {}

impl Drop for Staging {
    fn drop(&mut self) {
        // Safety: `host` came from alloc_host; the context is still alive (Gpu drops
        // its device last), and freeing waits for copies still reading it.
        let _ = unsafe { mem::free_host(self.host) };
    }
}

/// Q8_0 as gigachat4_gemv_q8 reads it: int8 rows and an f32 scale per 32.
fn quantize_q8(v: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; v.len()];
    let mut s = vec![0f32; v.len() / 32];
    for ((q, s), v) in q.chunks_mut(32).zip(s.iter_mut()).zip(v.chunks(32)) {
        let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        *s = amax / 127.0;
        let inv = if *s > 0.0 { 1.0 / *s } else { 0.0 };
        q.iter_mut()
            .zip(v)
            .for_each(|(q, x)| *q = (x * inv).round() as i8);
    }
    (q, s)
}

/// The token ids a draft's head scores by default: on the bench prompts, as many drafts
/// were accepted as with every id, for about half the head's weight reads.
const DRAFT_VOCAB: usize = 131_072;

/// The token ids a draft's head scores: `TEENY_QWEN4_DRAFT_VOCAB` (rounded down to the
/// projection's row tile), [`DRAFT_VOCAB`] otherwise.
fn draft_vocab() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("TEENY_QWEN4_DRAFT_VOCAB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(DRAFT_VOCAB, |n| (n / 8 * 8).max(8))
    });
    *N
}

/// An i-quant / K-quant projection kernel pair: one pass per routed slot, and the
/// tensor-core one for a chunk's slots grouped by expert.
#[derive(Clone, Copy)]
struct Native {
    slot: Function,
    tc: Function,
    /// A dense projection of two to eight tokens (`dense[t - 2]`), the weights decoded
    /// once: a speculative step, a batch, or a batch's speculative step.
    dense: [Function; 7],
    /// The routed gate and up projections with their SwiGLU, for a decoded token.
    gateup: Function,
}

struct Kernels {
    _modules: Vec<Module>,
    gemv_q8: Function,
    gemm_q8: Function,
    gemv_f32: Function,
    gemm_f32: Function,
    swiglu: Function,
    moe_combine: Function,
    expert_lists: Function,
    iq3s: Native,
    q4k: Native,
    q6k: Native,
    hc_norm: Function,
    hc_act: Function,
    hc_collapse: Function,
    hc_combine: Function,
    gdn_cols: Function,
    gdn_norm: Function,
    gdc_prep: Function,
    gdc_piece: Function,
    gdc_carry: Function,
    route: Function,
    scale_sigmoid: Function,
    attn_prep: Function,
    attn_split: Function,
    attn_combine: Function,
    attn_sparse: Function,
    kv_gather: Function,
    attn_fa: Function,
    sel_mask: Function,
    idx_prep: Function,
    idx_pool: Function,
    idx_score: Function,
    idx_topk: Function,
    ple_gate: Function,
    ple_conv: Function,
    mtp_in: Function,
    argmax: Function,
    tc_half: Function,
    tc_reduce: Function,
    i8_quant: Function,
    i8_iq3s: Function,
    i8_q4k: Function,
    /// The expert kernels: 64 slots by 128 rows (see qwen4_i8.cu).
    i8_iq3s_e: Function,
    i8_q4k_e: Function,
    i8d_iq3s: Function,
    i8d_q4k: Function,
    tc_iq3s: Function,
    tc_q4k: Function,
    tc_q6k: Function,
}

impl Kernels {
    fn load() -> anyhow::Result<Self> {
        let g4 = Module::load("gigachat4")?;
        let q4 = Module::load("qwen4")?;
        let native = |n: &str| -> anyhow::Result<(Module, Native)> {
            let m = Module::load(&format!("expert_gemv_{n}"))?;
            let k = Native {
                slot: m.function(&format!("expert_gemv_{n}_native"))?,
                tc: m.function(&format!("expert_gemv_{n}_native_tc"))?,
                dense: {
                    let d = |t: usize| m.function(&format!("expert_gemv_{n}_native_dense{t}"));
                    [d(2)?, d(3)?, d(4)?, d(5)?, d(6)?, d(7)?, d(8)?]
                },
                gateup: m.function(&format!("expert_gemv_{n}_native_gateup"))?,
            };
            Ok((m, k))
        };
        let (m1, iq3s) = native("iq3s")?;
        let (m2, q4k) = native("q4k")?;
        let (m3, q6k) = native("q6k")?;
        let g = |n: &str| g4.function(&format!("gigachat4_{n}"));
        let q = |n: &str| q4.function(&format!("qwen4_{n}"));
        let tcm = Module::load("qwen4_tc")?;
        let i8m = Module::load("qwen4_i8")?;
        let am = Module::load("logits_argmax")?;
        let t = |n: &str| tcm.function(&format!("qwen4_tc_{n}"));
        Ok(Self {
            gemv_q8: g("gemv_q8")?,
            gemm_q8: g("gemm_q8")?,
            gemv_f32: g("gemv_f32")?,
            gemm_f32: q("gemm_f32")?,
            swiglu: g("swiglu")?,
            moe_combine: g("moe_combine")?,
            expert_lists: g("expert_lists")?,
            iq3s,
            q4k,
            q6k,
            hc_norm: q("hc_norm")?,
            hc_act: q("hc_act")?,
            hc_collapse: q("hc_collapse")?,
            hc_combine: q("hc_combine")?,
            gdn_cols: q("gdn_cols")?,
            gdn_norm: q("gdn_norm")?,
            gdc_prep: q("gdc_prep")?,
            gdc_piece: q("gdc_piece")?,
            gdc_carry: q("gdc_carry")?,
            route: q("route")?,
            scale_sigmoid: q("scale_sigmoid")?,
            attn_prep: q("attn_prep")?,
            attn_split: q("attn_split")?,
            attn_combine: q("attn_combine")?,
            attn_sparse: q("attn_sparse")?,
            kv_gather: q("kv_gather")?,
            attn_fa: {
                let f = q("attn_fa")?;
                f.set_max_shared(FA_SEEN_BYTES as u32)?;
                f
            },
            sel_mask: q("sel_mask")?,
            idx_prep: q("idx_prep")?,
            idx_pool: q("idx_pool")?,
            idx_score: q("idx_score")?,
            idx_topk: q("idx_topk")?,
            ple_gate: q("ple_gate")?,
            ple_conv: q("ple_conv")?,
            mtp_in: q("mtp_in")?,
            argmax: am.function("logits_argmax_native")?,
            tc_half: t("half")?,
            tc_reduce: t("reduce")?,
            i8_quant: i8m.function("qwen4_i8_quant")?,
            i8_iq3s: i8m.function("qwen4_i8_iq3s")?,
            i8_q4k: i8m.function("qwen4_i8_q4k")?,
            i8_iq3s_e: i8m.function("qwen4_i8_iq3s_e")?,
            i8_q4k_e: i8m.function("qwen4_i8_q4k_e")?,
            i8d_iq3s: dense_i8(&i8m, "qwen4_i8d_iq3s", I8D_SMEM_IQ3S)?,
            i8d_q4k: dense_i8(&i8m, "qwen4_i8d_q4k", I8D_SMEM_Q4K)?,
            tc_iq3s: t("iq3s")?,
            tc_q4k: t("q4k")?,
            tc_q6k: t("q6k")?,
            _modules: vec![g4, q4, m1, m2, m3, tcm, i8m, am],
        })
    }

    /// The f16-activation tensor-core projection of `kind` (qwen4_tc.cu), unless
    /// `TEENY_QWEN4_TC=0`.
    fn tc(&self, kind: Kind) -> Option<Function> {
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("TEENY_QWEN4_TC").as_deref() != Ok("0"));
        if !*ON {
            return None;
        }
        match kind {
            Kind::IQ3S => Some(self.tc_iq3s),
            Kind::Q4K => Some(self.tc_q4k),
            Kind::Q6K => Some(self.tc_q6k),
            _ => None,
        }
    }

    /// `rows` x `k` f32 activations to f16 in `s.half`, then qwen4_tc over `lists`.
    #[allow(clippy::too_many_arguments)]
    fn run_tc(
        &self,
        kind: Kind,
        f: Function,
        s: &Scratch,
        x: Ptr,
        rows: usize,
        w: Ptr,
        lists: Ptr,
        y: Ptr,
        experts: usize,
        n: usize,
        k: usize,
        top: usize,
    ) -> anyhow::Result<()> {
        let len = rows * k;
        // A dense projection's slots are its rows, passed as a count rather than a list
        // uploaded per call (an upload waits for the GPU's queue, holding up the host).
        let dense = if experts == 1 { rows } else { 0 };
        let i8f = self.i8(kind);
        if i8f.is_some() {
            let groups = len / 32;
            run(
                self.i8_quant,
                [groups.div_ceil(8) as u32, 1, 1],
                256,
                &[
                    A::P(x),
                    A::P(s.half),
                    A::P(s.xs),
                    A::P(s.xs + 4 * (s.xs_len as u64)),
                    A::I(groups as i32),
                ],
            )?;
        } else {
            run(
                self.tc_half,
                [len.div_ceil(256) as u32, 1, 1],
                256,
                &[A::P(x), A::P(s.half), A::I(len as i32)],
            )?;
        }
        // A dense projection on the dense int8 kernel: 128 x 128 tiles, one block an SM,
        // K split until the blocks fill about two waves.
        if experts == 1 && top == 1 && i8f.is_some() {
            let (f, shared) = match kind {
                Kind::Q4K => (self.i8d_q4k, I8D_SMEM_Q4K),
                _ => (self.i8d_iq3s, I8D_SMEM_IQ3S),
            };
            let tiles = n.div_ceil(128) * rows.div_ceil(128);
            let mut kparts = 1;
            while tiles * kparts < DENSE_BLOCKS && (k / 256).is_multiple_of(kparts * 2) {
                kparts *= 2;
            }
            let (out, pstride) = self.split_out(s, y, rows * n, kparts)?;
            run_shared(
                f,
                [
                    n.div_ceil(128) as u32,
                    1,
                    (rows.div_ceil(128) * kparts) as u32,
                ],
                256,
                shared,
                &[
                    A::P(s.half),
                    A::P(s.xs),
                    A::P(s.xs + 4 * (s.xs_len as u64)),
                    A::P(w),
                    A::P(out),
                    A::I(n as i32),
                    A::I(k as i32),
                    A::I(rows as i32),
                    A::I(kparts as i32),
                    A::P(pstride),
                ],
            )?;
            return self.split_reduce(out, y, rows * n, kparts);
        }
        // A dense projection with few rows splits K until the blocks cover the GPU
        // (~2 per SM); the parts add into y.
        // Experts: 64 slots by 128 rows (see qwen4_i8.cu).
        let (i8f, sl, rows_tile) = match i8f {
            Some(_) if experts > 1 => {
                let f = match kind {
                    Kind::Q4K => self.i8_q4k_e,
                    _ => self.i8_iq3s_e,
                };
                (Some(f), 64, 128)
            }
            f => (f, 128, 64),
        };
        let sblocks = CHUNK.div_ceil(sl);
        let mut kparts = 1;
        if experts == 1 {
            let blocks = n.div_ceil(64) * rows.div_ceil(128);
            while blocks * kparts < 340 && (k / 256).is_multiple_of(kparts * 2) {
                kparts *= 2;
            }
        }
        let (out, pstride) = self.split_out(s, y, rows * n, kparts)?;
        let grid = [
            n.div_ceil(if i8f.is_some() { rows_tile } else { 64 }) as u32,
            experts as u32,
            (sblocks * kparts) as u32,
        ];
        if let Some(f) = i8f {
            run(
                f,
                grid,
                256,
                &[
                    A::P(s.half),
                    A::P(s.xs),
                    A::P(s.xs + 4 * (s.xs_len as u64)),
                    A::P(w),
                    A::P(lists),
                    A::P(out),
                    A::I(n as i32),
                    A::I(k as i32),
                    A::I(top as i32),
                    A::I(CHUNK as i32),
                    A::I(kparts as i32),
                    A::I(dense as i32),
                    A::P(pstride),
                ],
            )?;
            return self.split_reduce(out, y, rows * n, kparts);
        }
        run(
            f,
            grid,
            256,
            &[
                A::P(s.half),
                A::P(w),
                A::P(lists),
                A::P(out),
                A::I(n as i32),
                A::I(k as i32),
                A::I(top as i32),
                A::I(CHUNK as i32),
                A::I(kparts as i32),
                A::I(dense as i32),
                A::P(pstride),
            ],
        )?;
        self.split_reduce(out, y, rows * n, kparts)
    }

    /// Where a projection of `len` outputs split into `kparts` K parts writes: `y`
    /// itself when whole, else a copy per part in `s.splitk` (the size_t stride between
    /// copies goes as a pointer-sized argument), for [`Self::split_reduce`] to add in
    /// order. An atomic sum's order, and so its rounding, varies from run to run.
    fn split_out(
        &self,
        s: &Scratch,
        y: Ptr,
        len: usize,
        kparts: usize,
    ) -> anyhow::Result<(Ptr, Ptr)> {
        if kparts == 1 {
            return Ok((y, 0));
        }
        anyhow::ensure!(
            kparts * len <= SPLITK_LEN,
            "{kparts} K parts of {len} outputs overflow the split-K scratch"
        );
        Ok((s.splitk, len as Ptr))
    }

    /// `y` = the sum of [`Self::split_out`]'s copies, in K order.
    fn split_reduce(&self, out: Ptr, y: Ptr, len: usize, kparts: usize) -> anyhow::Result<()> {
        if kparts == 1 {
            return Ok(());
        }
        run(
            self.tc_reduce,
            [len.div_ceil(256) as u32, 1, 1],
            256,
            &[
                A::P(out),
                A::P(y),
                A::I(len as i32),
                A::P(len as Ptr),
                A::I(kparts as i32),
            ],
        )
    }

    /// The int8 projection of `kind` (qwen4_i8.cu), unless `TEENY_QWEN4_I8=0`.
    fn i8(&self, kind: Kind) -> Option<Function> {
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("TEENY_QWEN4_I8").as_deref() != Ok("0"));
        match kind {
            Kind::IQ3S if *ON => Some(self.i8_iq3s),
            Kind::Q4K if *ON => Some(self.i8_q4k),
            _ => None,
        }
    }

    fn native(&self, kind: Kind) -> anyhow::Result<Native> {
        match kind {
            Kind::IQ3S => Ok(self.iq3s),
            Kind::Q4K => Ok(self.q4k),
            Kind::Q6K => Ok(self.q6k),
            other => anyhow::bail!("no projection kernel for {other:?}"),
        }
    }
}

/// A projection `[n][k]`: as the GGUF stores it, or re-quantised to Q8_0.
enum Proj {
    Q8 {
        /// The weight as stored, for qwen4_tc over a chunk, when it has a decoder.
        raw: Option<(Ptr, Kind)>,
        q: Ptr,
        s: Ptr,
        n: usize,
        k: usize,
    },
    Native {
        w: Ptr,
        kind: Kind,
        n: usize,
        k: usize,
    },
}

impl Proj {
    fn load(g: &Gguf, name: &str) -> anyhow::Result<Self> {
        let info = g.info(name)?;
        let k = info.row();
        let n = info.elements() / k;
        if Self::native(info.kind, n, k) {
            return Ok(Self::Native {
                w: upload(g.raw(name)?)?,
                kind: info.kind,
                n,
                k,
            });
        }
        anyhow::ensure!(k.is_multiple_of(128), "{name}: rows of {k}");
        let mut rows = Vec::with_capacity(n * k);
        g.rows(name, 0, n, &mut rows)?;
        let (q, s) = quantize_q8(&rows);
        let raw = if Self::raw(info.kind, k) {
            Some((upload(g.raw(name)?)?, info.kind))
        } else {
            None
        };
        Ok(Self::Q8 {
            raw,
            q: upload(&q)?,
            s: upload(&s)?,
            n,
            k,
        })
    }

    fn bytes(g: &Gguf, name: &str) -> anyhow::Result<usize> {
        let info = g.info(name)?;
        let k = info.row();
        let n = info.elements() / k;
        Ok(if Self::native(info.kind, n, k) {
            g.raw(name)?.len()
        } else {
            n * k
                + n * k / 8
                + if Self::raw(info.kind, k) {
                    g.raw(name)?.len()
                } else {
                    0
                }
        })
    }

    /// Whether a kernel reads the weight as stored: its slot pass takes 8 rows a block
    /// and whole 256-element blocks.
    fn native(kind: Kind, n: usize, k: usize) -> bool {
        Self::raw(kind, k) && n.is_multiple_of(8)
    }

    /// Whether qwen4_tc can read the weight as stored (any number of rows).
    fn raw(kind: Kind, k: usize) -> bool {
        matches!(kind, Kind::IQ3S | Kind::Q4K | Kind::Q6K) && k.is_multiple_of(256)
    }

    fn n(&self) -> usize {
        match self {
            Self::Q8 { n, .. } | Self::Native { n, .. } => *n,
        }
    }

    /// `y [t][n] = x [t][k] W^T`.
    fn apply(&self, k: &Kernels, s: &Scratch, x: Ptr, y: Ptr, t: usize) -> anyhow::Result<()> {
        match *self {
            Self::Q8 {
                q,
                s: sc,
                n,
                k: kk,
                raw,
            } => {
                if t >= TC_FROM
                    && let Some((w, kind)) = raw
                    && let Some(tc) = k.tc(kind)
                {
                    return k.run_tc(kind, tc, s, x, t, w, s.identity, y, 1, n, kk, 1);
                }
                if t >= TC_FROM && n >= 256 {
                    return run(
                        k.gemm_q8,
                        [n.div_ceil(32) as u32, t.div_ceil(64) as u32, 1],
                        128,
                        &[
                            A::P(q),
                            A::P(sc),
                            A::P(x),
                            A::P(y),
                            A::I(n as i32),
                            A::I(kk as i32),
                            A::I(t as i32),
                        ],
                    );
                }
                // Each token its own blocks once there are several: these projections
                // are narrow (a few hundred outputs), so one row of blocks would leave
                // most of the GPU idle while its warps work through every token.
                let split = t >= 2;
                run(
                    k.gemv_q8,
                    [n.div_ceil(4) as u32, if split { t as u32 } else { 1 }, 1],
                    128,
                    &[
                        A::P(q),
                        A::P(sc),
                        A::P(x),
                        A::P(y),
                        A::I(n as i32),
                        A::I(kk as i32),
                        A::I(t as i32),
                    ],
                )
            }
            Self::Native { w, kind, n, k: kk } => {
                let f = k.native(kind)?;
                if t >= TC_FROM
                    && let Some(tc) = k.tc(kind)
                {
                    return k.run_tc(kind, tc, s, x, t, w, s.identity, y, 1, n, kk, 1);
                }
                if t >= TC_FROM && n.is_multiple_of(32) {
                    // One "expert" whose slots are the chunk's tokens.
                    put(s.identity, &[t as i32])?;
                    return run(
                        f.tc,
                        [(n / 32) as u32, 1, t.div_ceil(32) as u32],
                        128,
                        &[
                            A::P(x),
                            A::P(w),
                            A::P(s.identity),
                            A::P(y),
                            A::I(n as i32),
                            A::I(kk as i32),
                            A::I(1),
                            A::I(CHUNK as i32),
                        ],
                    );
                }
                if t >= 2 {
                    // Eight tokens at a time (a batch's speculative step has up to
                    // twelve), a lone last one as below.
                    for t0 in (0..t).step_by(8) {
                        let tn = 8.min(t - t0);
                        let (xt, yt) = (x + (t0 * kk * 4) as Ptr, y + (t0 * n * 4) as Ptr);
                        if tn == 1 {
                            Self::native_one(f, xt, w, s, yt, n, kk)?;
                            continue;
                        }
                        run(
                            f.dense[tn - 2],
                            [(n / 8) as u32, 1, 1],
                            128,
                            &[A::P(xt), A::P(w), A::P(yt), A::I(n as i32), A::I(kk as i32)],
                        )?;
                    }
                    return Ok(());
                }
                Self::native_one(f, x, w, s, y, n, kk)
            }
        }
    }

    /// A native projection of one token.
    fn native_one(
        f: Native,
        x: Ptr,
        w: Ptr,
        s: &Scratch,
        y: Ptr,
        n: usize,
        kk: usize,
    ) -> anyhow::Result<()> {
        {
            {
                run(
                    f.slot,
                    [(n / 8) as u32, 1, 1],
                    128,
                    &[
                        A::P(x),
                        A::P(w),
                        A::P(s.zero),
                        A::P(y),
                        A::I(n as i32),
                        A::I(kk as i32),
                        A::I(1),
                        A::I(0),
                        A::I(0),
                        A::P(0),
                        A::P(0),
                    ],
                )
            }
        }
    }
}

/// A stacked expert tensor as the GGUF stores it: `[experts][n][k]`.
struct Experts {
    w: Ptr,
    kind: Kind,
    n: usize,
    k: usize,
}

impl Experts {
    fn load(g: &Gguf, name: &str) -> anyhow::Result<Self> {
        let info = g.info(name)?;
        anyhow::ensure!(
            matches!(info.kind, Kind::IQ3S | Kind::Q4K),
            "{name} is {:?}, which has no expert kernel",
            info.kind
        );
        Ok(Self {
            w: upload(g.raw(name)?)?,
            kind: info.kind,
            k: info.ne[0],
            n: info.ne[1],
        })
    }

    /// The routed slots' projections: `slots` rows of `y [n]`; slot s reads x row
    /// `s / top` and expert `ids[s]`.
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        k: &Kernels,
        s: &Scratch,
        x: Ptr,
        y: Ptr,
        t: usize,
        top: usize,
        grouped: bool,
    ) -> anyhow::Result<()> {
        let f = k.native(self.kind)?;
        if grouped && let Some(tc) = k.tc(self.kind) {
            // Slot s reads x row s / top: a per-slot x (top = 1) has a row per slot.
            let rows = if top == 1 { t * s.top } else { t };
            return k.run_tc(
                self.kind, tc, s, x, rows, self.w, s.lists, y, s.experts, self.n, self.k, top,
            );
        }
        if grouped {
            return run(
                f.tc,
                [
                    (self.n / 32) as u32,
                    s.experts as u32,
                    CHUNK.div_ceil(32) as u32,
                ],
                128,
                &[
                    A::P(x),
                    A::P(self.w),
                    A::P(s.lists),
                    A::P(y),
                    A::I(self.n as i32),
                    A::I(self.k as i32),
                    A::I(top as i32),
                    A::I(CHUNK as i32),
                ],
            );
        }
        // ids [t][slots per token]; a slot of a per-row x (top = 1) is its own row.
        let stride = if top == 1 { 1 } else { top };
        run(
            f.slot,
            [(self.n / 8) as u32, (t * s.top) as u32, 1],
            128,
            &[
                A::P(x),
                A::P(self.w),
                A::P(s.ids),
                A::P(y),
                A::I(self.n as i32),
                A::I(self.k as i32),
                A::I(top as i32),
                A::I(stride as i32),
                A::I(0),
                A::P(0),
                A::P(0),
            ],
        )
    }
}

/// `y [t][n] = x [t][k] W^T` for an f32 weight: tiled over a chunk, a gemv per token
/// otherwise.
fn f32_proj(
    k: &Kernels,
    w: Ptr,
    x: Ptr,
    y: Ptr,
    n: usize,
    kk: usize,
    t: usize,
) -> anyhow::Result<()> {
    let args = [
        A::P(w),
        A::P(x),
        A::P(y),
        A::I(n as i32),
        A::I(kk as i32),
        A::I(t as i32),
    ];
    if t >= TC_FROM && kk.is_multiple_of(16) {
        return run(
            k.gemm_f32,
            [n.div_ceil(64) as u32, t.div_ceil(64) as u32, 1],
            256,
            &args,
        );
    }
    run(k.gemv_f32, [n.div_ceil(4) as u32, 1, 1], 128, &args)
}

/// Per-GPU scratch, for up to [`CHUNK`] tokens.
struct Scratch {
    experts: usize,
    top: usize,
    r: Ptr,
    xn: Ptr,
    both: Ptr,
    lo: Ptr,
    gate: Ptr,
    h: Ptr,
    y: Ptr,
    big: Ptr,
    ba: Ptr,
    o: Ptr,
    q: Ptr,
    ag: Ptr,
    k: Ptr,
    v: Ptr,
    part: Ptr,
    /// The GDN scan's unnormed output.
    raw: Ptr,
    router: Ptr,
    ids: Ptr,
    wts: Ptr,
    lists: Ptr,
    eg: Ptr,
    eu: Ptr,
    ea: Ptr,
    ed: Ptr,
    sg: Ptr,
    su: Ptr,
    sa: Ptr,
    emb: Ptr,
    pkey: Ptr,
    pval: Ptr,
    pgated: Ptr,
    pxn: Ptr,
    /// `[CHUNK, 0, 1, .., CHUNK - 1]`, a native projection's slot list (its count set
    /// per call).
    identity: Ptr,
    /// One zero, the expert id of a native projection's slots.
    zero: Ptr,
    logits: Ptr,
    /// Greedy picks of the logits rows (logits_argmax.cu): an index and its value each.
    picks: Ptr,
    /// The indexer's queries and keys, scores and selections.
    iq: Ptr,
    ik: Ptr,
    score: Ptr,
    sel: Ptr,
    /// The chunked GDN's working set (qwen4.cu's gdc::Bufs).
    gdc: Ptr,
    /// qwen4_i8's activation scales then group sums, `xs_len` each (int8 values in `half`).
    xs: Ptr,
    xs_len: usize,
    /// f16 activations for qwen4_tc (allocated as f32, twice the room needed).
    half: Ptr,
    /// Split-K partial sums: [`SPLITK_LEN`] floats.
    splitk: Ptr,
}

impl Scratch {
    fn new(c: &Config, down_n: usize, ff: usize) -> anyhow::Result<Self> {
        let t = CHUNK;
        let slots = t * c.experts_used;
        let half_len = (slots * ff).max(t * c.hc_dim()).max(t * c.conv_dim());
        let mut identity: Vec<i32> = vec![t as i32];
        identity.extend(0..t as i32);
        Ok(Self {
            experts: c.experts,
            top: c.experts_used,
            r: zeros(t * c.hc_dim())?,
            xn: zeros(t * c.hc_dim())?,
            both: zeros(t * down_n)?,
            lo: zeros(t * c.hc_rank)?,
            gate: zeros(t * c.hc_dim())?,
            h: zeros(t * c.embd)?,
            y: zeros(t * c.embd)?,
            big: zeros(
                t * (c.conv_dim() + c.ssm_v_heads * c.ssm_state).max(2 * c.heads * c.head_dim),
            )?,
            ba: zeros(t * 2 * c.ssm_v_heads)?,
            o: zeros(t * (c.ssm_v_heads * c.ssm_state).max(c.heads * c.head_dim))?,
            q: zeros(t * c.heads * c.head_dim)?,
            ag: zeros(t * c.heads * c.head_dim)?,
            k: zeros(t * c.kv_heads * c.head_dim)?,
            v: zeros(t * c.kv_heads * c.head_dim)?,
            part: zeros(SPLIT_ROWS * c.heads * (2 + c.head_dim))?,
            raw: zeros(t * c.ssm_v_heads * c.ssm_state)?,
            router: zeros(t * (c.experts + 1))?,
            ids: zeros(slots)?,
            wts: zeros(slots)?,
            lists: zeros(c.experts * (t + 1))?,
            eg: zeros(slots * ff)?,
            eu: zeros(slots * ff)?,
            ea: zeros(slots * ff)?,
            ed: zeros(slots * c.embd)?,
            sg: zeros(t * ff)?,
            su: zeros(t * ff)?,
            sa: zeros(t * ff)?,
            emb: zeros(t * c.embd)?,
            pkey: zeros(t * c.hc_dim())?,
            pval: zeros(t * c.embd)?,
            pgated: zeros(t * c.hc_dim())?,
            pxn: zeros(t * c.hc_dim())?,
            iq: zeros(t * c.idx_heads * c.idx_dim)?,
            ik: zeros(t * c.idx_dim)?,
            score: zeros(SCORE_WORDS)?,
            sel: zeros(t * IDX_TOP)?,
            gdc: zeros({
                let (key, value, vh) = (
                    c.ssm_k_heads * c.ssm_state,
                    c.ssm_v_heads * c.ssm_state,
                    c.ssm_v_heads,
                );
                t * (2 * key + value + 2 * vh) + vh * t * (4 * c.ssm_state + 64) + vh * t / 64
            })?,
            xs: zeros(2 * half_len / 32)?,
            xs_len: half_len / 32,
            half: zeros(half_len)?,
            splitk: zeros(SPLITK_LEN)?,
            identity: upload(&identity)?,
            zero: zeros(1)?,
            // A row per verified token or batched sequence.
            logits: zeros(HEAD_ROWS * c.vocab)?,
            picks: zeros(2 * HEAD_ROWS)?,
        })
    }
}

struct Gpu {
    k: Kernels,
    s: Scratch,
    /// A decoded token's work on this GPU, replayed as CUDA graphs: about a thousand
    /// small launches a token otherwise cost the host more than the GPUs' work.
    /// [0] the trunk's, [1] to [3] the MTP block's for one to three rows, [4] its
    /// chained draft's, each recorded with its own shapes.
    graphs: [Option<StepGraph>; 8],
    /// The stream all this GPU's work goes to (graphs, copies, events), so it runs in
    /// the order it is queued, without the default stream's waits on other GPUs.
    stream: graph::Stream,
    /// Whether this step has recorded on this GPU yet.
    started: bool,
    /// Marks of this GPU's queue for the prompt hand-offs between GPUs: `done` its work
    /// so far, `sent` a residual copied off it.
    done: Event,
    sent: Event,
    /// Prompt uploads alternate between these (see [`Engine::upload`]).
    staging: [Staging; 2],
    /// When this GPU's attention layers keep their KV rows past [`Engine::near`] in
    /// host memory: device buffers (K, V) of [`Engine::window`] rows that a prompt
    /// chunk copies those rows into a window at a time, and a decoded step packs its
    /// selected ones into, so the kernels read them from the GPU instead of each block
    /// or head reading them over PCIe.
    stage: Option<(Ptr, Ptr)>,
    staged: std::cell::Cell<usize>,
    /// Last, so it drops last: its context's destruction would leave the graphs,
    /// events and modules above to destroy handles of a dead context.
    dev: CudaDevice<'static>,
}

impl Gpu {
    /// Makes this GPU current, its work going to its stream.
    fn enter(&self) -> anyhow::Result<()> {
        self.dev.make_current()?;
        graph::use_stream(self.stream);
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // The fields' destructors run next, in this GPU's context rather than
        // whichever GPU was current last.
        let _ = self.dev.make_current();
        let _ = synchronize();
        graph::use_stream(std::ptr::null_mut());
        // Safety: the stream's work is done, and its graphs launch nothing more.
        unsafe { graph::destroy_stream(self.stream) };
    }
}

/// A hyper-connection mix's weights.
struct Mix {
    norm: Ptr,
    /// The gate's down projection, then the injection weights (absent for the head).
    down: Proj,
    up: Proj,
}

enum Mixer {
    Gdn {
        qkvz: Proj,
        ba: Proj,
        conv: Ptr,
        dt: Ptr,
        a: Ptr,
        norm: Ptr,
        out: Proj,
        rings: [Ptr; 2],
        state: Ptr,
        /// The state then the newer ring after a verify's first token
        /// (qwen4_gdn_cols), for [`Engine::rollback`].
        snap: Ptr,
    },
    Attn {
        q: Proj,
        k: Proj,
        v: Proj,
        q_norm: Ptr,
        k_norm: Ptr,
        out: Proj,
        kc: Ptr,
        vc: Ptr,
        /// The QSA indexer, on layers with a compress ratio.
        idx: Option<Idx>,
    },
}

/// A QSA layer's indexer (spec 4.3): f32 projections, as the selection hangs on close
/// scores, and its caches.
struct Idx {
    q: Ptr,
    k: Ptr,
    q_norm: Ptr,
    k_norm: Ptr,
    /// Raw keys [RAW_RING][idx_dim] (position p at p % RAW_RING) and pooled block keys [ctx / 4][idx_dim].
    raw: Ptr,
    pooled: Ptr,
}

/// Scores the indexer holds at once: a chunk's tokens go through in batches of this
/// many over the cache's blocks.
const SCORE_WORDS: usize = 16 << 20;
const KPOOL: usize = 4;
/// The fewest rows of a spilling GPU's stage (see [`window`]): above a decoded step's
/// packed rows ((TC_FROM - 1) tokens of IDX_TOP + 1 blocks).
const MIN_WINDOW: usize = 32_768;

/// The rows of a spilling GPU's stage when it keeps `near` of `rows` KV rows: a prompt
/// chunk copies the rest in a window at a time, each window a launch with a split of
/// its own, so at most 7 windows leave a 1024-token chunk's 8 splits one for the rows
/// on the GPU.
fn window(near: usize, rows: usize) -> usize {
    ((rows - near).div_ceil(SPLIT_ROWS / CHUNK - 1))
        .next_multiple_of(NEAR_STEP)
        .max(MIN_WINDOW)
        .min(rows - near)
}

/// [`RESERVE`] on the GPUs other than the output head's when caches spill to host
/// memory.
const QUIET_RESERVE: usize = 128 << 20;

/// The longest context, the model's trained 1M: qwen4_attn_fa holds a block's
/// selection bitmap, a bit per KPOOL keys, in dynamic shared memory.
pub const MAX_CONTEXT: usize = 1 << 20;
/// qwen4_attn_fa's dynamic shared memory at MAX_CONTEXT, beside its 33 KB of tiles.
const FA_SEEN_BYTES: usize = 4 * (MAX_CONTEXT / KPOOL / 32 + 1);
/// KV rows kept on a GPU when the rest goes to host memory come in steps of this many,
/// so the device part is whole 2 MiB pages (a K or V row is 1 KiB) and a multiple of
/// qwen4_attn_fa's 16-key tiles.
const NEAR_STEP: usize = 2048;
/// The fewest KV rows a GPU keeps when the rest goes to host memory: below this,
/// every step would go over PCIe.
const MIN_NEAR: usize = 32_768;
/// A GPU whose host-to-device copies run slower than this (bytes a second) keeps all
/// its caches: the 8 GB card here sits on a PCIe 3.0 x2 link, 1.6 GB/s.
const SPILL_LINK: f64 = 8e9;

/// Rows of the raw indexer-key ring (`RAW_RING` in qwen4.cu): only the pooling reads
/// raw keys, so older ones need no room.
const RAW_RING: usize = 2048;
const IDX_TOP: usize = 512;

struct Ple {
    key: Proj,
    value: Proj,
    nk: Ptr,
    nq: Ptr,
    nc: Ptr,
    conv: Ptr,
    hist: Ptr,
    /// The history after a verify's first token.
    snap: Ptr,
}

struct Ffn {
    /// [experts + 1][embd]: the router's rows, then the shared expert's gate, one
    /// projection rather than a launch for a single row.
    router: Ptr,
    gate: Experts,
    up: Experts,
    down: Experts,
    sh_gate: Proj,
    sh_up: Proj,
    sh_down: Proj,
}

struct Layer {
    gpu: usize,
    attn_mix: Mix,
    mixer: Mixer,
    ffn_mix: Mix,
    ffn: Ffn,
    ple: Option<Ple>,
}

/// The most tokens one speculative step drafts.
pub const MAX_DRAFTS: usize = 2;

/// The most sequences [`Engine::decode_batch`] steps together.
pub const MAX_SLOTS: usize = 4;

/// The rows the output head takes at once: a verify's or a batch's.
const HEAD_ROWS: usize = MAX_SLOTS * (1 + MAX_DRAFTS);

/// Tokens nextn.eh_proj takes at once: their `hc` rows each fill a chunk's projection.
const MTP_ROWS: usize = CHUNK / 4;

/// The multi-token-prediction block (spec 8, llama.cpp's qwen4exp graph_mtp): an
/// attention layer over the trunk's residual before the head and the next token's
/// embedding, which predicts the token after that. Row `p` pairs `h[p - 1]` with token
/// `p` (a zero `h` at position 0) and has its own attention and indexer caches.
struct Mtp {
    layer: Layer,
    eh: Proj,
    enorm: Ptr,
    hnorm: Ptr,
    /// Its output head mix, on the output head's GPU.
    head: Mix,
    /// eh_proj's input rows for MTP_ROWS tokens.
    input: Ptr,
    /// The trunk residuals `h[base..base + len]`, CHUNK + 2 rows (zeros before 0).
    h: Ptr,
    base: isize,
    len: usize,
    /// Rows done (positions `..done`), the last perhaps a draft's, for token `drafted`.
    done: usize,
    drafted: u32,
}

/// One sequence's own buffers on a layer (zero where the layer has none): what a
/// conversation writes, as opposed to the weights every slot shares.
#[derive(Clone, Copy, Default)]
struct LayerState {
    rings: [Ptr; 2],
    state: Ptr,
    kc: Ptr,
    vc: Ptr,
    raw: Ptr,
    pooled: Ptr,
    hist: Ptr,
    /// The recurrent states and n-gram history after each verified token but the last
    /// (see the layer's own), for a rollback of this slot's drafts.
    snap: Ptr,
    psnap: Ptr,
}

/// The MTP block's pending trunk rows of a sequence (see [`Mtp`]).
#[derive(Clone, Copy, Default)]
struct MtpRows {
    h: Ptr,
    base: isize,
    len: usize,
    done: usize,
    drafted: u32,
}

/// A slot's conversation while another slot is selected: its buffers on each layer
/// (the MTP block's last), its tokens, ring parity and MTP rows. The selected slot's
/// live in the layers, [`Engine::tokens`] and [`Mtp`] instead, so the single-sequence
/// paths read them as before; [`Engine::select`] swaps pointers, copying nothing.
#[derive(Default)]
struct Seq {
    layers: Vec<LayerState>,
    tokens: Vec<u32>,
    parity: usize,
    mtp: MtpRows,
}

/// One sequence's rows of a step: `t` rows from `row` of the scratch, at positions
/// `pos0..`, with its layer buffers and ring parity.
#[derive(Clone, Copy)]
struct SeqRows {
    row: usize,
    t: usize,
    pos0: usize,
    st: LayerState,
    parity: usize,
    /// Its rope positions on this layer's GPU, null for a sequence without images.
    rp: Ptr,
}

pub struct Engine<'g> {
    g: &'g Gguf,
    pub cfg: Config,
    gpus: Vec<Gpu>,
    layers: Vec<Layer>,
    mtp: Option<Mtp>,
    /// The rows the MTP block's last pass left in its GPU's residual.
    mtp_out_rows: usize,
    head: Mix,
    out: Proj,
    out_gpu: usize,
    /// A copy of the output head on the last layers' GPU (see [`Side`]).
    side: Option<Side>,
    /// The two-group pipeline's groups in flight (see [`Self::group_feed`]).
    groups: [Option<Group>; 2],
    ctx: usize,
    /// KV rows the attention layers on a GPU with a [`Gpu::stage`] keep on it; the
    /// rest of their rows are in host memory. `ctx` and more when nothing is.
    near: usize,
    /// Rows of each [`Gpu::stage`].
    window: usize,
    /// The host-backed KV caches, held only to be freed with the engine.
    _spills: Vec<mem::Spilled>,
    /// Every token fed so far, for the n-gram hashes.
    tokens: Vec<u32>,
    parity: usize,
    /// Whether this step is recorded as graphs (a decoded token, unless
    /// TEENY_QWEN4_GRAPH=0).
    graphing: bool,
    use_graphs: bool,
    /// Which of each GPU's graphs this step records into.
    slot: usize,
    /// Whether this chunk keeps the recurrent states after each token (a verify).
    snapping: bool,
    /// Each slot's last verify's token count, for [`Engine::rollback`]: the snapshots
    /// are the slot's own, so other slots' work leaves them alone.
    verified: Vec<usize>,
    /// Every slot's parked state; the selected slot's entry is stale until it is
    /// deselected.
    seqs: Vec<Seq>,
    /// The selected slot.
    cur: usize,
    /// Slots whose MTP block missed rows (they decoded in a batch, which skips it):
    /// [`Self::settle`] runs it over them before the slot's next single-sequence call.
    lag: Vec<bool>,
    /// Each slot's rope positions on each GPU ([ctx + ROPE_AHEAD][3] ints, see
    /// [`Self::write_rope`]), and whether the slot's sequence holds an image (else
    /// every row's position is its index, and the kernels skip the table).
    rope_tabs: Vec<Vec<Ptr>>,
    rope_on: Vec<bool>,
    /// The vision tower, on the output head's GPU, once loaded.
    vision: Option<vision::Vision>,
    images: std::collections::HashMap<u32, Image>,
    /// The kept embeddings' images, oldest first.
    kept: Vec<u32>,
    _cuda: Cuda<'static>,
}

/// The output head again on the GPU of the last layers and the MTP block: batched
/// steps end there without waiting on the first GPU, which meanwhile works on the
/// other group's layers.
struct Side {
    gpu: usize,
    out: Proj,
    head: Mix,
    mtp_head: Option<Mix>,
    /// Each group's picks, copied back without the host waiting.
    picks: [Staging; 2],
}

/// A batch fed to the first GPU's layers and not yet collected.
struct Group {
    /// (slot, first position, tokens) per sequence.
    at: Vec<(usize, usize, usize)>,
    ple: Vec<f32>,
    snapping: bool,
    /// Whether the last layers and the head are queued, the picks on their way back.
    finished: bool,
}

/// A head's output: the logits rows, or only their greedy picks (made on the GPU, so
/// a step copies two ids back rather than megabytes of logits).
enum Head {
    Logits(Vec<f32>),
    Picks(Vec<u32>),
}

impl Head {
    fn logits(self) -> Vec<f32> {
        match self {
            Self::Logits(l) => l,
            Self::Picks(_) => unreachable!("asked for logits"),
        }
    }

    fn picks(self) -> Vec<u32> {
        match self {
            Self::Picks(p) => p,
            Self::Logits(_) => unreachable!("asked for picks"),
        }
    }
}

/// What [`Engine::save`] keeps.
pub struct Snapshot {
    /// The cache rows kept.
    n: usize,
    tokens: Vec<u32>,
    parity: usize,
    bufs: Vec<Vec<u8>>,
    /// The MTP block's pending trunk residuals and the position of the first.
    mtp_h: Vec<f32>,
    mtp_base: isize,
    mtp_done: (usize, u32),
    /// Whether the slot had stopped keeping the MTP block's rows.
    lag: bool,
}

impl Snapshot {
    /// The most tokens a conversation may reach before restoring would be wrong.
    pub fn rows(&self) -> usize {
        self.n
    }
}

fn f32s(g: &Gguf, name: &str) -> anyhow::Result<Ptr> {
    upload(&g.f32(name)?)
}

impl<'g> Engine<'g> {
    /// Opens every CUDA GPU and loads the model across them, with caches for `ctx`
    /// positions.
    pub fn load(g: &'g Gguf, ctx: usize) -> anyhow::Result<Self> {
        Self::load_slots(g, ctx, 1)
    }

    /// [`Self::load`] with caches for `slots` sequences of `ctx` positions each, which
    /// [`Self::decode_batch`] steps together.
    pub fn load_slots(g: &'g Gguf, ctx: usize, slots: usize) -> anyhow::Result<Self> {
        anyhow::ensure!((1..=MAX_SLOTS).contains(&slots), "1 to {MAX_SLOTS} slots");
        let c = Config::from_gguf(g)?;
        anyhow::ensure!(
            c.embd == 2048
                && c.hc == 4
                && c.hc_rank == 256
                && c.ssm_state == 128
                && c.ssm_k_heads == 16
                && c.ssm_v_heads == 32
                && c.conv_kernel == 4
                && c.heads == 16
                && c.kv_heads == 2
                && c.head_dim == 256
                && c.rope_dims == 64
                && c.experts == 256
                && c.ple_conv == 4
                && c.ple_ngram == 3,
            "the kernels are built for Qwen4-35B-A3B's shapes"
        );
        let down_n = g.info("blk.0.hc_attn_down_inject.weight")?.ne[1];
        let ff = g.info("blk.0.ffn_gate_exps.weight")?.ne[1];
        let use_graphs = std::env::var("TEENY_QWEN4_GRAPH").as_deref() != Ok("0");
        let cuda = Cuda::try_new()?;
        let count = i32::try_from(cuda.list_devices()?.len())?;
        anyhow::ensure!(count > 0, "no CUDA GPU");
        let mut gpus = Vec::new();
        let mut free = Vec::new();
        for id in 0..count {
            let dev = CudaDevice::try_new(id)?;
            dev.make_current()?;
            graph::use_stream(std::ptr::null_mut());
            let stream = graph::new_stream()?;
            let k = Kernels::load()?;
            let s = Scratch::new(&c, down_n, ff)?;
            free.push(mem::mem_info()?.0.saturating_sub(RESERVE));
            let graph = || -> anyhow::Result<Option<StepGraph>> {
                Ok(if use_graphs {
                    Some(StepGraph::on(stream))
                } else {
                    None
                })
            };
            let graphs = [
                graph()?,
                graph()?,
                graph()?,
                graph()?,
                graph()?,
                graph()?,
                graph()?,
                graph()?,
            ];
            // The largest upload: a chunk's residual rows.
            let stage_words = CHUNK * c.hc_dim().max(c.embd);
            gpus.push(Gpu {
                stream,
                dev,
                k,
                s,
                graphs,
                started: false,
                done: Event::new()?,
                sent: Event::new()?,
                staging: [Staging::new(stage_words)?, Staging::new(stage_words)?],
                staged: std::cell::Cell::new(0),
                stage: None,
            });
        }
        let mut order: Vec<usize> = (0..gpus.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(free[i]));
        let out_bytes = Proj::bytes(g, "output.weight")?;
        // The output head on the GPU with the most room, the fastest here: it is the
        // largest single read of a decoded token.
        let mtp_on = c.nextn > 0 && std::env::var("TEENY_QWEN4_MTP").as_deref() != Ok("0");
        let blocks = c.layers + usize::from(mtp_on);
        if mtp_on {
            let l = c.layers;
            anyhow::ensure!(
                !c.is_recurrent(l) && c.compress.get(l).is_some_and(|&r| r > 0),
                "the MTP block should be a sparse attention layer"
            );
        }
        anyhow::ensure!(
            ctx <= MAX_CONTEXT,
            "a context of {ctx}: the attention kernels take at most {MAX_CONTEXT} positions"
        );
        // Each block's bytes apart from its KV rows, and a KV row's bytes (K and V).
        let kv_row = 2 * c.kv_heads * c.head_dim * 2;
        let mut fixed = Vec::with_capacity(blocks);
        for l in 0..blocks {
            let mut b =
                Self::layer_bytes(g, &c, l, ctx, 0)? + (slots - 1) * Self::state_bytes(&c, l, ctx);
            if l == c.layers {
                b += 4 * ((CHUNK + 2) * c.hc_dim() * slots + MTP_ROWS * c.hc * 2 * c.embd);
            }
            fixed.push(b);
        }
        let rows = ctx + KV_PAD;
        // Each block's GPU when attention layers on the GPUs in `spill` keep `near` of
        // their KV rows (the rest in host memory, staged for prompts), or None.
        let place = |near: usize, spill: &[bool], free: &[usize]| -> Option<Vec<usize>> {
            let mut left = free.to_vec();
            left[order[0]] = left[order[0]].saturating_sub(out_bytes);
            let mut staged = vec![false; left.len()];
            let mut at = 0;
            let mut out = Vec::with_capacity(blocks);
            for (l, &base) in fixed.iter().enumerate() {
                loop {
                    let gpu = *order.get(at)?;
                    let attn = !c.is_recurrent(l);
                    let cut = attn && spill[gpu] && near < rows;
                    let mut need = base
                        + if attn {
                            kv_row * if cut { near } else { rows }
                        } else {
                            0
                        };
                    if cut && !staged[gpu] {
                        need += kv_row * window(near, rows);
                    }
                    if need <= left[gpu] {
                        left[gpu] -= need;
                        staged[gpu] |= cut;
                        out.push(gpu);
                        break;
                    }
                    at += 1;
                }
            }
            Some(out)
        };
        let none = vec![false; gpus.len()];
        let (plan, near, spill) = match place(rows, &none, &free) {
            Some(plan) => (plan, rows, none),
            None => {
                // The caches do not fit: the GPUs with a fast link keep their first rows
                // and put the rest in host memory, as many rows kept as fit.
                anyhow::ensure!(
                    slots == 1,
                    "the model does not fit the GPUs ({slots} slots of {ctx})"
                );
                let mut fast = Vec::with_capacity(gpus.len());
                for gpu in &gpus {
                    gpu.enter()?;
                    fast.push(host_link_rate()? >= SPILL_LINK);
                }
                // GPUs other than the output head's allocate nearly nothing after
                // loading (a 105k prompt and an image: 2 MiB), so their reserve goes to
                // caches here; the optional second output head then has no room.
                let mut roomier = free.clone();
                for &i in &order[1..] {
                    roomier[i] += RESERVE - QUIET_RESERVE;
                }
                // The GPUs with a fast link first; past what they make room for, every
                // GPU (a slow link's reads then slow its layers).
                let every = vec![true; gpus.len()];
                let (mut lo, mut hi) = (MIN_NEAR / NEAR_STEP, (rows - 1) / NEAR_STEP);
                let spill = [fast.clone(), every]
                    .into_iter()
                    .find(|sp| {
                        sp.contains(&true)
                            && lo <= hi
                            && place(lo * NEAR_STEP, sp, &roomier).is_some()
                    })
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "the model does not fit the GPUs ({ctx} positions, even with KV rows \
                             past {MIN_NEAR} in host memory)"
                        )
                    })?;
                if spill != fast {
                    eprintln!(
                        "GPUs {:?}, on a slow host link, keep KV rows in host memory too",
                        (0..fast.len()).filter(|&i| !fast[i]).collect::<Vec<_>>()
                    );
                }
                let fits = |near: usize| place(near, &spill, &roomier);
                while lo < hi {
                    let mid = (lo + hi).div_ceil(2);
                    if fits(mid * NEAR_STEP).is_some() {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                let near = lo * NEAR_STEP;
                eprintln!(
                    "the caches for {ctx} positions do not fit the GPUs: attention keeps {near} \
                     rows on GPUs {:?} and the rest in host memory",
                    (0..spill.len()).filter(|&i| spill[i]).collect::<Vec<_>>()
                );
                (fits(near).expect("checked above"), near, spill)
            }
        };
        let mut spills = Vec::new();
        for (i, gpu) in gpus.iter_mut().enumerate() {
            if spill[i]
                && near < rows
                && plan
                    .iter()
                    .enumerate()
                    .any(|(l, &p)| p == i && !c.is_recurrent(l))
            {
                gpu.enter()?;
                let words = window(near, rows) * kv_row / 2 / 4;
                gpu.stage = Some((zeros(words)?, zeros(words)?));
            }
        }
        let near_on = |gpu: usize| if spill[gpu] { near } else { rows };
        let mut layers = Vec::with_capacity(c.layers);
        for (l, &gpu) in plan.iter().enumerate().take(c.layers) {
            gpus[gpu].enter()?;
            layers.push(Self::load_layer(
                g,
                &c,
                l,
                gpu,
                ctx,
                near_on(gpu),
                &mut spills,
            )?);
            eprint!("\rloaded layer {}/{} on GPU {gpu}", l + 1, c.layers);
        }
        let mtp_layer = if mtp_on {
            let l = c.layers;
            let gpu = plan[l];
            gpus[gpu].enter()?;
            let p = |n: &str| format!("blk.{l}.nextn.{n}");
            let layer = Self::load_layer(g, &c, l, gpu, ctx, near_on(gpu), &mut spills)?;
            eprint!(" and the MTP block on GPU {gpu}");
            Some((
                layer,
                Proj::load(g, &p("eh_proj.weight"))?,
                f32s(g, &p("enorm.weight"))?,
                f32s(g, &p("hnorm.weight"))?,
                zeros(MTP_ROWS * c.hc * 2 * c.embd)?,
                zeros((CHUNK + 2) * c.hc_dim())?,
            ))
        } else {
            None
        };
        eprintln!();
        let out_gpu = order[0];
        gpus[out_gpu].enter()?;
        let mtp = match mtp_layer {
            Some((layer, eh, enorm, hnorm, input, h)) => {
                let p = |n: &str| format!("blk.{}.nextn.{n}", c.layers);
                Some(Mtp {
                    layer,
                    eh,
                    enorm,
                    hnorm,
                    head: Mix {
                        norm: f32s(g, &p("hc_head_norm.weight"))?,
                        down: Proj::load(g, &p("hc_head_down.weight"))?,
                        up: Proj::load(g, &p("hc_head_up.weight"))?,
                    },
                    input,
                    h,
                    base: -2,
                    len: 2,
                    done: 0,
                    drafted: 0,
                })
            }
            None => None,
        };
        let head = Mix {
            norm: f32s(g, "output_hc_norm.weight")?,
            down: Proj::load(g, "output_hc_down.weight")?,
            up: Proj::load(g, "output_hc_up.weight")?,
        };
        let out = Proj::load(g, "output.weight")?;
        // The other slots' buffers, on their layers' GPUs.
        let mut seqs = vec![Seq::default()];
        for _ in 1..slots {
            let mut seq = Seq::default();
            for l in layers.iter().chain(mtp.as_ref().map(|m| &m.layer)) {
                gpus[l.gpu].enter()?;
                seq.layers.push(Self::alloc_state(&c, l, ctx)?);
            }
            if let Some(m) = &mtp {
                gpus[m.layer.gpu].enter()?;
                seq.mtp = MtpRows {
                    h: zeros((CHUNK + 2) * c.hc_dim())?,
                    base: -2,
                    len: 2,
                    done: 0,
                    drafted: 0,
                };
            }
            seqs.push(seq);
        }
        let side = Self::load_side(g, &c, &gpus, &layers, mtp.as_ref(), out_gpu, out_bytes)?;
        let mut rope_tabs = Vec::with_capacity(slots);
        for _ in 0..slots {
            let mut per = Vec::with_capacity(gpus.len());
            for gpu in &gpus {
                gpu.enter()?;
                per.push(zeros((ctx + ROPE_AHEAD) * 3)?);
            }
            rope_tabs.push(per);
        }
        Ok(Self {
            g,
            cfg: c,
            gpus,
            layers,
            mtp,
            mtp_out_rows: 0,
            head,
            out,
            out_gpu,
            side,
            groups: [None, None],
            ctx,
            near,
            window: if near < ctx + KV_PAD {
                window(near, ctx + KV_PAD)
            } else {
                0
            },
            _spills: spills,
            tokens: Vec::new(),
            parity: 0,
            graphing: false,
            use_graphs,
            slot: 0,
            snapping: false,
            verified: vec![0; slots],
            seqs,
            cur: 0,
            lag: vec![false; slots],
            rope_tabs,
            rope_on: vec![false; slots],
            vision: None,
            images: std::collections::HashMap::new(),
            kept: Vec::new(),
            _cuda: cuda,
        })
    }

    /// The [`Side`] head, where the last layers are on another GPU with room for it
    /// (unless TEENY_QWEN4_PIPELINE=0).
    fn load_side(
        g: &Gguf,
        c: &Config,
        gpus: &[Gpu],
        layers: &[Layer],
        mtp: Option<&Mtp>,
        out_gpu: usize,
        out_bytes: usize,
    ) -> anyhow::Result<Option<Side>> {
        if std::env::var("TEENY_QWEN4_PIPELINE").as_deref() == Ok("0") {
            return Ok(None);
        }
        let Some(last) = layers.last() else {
            return Ok(None);
        };
        let gpu = mtp.map_or(last.gpu, |m| m.layer.gpu);
        // Two GPUs, the first layers on the head's: the pipeline's shape.
        if gpu == out_gpu || layers[0].gpu != out_gpu || last.gpu != gpu {
            return Ok(None);
        }
        gpus[gpu].enter()?;
        if mem::mem_info()?.0 < out_bytes + (256 << 20) {
            eprintln!("no room for a second output head on GPU {gpu}");
            return Ok(None);
        }
        let mix = |p: &str| -> anyhow::Result<Mix> {
            Ok(Mix {
                norm: f32s(g, &format!("{p}hc_head_norm.weight"))?,
                down: Proj::load(g, &format!("{p}hc_head_down.weight"))?,
                up: Proj::load(g, &format!("{p}hc_head_up.weight"))?,
            })
        };
        let head = Mix {
            norm: f32s(g, "output_hc_norm.weight")?,
            down: Proj::load(g, "output_hc_down.weight")?,
            up: Proj::load(g, "output_hc_up.weight")?,
        };
        let mtp_head = match mtp {
            Some(_) => Some(mix(&format!("blk.{}.nextn.", c.layers))?),
            None => None,
        };
        Ok(Some(Side {
            gpu,
            out: Proj::load(g, "output.weight")?,
            head,
            mtp_head,
            picks: [Staging::new(2 * HEAD_ROWS)?, Staging::new(2 * HEAD_ROWS)?],
        }))
    }

    /// The bytes of one sequence's buffers on layer `l` ([`LayerState`]).
    fn state_bytes(c: &Config, l: usize, ctx: usize) -> usize {
        let words = c.ssm_v_heads * c.ssm_state * c.ssm_state;
        let ring = (c.conv_kernel - 1) * c.conv_dim();
        let mut b = if c.is_recurrent(l) {
            4 * (words + 2 * ring + MAX_DRAFTS * (words + ring))
        } else {
            let mut b = 2 * (ctx + KV_PAD) * c.kv_heads * c.head_dim * 2;
            if c.compress.get(l).is_some_and(|&r| r > 0) {
                b += 4 * (RAW_RING + ctx / KPOOL + 1) * c.idx_dim;
            }
            b
        };
        if l == c.ple_layer {
            b += 4 * (1 + MAX_DRAFTS) * (c.ple_conv - 1) * c.ple_ngram * c.hc_dim();
        }
        b
    }

    /// A new sequence's zeroed buffers on `layer` (its GPU current).
    fn alloc_state(c: &Config, layer: &Layer, ctx: usize) -> anyhow::Result<LayerState> {
        let mut st = LayerState::default();
        match &layer.mixer {
            Mixer::Gdn { .. } => {
                let ring = (c.conv_kernel - 1) * c.conv_dim();
                let words = c.ssm_v_heads * c.ssm_state * c.ssm_state;
                st.rings = [zeros(ring)?, zeros(ring)?];
                st.state = zeros(words)?;
                st.snap = zeros(MAX_DRAFTS * (words + ring))?;
            }
            Mixer::Attn { idx, .. } => {
                let kv = (ctx + KV_PAD) * c.kv_heads * c.head_dim;
                st.kc = zeros(kv / 2)?;
                st.vc = zeros(kv / 2)?;
                if idx.is_some() {
                    st.raw = zeros(RAW_RING * c.idx_dim)?;
                    st.pooled = zeros((ctx / KPOOL + 1) * c.idx_dim)?;
                }
            }
        }
        if layer.ple.is_some() {
            let hist = (c.ple_conv - 1) * c.ple_ngram * c.hc_dim();
            st.hist = zeros(hist)?;
            st.psnap = zeros(MAX_DRAFTS * hist)?;
        }
        Ok(st)
    }

    /// Layer `li` (the MTP block's past the trunk's).
    fn layer_at(&self, li: usize) -> &Layer {
        match self.layers.get(li) {
            Some(l) => l,
            None => &self.mtp.as_ref().expect("an MTP layer index").layer,
        }
    }

    fn layer_count(&self) -> usize {
        self.layers.len() + usize::from(self.mtp.is_some())
    }

    /// The selected slot's buffers on layer `li`.
    fn live(&self, li: usize) -> LayerState {
        let l = self.layer_at(li);
        let mut st = LayerState::default();
        match &l.mixer {
            Mixer::Gdn {
                rings, state, snap, ..
            } => {
                st.rings = *rings;
                st.state = *state;
                st.snap = *snap;
            }
            Mixer::Attn { kc, vc, idx, .. } => {
                st.kc = *kc;
                st.vc = *vc;
                if let Some(ix) = idx {
                    st.raw = ix.raw;
                    st.pooled = ix.pooled;
                }
            }
        }
        if let Some(p) = &l.ple {
            st.hist = p.hist;
            st.psnap = p.snap;
        }
        st
    }

    fn set_live(&mut self, li: usize, st: LayerState) {
        let l = match self.layers.get_mut(li) {
            Some(l) => l,
            None => &mut self.mtp.as_mut().expect("an MTP layer index").layer,
        };
        match &mut l.mixer {
            Mixer::Gdn {
                rings, state, snap, ..
            } => {
                *rings = st.rings;
                *state = st.state;
                *snap = st.snap;
            }
            Mixer::Attn { kc, vc, idx, .. } => {
                *kc = st.kc;
                *vc = st.vc;
                if let Some(ix) = idx {
                    ix.raw = st.raw;
                    ix.pooled = st.pooled;
                }
            }
        }
        if let Some(p) = &mut l.ple {
            p.hist = st.hist;
            p.snap = st.psnap;
        }
    }

    /// The number of slots [`Self::load_slots`] made.
    pub fn slots(&self) -> usize {
        self.seqs.len()
    }

    /// The slot the single-sequence calls ([`Self::forward`], drafting, [`Self::save`]
    /// ...) work on.
    pub fn selected(&self) -> usize {
        self.cur
    }

    /// Makes `slot` the one the single-sequence calls work on.
    pub fn select(&mut self, slot: usize) -> anyhow::Result<()> {
        anyhow::ensure!(slot < self.seqs.len(), "slot {slot} of {}", self.seqs.len());
        if slot == self.cur {
            return Ok(());
        }
        let (old, n) = (self.cur, self.layer_count());
        let mut parked = std::mem::take(&mut self.seqs[old]);
        parked.layers = (0..n).map(|li| self.live(li)).collect();
        parked.tokens = std::mem::take(&mut self.tokens);
        parked.parity = self.parity;
        let mut next = std::mem::take(&mut self.seqs[slot]);
        for (li, st) in next.layers.iter().enumerate() {
            self.set_live(li, *st);
        }
        self.tokens = std::mem::take(&mut next.tokens);
        self.parity = next.parity;
        if let Some(m) = &mut self.mtp {
            parked.mtp = MtpRows {
                h: m.h,
                base: m.base,
                len: m.len,
                done: m.done,
                drafted: m.drafted,
            };
            let r = next.mtp;
            (m.h, m.base, m.len, m.done, m.drafted) = (r.h, r.base, r.len, r.done, r.drafted);
        }
        self.seqs[old] = parked;
        self.seqs[slot] = next;
        self.cur = slot;
        Ok(())
    }

    /// A layer's bytes on its GPU with `kv_rows` of its KV rows there.
    fn layer_bytes(
        g: &Gguf,
        c: &Config,
        l: usize,
        ctx: usize,
        kv_rows: usize,
    ) -> anyhow::Result<usize> {
        let mut total = 0;
        let prefix = format!("blk.{l}.");
        for (name, info) in &g.tensors {
            if !name.starts_with(&prefix) {
                continue;
            }
            total += if name.contains("_exps") || info.ne.len() == 1 || info.kind == Kind::F32 {
                g.raw(name)?.len()
            } else {
                Proj::bytes(g, name)?
            };
        }
        if c.is_recurrent(l) {
            total += 4
                * MAX_DRAFTS
                * (c.ssm_v_heads * c.ssm_state * c.ssm_state + (c.conv_kernel - 1) * c.conv_dim());
        } else {
            total += 2 * kv_rows * c.kv_heads * c.head_dim * 2;
            if c.compress[l] > 0 {
                // f32 indexer weights over their Q8 estimate, and the indexer caches.
                total += 3 * c.embd * (c.idx_heads + 1) * c.idx_dim
                    + 4 * (RAW_RING + ctx / KPOOL + 1) * c.idx_dim;
            }
        }
        Ok(total + (16 << 20))
    }

    fn load_mix(g: &Gguf, p: &str) -> anyhow::Result<Mix> {
        Ok(Mix {
            norm: f32s(g, &format!("{p}_norm.weight"))?,
            down: Proj::load(g, &format!("{p}_down_inject.weight"))?,
            up: Proj::load(g, &format!("{p}_up.weight"))?,
        })
    }

    /// Layer `l` on `gpu` (current), its first `near` KV rows on the GPU and the rest
    /// in host memory (kept in `spills`) when that is fewer than all.
    fn load_layer(
        g: &Gguf,
        c: &Config,
        l: usize,
        gpu: usize,
        ctx: usize,
        near: usize,
        spills: &mut Vec<mem::Spilled>,
    ) -> anyhow::Result<Layer> {
        let p = |n: &str| format!("blk.{l}.{n}");
        let mixer = if c.is_recurrent(l) {
            Mixer::Gdn {
                qkvz: Proj::load(g, &p("attn_qkv_gate.weight"))?,
                ba: Proj::load(g, &p("ssm_beta_alpha.weight"))?,
                conv: f32s(g, &p("ssm_conv1d.weight"))?,
                dt: f32s(g, &p("ssm_dt.bias"))?,
                a: f32s(g, &p("ssm_a"))?,
                norm: f32s(g, &p("ssm_norm.weight"))?,
                out: Proj::load(g, &p("ssm_out.weight"))?,
                rings: [
                    zeros((c.conv_kernel - 1) * c.conv_dim())?,
                    zeros((c.conv_kernel - 1) * c.conv_dim())?,
                ],
                state: zeros(c.ssm_v_heads * c.ssm_state * c.ssm_state)?,
                snap: zeros(
                    MAX_DRAFTS
                        * (c.ssm_v_heads * c.ssm_state * c.ssm_state
                            + (c.conv_kernel - 1) * c.conv_dim()),
                )?,
            }
        } else {
            // KV_PAD spare rows: qwen4_attn_fa's last key tile may run past ctx.
            let kv = (ctx + KV_PAD) * c.kv_heads * c.head_dim;
            Mixer::Attn {
                q: Proj::load(g, &p("attn_q.weight"))?,
                k: Proj::load(g, &p("attn_k.weight"))?,
                v: Proj::load(g, &p("attn_v.weight"))?,
                q_norm: f32s(g, &p("attn_q_norm.weight"))?,
                k_norm: f32s(g, &p("attn_k_norm.weight"))?,
                out: Proj::load(g, &p("attn_output.weight"))?,
                kc: kv_buf(kv * 2, near * c.kv_heads * c.head_dim * 2, spills)?,
                vc: kv_buf(kv * 2, near * c.kv_heads * c.head_dim * 2, spills)?,
                idx: if c.compress[l] > 0 {
                    anyhow::ensure!(
                        c.compress[l] == KPOOL
                            && c.idx_top_k / KPOOL == IDX_TOP
                            && c.idx_heads == 4
                            && c.idx_dim == 128,
                        "layer {l}: the indexer kernels take 4 heads of 128, blocks of 4, top 512"
                    );
                    Some(Idx {
                        q: f32s(g, &p("indexer.q_proj.weight"))?,
                        k: f32s(g, &p("indexer.k_proj.weight"))?,
                        q_norm: f32s(g, &p("indexer.q_norm.weight"))?,
                        k_norm: f32s(g, &p("indexer.k_norm.weight"))?,
                        raw: zeros(RAW_RING * c.idx_dim)?,
                        pooled: zeros((ctx / KPOOL + 1) * c.idx_dim)?,
                    })
                } else {
                    None
                },
            }
        };
        let ple = if l == c.ple_layer {
            Some(Ple {
                key: Proj::load(g, &p("ple_key.weight"))?,
                value: Proj::load(g, &p("ple_value.weight"))?,
                nk: f32s(g, &p("ple_norm_key.weight"))?,
                nq: f32s(g, &p("ple_norm_query.weight"))?,
                nc: f32s(g, &p("ple_norm_conv.weight"))?,
                conv: f32s(g, &p("ple_conv1d.weight"))?,
                hist: zeros((c.ple_conv - 1) * c.ple_ngram * c.hc_dim())?,
                snap: zeros(MAX_DRAFTS * (c.ple_conv - 1) * c.ple_ngram * c.hc_dim())?,
            })
        } else {
            None
        };
        Ok(Layer {
            gpu,
            attn_mix: Self::load_mix(g, &p("hc_attn"))?,
            mixer,
            ffn_mix: Self::load_mix(g, &p("hc_ffn"))?,
            ffn: Ffn {
                router: {
                    let mut w = g.f32(&p("ffn_gate_inp.weight"))?;
                    w.extend(g.f32(&p("ffn_gate_inp_shexp.weight"))?);
                    upload(&w)?
                },
                gate: Experts::load(g, &p("ffn_gate_exps.weight"))?,
                up: Experts::load(g, &p("ffn_up_exps.weight"))?,
                down: Experts::load(g, &p("ffn_down_exps.weight"))?,
                sh_gate: Proj::load(g, &p("ffn_gate_shexp.weight"))?,
                sh_up: Proj::load(g, &p("ffn_up_shexp.weight"))?,
                sh_down: Proj::load(g, &p("ffn_down_shexp.weight"))?,
            },
            ple,
        })
    }

    pub fn context(&self) -> usize {
        self.ctx
    }

    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    /// Forgets the conversation: zeroes every recurrent state.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        self.flush()?;
        let c = &self.cfg;
        for l in &self.layers {
            self.gpus[l.gpu].enter()?;
            if let Mixer::Gdn { rings, state, .. } = &l.mixer {
                for r in rings {
                    // Safety: the rings and state hold these many words.
                    unsafe { mem::zero_words(*r, (c.conv_kernel - 1) * c.conv_dim())? };
                }
                unsafe { mem::zero_words(*state, c.ssm_v_heads * c.ssm_state * c.ssm_state)? };
            }
            if let Some(p) = &l.ple {
                unsafe { mem::zero_words(p.hist, (c.ple_conv - 1) * c.ple_ngram * c.hc_dim())? };
            }
        }
        if let Some(m) = &mut self.mtp {
            self.gpus[m.layer.gpu].enter()?;
            // Safety: h holds CHUNK + 2 rows.
            unsafe { mem::zero_words(m.h, 2 * c.hc_dim())? };
            m.base = -2;
            m.len = 2;
            m.done = 0;
        }
        self.tokens.clear();
        self.parity = 0;
        self.lag[self.cur] = false;
        Ok(())
    }

    /// How many prompt tokens to feed at a time when the caller wants to check in
    /// between (a client may leave).
    pub fn piece(&self) -> usize {
        4 * CHUNK
    }

    /// The state a conversation of `n` or fewer tokens overwrites: the recurrent
    /// states, the n-gram history, and the first `n` rows of the attention and indexer
    /// caches. A short unrelated request can then run, and [`Self::restore`] put back
    /// the longer conversation without reading it again.
    pub fn save(&self, n: usize) -> anyhow::Result<Snapshot> {
        anyhow::ensure!(
            self.groups.iter().flatten().all(|g| g.finished),
            "a pipeline group is half done (flush first)"
        );
        let n = n.min(self.tokens.len());
        for gpu in &self.gpus {
            gpu.enter()?;
            synchronize()?;
        }
        let mut bufs = Vec::new();
        for (gpu, dev, len) in self.regions(n) {
            self.gpus[gpu].enter()?;
            let mut b = vec![0u8; len];
            // Safety: regions() gives spans inside the buffers' allocations.
            unsafe { mem::copy_d_to_h(b.as_mut_ptr(), dev, len)? };
            bufs.push(b);
        }
        let (mut mtp_h, mut mtp_base, mut mtp_done) = (Vec::new(), 0, (0, 0));
        if let Some(m) = &self.mtp {
            self.gpus[m.layer.gpu].enter()?;
            mtp_h = vec![0f32; m.len * self.cfg.hc_dim()];
            // Safety: h holds `len` rows.
            unsafe { mem::copy_d_to_h(mtp_h.as_mut_ptr(), m.h, mtp_h.len())? };
            mtp_base = m.base;
            mtp_done = (m.done, m.drafted);
        }
        Ok(Snapshot {
            n,
            tokens: self.tokens.clone(),
            parity: self.parity,
            bufs,
            mtp_h,
            mtp_base,
            mtp_done,
            lag: self.lag[self.cur],
        })
    }

    /// Puts back what [`Self::save`] saved. The caller makes sure that since then no
    /// conversation went past the snapshot's `n` tokens, nor did the engine reload.
    pub fn restore(&mut self, snap: &Snapshot) -> anyhow::Result<()> {
        self.flush()?;
        for ((gpu, dev, len), b) in self.regions(snap.n).into_iter().zip(&snap.bufs) {
            self.gpus[gpu].enter()?;
            anyhow::ensure!(b.len() == len, "a snapshot of another engine");
            // Safety: as in save().
            unsafe { mem::copy_h_to_d(dev, b.as_ptr(), len)? };
        }
        let hcd = self.cfg.hc_dim();
        if let Some(m) = &mut self.mtp {
            self.gpus[m.layer.gpu].enter()?;
            // Safety: at most CHUNK + 2 rows were saved.
            unsafe { mem::copy_h_to_d(m.h, snap.mtp_h.as_ptr(), snap.mtp_h.len())? };
            m.len = snap.mtp_h.len() / hcd;
            m.base = snap.mtp_base;
            (m.done, m.drafted) = snap.mtp_done;
        }
        for gpu in &self.gpus {
            gpu.enter()?;
            synchronize()?;
        }
        self.tokens.clone_from(&snap.tokens);
        self.parity = snap.parity;
        self.lag[self.cur] = snap.lag;
        Ok(())
    }

    /// The GPU spans save() keeps, in a fixed order: (GPU, address, bytes).
    fn regions(&self, n: usize) -> Vec<(usize, Ptr, usize)> {
        let c = &self.cfg;
        let mut out = Vec::new();
        for l in self
            .layers
            .iter()
            .chain(self.mtp.as_ref().map(|m| &m.layer))
        {
            let g = l.gpu;
            match &l.mixer {
                Mixer::Gdn { rings, state, .. } => {
                    for r in rings {
                        out.push((g, *r, 4 * (c.conv_kernel - 1) * c.conv_dim()));
                    }
                    out.push((g, *state, 4 * c.ssm_v_heads * c.ssm_state * c.ssm_state));
                }
                Mixer::Attn { kc, vc, idx, .. } => {
                    let row = 2 * c.kv_heads * c.head_dim;
                    out.push((g, *kc, n * row));
                    out.push((g, *vc, n * row));
                    if let Some(ix) = idx {
                        out.push((g, ix.raw, 4 * n.min(RAW_RING) * c.idx_dim));
                        out.push((g, ix.pooled, 4 * (n / KPOOL) * c.idx_dim));
                    }
                }
            }
            if let Some(p) = &l.ple {
                out.push((g, p.hist, 4 * (c.ple_conv - 1) * c.ple_ngram * c.hc_dim()));
            }
        }
        out
    }

    /// Feeds `tokens` without the logits after them: a long prompt's pieces before its
    /// last. Nothing waits for the GPUs, so the next piece's chunks queue behind these
    /// and both GPUs stay busy; [`Self::forward`]'s head would drain them every piece
    /// (16% of reading a 60k prompt in 4096-token pieces).
    pub fn feed(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        anyhow::ensure!(!tokens.is_empty(), "no tokens to feed");
        self.flush()?;
        self.settle()?;
        anyhow::ensure!(
            self.tokens.len() + tokens.len() <= self.ctx,
            "the context holds {} positions",
            self.ctx
        );
        for part in tokens.chunks(CHUNK) {
            let pos0 = self.tokens.len();
            let at = self.chunk(part)?;
            if self.mtp_live() {
                self.stash(at, part.len())?;
                self.catch_up(pos0, part)?;
            }
        }
        Ok(())
    }

    /// Feeds `tokens` and returns the logits after the last.
    pub fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(!tokens.is_empty(), "no tokens to feed");
        self.flush()?;
        self.settle()?;
        anyhow::ensure!(
            self.tokens.len() + tokens.len() <= self.ctx,
            "the context holds {} positions",
            self.ctx
        );
        let (mut last, mut at) = (0, self.out_gpu);
        let parts = tokens.len().div_ceil(CHUNK);
        for (i, part) in tokens.chunks(CHUNK).enumerate() {
            let pos0 = self.tokens.len();
            at = self.chunk(part)?;
            last = part.len();
            if self.mtp_live() {
                self.stash(at, last)?;
                if i + 1 < parts {
                    self.catch_up(pos0, part)?;
                }
            }
        }
        // The head reads only the last chunk: a residual moved back after every chunk
        // would hold the first GPU's next chunk until the last GPU finished.
        if at != self.out_gpu {
            self.cross(at, self.out_gpu, last)?;
        }
        let logits = self.head(false, last - 1, 1, false)?.logits();
        if self.mtp_live() {
            let pos0 = self.tokens.len() - last;
            let part = self.tokens[pos0..].to_vec();
            self.catch_up(pos0, &part)?;
        }
        Ok(logits)
    }

    /// Whether the MTP block is loaded, so [`Self::draft`] can be used.
    pub fn can_draft(&self) -> bool {
        self.mtp_live()
    }

    /// Whether the MTP block is loaded, so the selected slot keeps its rows.
    fn mtp_live(&self) -> bool {
        self.mtp.is_some()
    }

    /// Runs the MTP block over the rows the selected slot's batched steps left it
    /// (their trunk residuals were kept), so it can draft again. Batches skip the block
    /// so that each step's weights are read once for all the slots.
    fn settle(&mut self) -> anyhow::Result<()> {
        if !self.lag[self.cur] {
            return Ok(());
        }
        let done = self
            .mtp
            .as_ref()
            .expect("lag is only set with a block")
            .done;
        if done < self.tokens.len() {
            let part = self.tokens[done..].to_vec();
            self.catch_up(done, &part)?;
        }
        self.lag[self.cur] = false;
        Ok(())
    }

    /// The MTP block's logits for the token after `next`, the trunk having read every
    /// token before `next`. The trunk must read `next` next (as [`Self::verify`]'s first).
    pub fn draft(&mut self, next: u32) -> anyhow::Result<Vec<f32>> {
        Ok(self.draft_head(next, false)?.logits())
    }

    /// Greedy drafts of the `k` tokens after `next` (the first of equal logits): the
    /// first as [`Self::draft`], each later one by the MTP block again over its own
    /// output and the draft before (llama.cpp's draft-mtp). A later draft's row is
    /// redone from the trunk's residual once the trunk has read its token.
    pub fn draft_picks(&mut self, next: u32, k: usize) -> anyhow::Result<Vec<u32>> {
        anyhow::ensure!(
            (1..=MAX_DRAFTS).contains(&k),
            "drafts 1 to {MAX_DRAFTS} tokens"
        );
        let mut out = self.draft_head(next, true)?.picks();
        let p = self.tokens.len();
        let hcd = self.cfg.hc_dim();
        while out.len() < k {
            let mg = self.mtp.as_ref().expect("draft_head checked").layer.gpu;
            // The last row's output residual, the last of the MTP GPU's rows.
            let h = self.gpus[mg].s.r + ((self.mtp_out_rows - 1) * hcd * 4) as Ptr;
            let d = *out.last().expect("one draft at least");
            self.mtp_rows(p + out.len(), &[d], h, Self::CHAIN_SLOT)?;
            self.mtp_out_rows = 1;
            if mg != self.out_gpu {
                self.cross(mg, self.out_gpu, 1)?;
            }
            self.slot = Self::CHAIN_SLOT;
            let head = self.head(true, 0, 1, true);
            self.slot = 0;
            out.push(head?.picks()[0]);
        }
        Ok(out)
    }

    fn draft_head(&mut self, next: u32, pick: bool) -> anyhow::Result<Head> {
        anyhow::ensure!(self.mtp_live(), "no MTP block loaded");
        self.flush()?;
        self.settle()?;
        let p = self.tokens.len();
        let m = self.mtp.as_ref().context("no MTP block loaded")?;
        // The rows since the last done, then `next`'s: one after wrong drafts, one
        // more for each right one (its row the verify left, or a chained draft made
        // from the MTP block's own residual).
        let first = m.done;
        anyhow::ensure!(
            first <= p && p - first <= MAX_DRAFTS,
            "the MTP block is {} rows behind",
            p + 1 - first
        );
        let at = first as isize - 1 - m.base;
        anyhow::ensure!(
            at >= 0 && at as usize + p + 1 - first <= m.len,
            "the MTP block lost its trunk rows"
        );
        let mg = m.layer.gpu;
        let mut tokens = self.tokens[first..].to_vec();
        tokens.push(next);
        let t = tokens.len();
        let h = m.h + (at as usize * self.cfg.hc_dim() * 4) as Ptr;
        self.mtp_rows(first, &tokens, h, Self::mtp_slot(t))?;
        self.mtp_out_rows = t;
        if mg != self.out_gpu {
            self.cross(mg, self.out_gpu, t)?;
        }
        self.slot = Self::mtp_slot(t);
        let head = self.head(true, t - 1, 1, pick);
        self.slot = 0;
        let m = self.mtp.as_mut().expect("checked above");
        m.done = p + 1;
        m.drafted = next;
        head
    }

    /// Reads `tokens` (the next token and drafts of those after) and returns the logits
    /// after each. Wrong drafts are then taken back by [`Self::rollback`].
    pub fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        let all = self.verify_head(tokens, false)?.logits();
        Ok(all
            .chunks_exact(self.cfg.vocab)
            .map(<[f32]>::to_vec)
            .collect())
    }

    /// [`Self::verify`]'s greedy picks (the first of equal logits).
    pub fn verify_picks(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<u32>> {
        Ok(self.verify_head(tokens, true)?.picks())
    }

    /// One decode step of several sequences at once: each `(slot, token)` reads its
    /// token, and the greedy pick after each comes back in order. The weights are read
    /// once for all the rows, which is what makes concurrent requests cheaper than
    /// their turns. The MTP block is skipped; each slot keeps its trunk rows, which
    /// [`Self::draft_batch`] or [`Self::settle`] runs it over later.
    pub fn decode_batch(&mut self, rows: &[(usize, u32)]) -> anyhow::Result<Vec<u32>> {
        let feeds: Vec<(usize, &[u32])> = rows
            .iter()
            .map(|(slot, tok)| (*slot, std::slice::from_ref(tok)))
            .collect();
        self.feed_batch(&feeds, false)
    }

    /// [`Self::verify_picks`] for several slots in one pass: each `(slot, tokens)`
    /// reads its next token and its drafts (none, perhaps), and the greedy picks after
    /// each come back per slot. Wrong drafts are taken back by [`Self::rollback_slot`].
    pub fn verify_batch(&mut self, rows: &[(usize, Vec<u32>)]) -> anyhow::Result<Vec<Vec<u32>>> {
        for (slot, toks) in rows {
            anyhow::ensure!(
                (1..=1 + MAX_DRAFTS).contains(&toks.len()),
                "slot {slot} verifies {} tokens",
                toks.len()
            );
        }
        let feeds: Vec<(usize, &[u32])> = rows.iter().map(|(s, t)| (*s, t.as_slice())).collect();
        let mut picks = self.feed_batch(&feeds, true)?.into_iter();
        Ok(rows
            .iter()
            .map(|(_, t)| picks.by_ref().take(t.len()).collect())
            .collect())
    }

    /// Feeds each `(slot, tokens)` in one pass over the weights, returning the greedy
    /// pick after every token; `snapping` keeps the recurrent states for a rollback.
    fn feed_batch(
        &mut self,
        feeds: &[(usize, &[u32])],
        snapping: bool,
    ) -> anyhow::Result<Vec<u32>> {
        self.flush()?;
        let c = self.cfg.clone();
        let at = self.begin_feeds(feeds)?;
        self.snapping = snapping;
        let ran = self.batch_pass(&c, &at);
        self.snapping = false;
        if ran.is_err() {
            self.drop_feeds(&at);
        }
        let picks = ran?;
        self.end_feeds(&at, snapping);
        Ok(picks)
    }

    /// Checks a batch's feeds, readies its slots' MTP rows and appends its tokens,
    /// returning each slot's (slot, first position, tokens).
    fn begin_feeds(
        &mut self,
        feeds: &[(usize, &[u32])],
    ) -> anyhow::Result<Vec<(usize, usize, usize)>> {
        let b = feeds.len();
        anyhow::ensure!(
            (1..=self.seqs.len()).contains(&b),
            "a batch of {b} rows with {} slots",
            self.seqs.len()
        );
        let total: usize = feeds.iter().map(|(_, t)| t.len()).sum();
        anyhow::ensure!(total <= HEAD_ROWS, "a batch of {total} tokens");
        for (i, &(slot, toks)) in feeds.iter().enumerate() {
            anyhow::ensure!(slot < self.seqs.len(), "no slot {slot}");
            anyhow::ensure!(!toks.is_empty(), "slot {slot} feeds no tokens");
            anyhow::ensure!(
                feeds[..i].iter().all(|&(o, _)| o != slot),
                "slot {slot} twice in a batch"
            );
            let len = self.slot_tokens(slot).len();
            anyhow::ensure!(
                len + toks.len() <= self.ctx,
                "slot {slot}'s context is full"
            );
        }
        if self.mtp.is_some() {
            // A slot whose kept rows would outgrow their buffer runs the block now.
            let full: Vec<usize> = feeds
                .iter()
                .filter(|&&(slot, t)| self.lag[slot] && self.slot_mtp(slot).len + t.len() > CHUNK)
                .map(|&(slot, _)| slot)
                .collect();
            if !full.is_empty() {
                self.flush()?;
                let back = self.cur;
                for slot in full {
                    self.select(slot)?;
                    self.settle()?;
                }
                self.select(back)?;
            }
            for &(slot, toks) in feeds {
                let pos0 = self.slot_tokens(slot).len();
                let mut m = self.slot_mtp(slot);
                if m.done > pos0 && toks.first() != Some(&m.drafted) {
                    // The last draft's row paired a token the trunk is not reading.
                    m.done = pos0;
                    self.set_slot_mtp(slot, m);
                }
            }
        }
        let mut at = Vec::with_capacity(b);
        for &(slot, toks) in feeds {
            let all = if slot == self.cur {
                &mut self.tokens
            } else {
                &mut self.seqs[slot].tokens
            };
            at.push((slot, all.len(), toks.len()));
            all.extend_from_slice(toks);
        }
        for &(slot, pos0, t) in &at {
            if let Err(e) = self.write_rope(slot, pos0, pos0 + t) {
                self.drop_feeds(&at);
                return Err(e);
            }
        }
        Ok(at)
    }

    /// Takes back [`Self::begin_feeds`]'s tokens after a failed pass.
    fn drop_feeds(&mut self, at: &[(usize, usize, usize)]) {
        for &(slot, pos0, _) in at {
            let all = if slot == self.cur {
                &mut self.tokens
            } else {
                &mut self.seqs[slot].tokens
            };
            all.truncate(pos0);
        }
    }

    /// A batch's slots after its pass over every layer.
    fn end_feeds(&mut self, at: &[(usize, usize, usize)], snapping: bool) {
        for &(slot, _, t) in at {
            if slot == self.cur {
                self.parity ^= 1;
            } else {
                self.seqs[slot].parity ^= 1;
            }
            self.lag[slot] |= self.mtp.is_some();
            self.verified[slot] = if snapping { t } else { 0 };
        }
    }

    /// Whether [`Self::group_feed`] can run: the last layers on a second GPU with
    /// room for the [`Side`] head.
    pub fn can_pipeline(&self) -> bool {
        self.side.is_some()
    }

    /// The first layer off the first GPU.
    fn split(&self) -> usize {
        let first = self.layers[0].gpu;
        self.layers
            .iter()
            .position(|l| l.gpu != first)
            .unwrap_or(self.layers.len())
    }

    const fn group_slot(g: usize) -> usize {
        if g == 0 {
            Self::BATCH_SLOT
        } else {
            Self::BATCH_B_SLOT
        }
    }

    /// Starts batch `g` (0 or 1) of a two-group pipeline: [`Self::verify_batch`]'s
    /// feeds (`snapping`) or [`Self::decode_batch`]'s, queued on the first GPU's layers
    /// without waiting. The other group's last layers and head go to the second GPU
    /// first, so each GPU works on one group while the other works on the other;
    /// [`Self::group_collect`] returns the picks. Other calls finish both groups first
    /// ([`Self::flush`]), except [`Self::draft_batch`] and [`Self::rollback_slot`] on
    /// slots not in flight.
    pub fn group_feed(
        &mut self,
        g: usize,
        rows: &[(usize, Vec<u32>)],
        snapping: bool,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(self.side.is_some(), "no pipeline on these GPUs");
        anyhow::ensure!(g < 2 && self.groups[g].is_none(), "group {g} is in flight");
        let other = 1 - g;
        for (slot, toks) in rows {
            anyhow::ensure!(!self.in_flight(*slot), "slot {slot} is in the other group");
            anyhow::ensure!(
                toks.len() <= 1 + MAX_DRAFTS,
                "slot {slot} feeds {} tokens",
                toks.len()
            );
        }
        let feeds: Vec<(usize, &[u32])> = rows.iter().map(|(s, t)| (*s, t.as_slice())).collect();
        let at = self.begin_feeds(&feeds)?;
        let ran = self.group_start(other, &at, snapping);
        self.snapping = false;
        self.slot = 0;
        match ran {
            Ok(ple) => {
                self.groups[g] = Some(Group {
                    at,
                    ple,
                    snapping,
                    finished: false,
                });
                Ok(())
            }
            Err(e) => {
                self.abort_graphs();
                self.drop_feeds(&at);
                Err(e)
            }
        }
    }

    fn in_flight(&self, slot: usize) -> bool {
        self.groups
            .iter()
            .flatten()
            .any(|grp| grp.at.iter().any(|a| a.0 == slot))
    }

    /// [`Self::group_feed`]'s work after the tokens are in: the other group's end,
    /// then this one's first GPU. Returns its n-gram rows, for the rest.
    fn group_start(
        &mut self,
        other: usize,
        at: &[(usize, usize, usize)],
        snapping: bool,
    ) -> anyhow::Result<Vec<f32>> {
        if self.groups[other].as_ref().is_some_and(|o| !o.finished) {
            self.finish_group(other)?;
        }
        let c = self.cfg.clone();
        let total = at.iter().map(|a| a.2).sum();
        let (r, ple) = self.batch_inputs(&c, at)?;
        let g0 = self.layers[0].gpu;
        self.gpus[g0].enter()?;
        // Queued: a waited copy would hold the host until the first GPU's queue, the
        // other group's layers among it, drained.
        self.stage(g0, self.gpus[g0].s.r, &r)?;
        self.graphing = self.use_graphs;
        self.slot = Self::group_slot(1 - other);
        self.gpus[g0].started = false;
        self.snapping = snapping;
        let mut cur = g0;
        self.run_layers_of(0..self.split(), total, 0, Some(at), &ple, &mut cur)?;
        Ok(ple)
    }

    /// Queues group `g`'s last layers and head on the second GPU, its picks copied
    /// back behind them.
    fn finish_group(&mut self, g: usize) -> anyhow::Result<()> {
        let mut grp = self.groups[g].take().expect("callers check");
        let ran = self.finish_pass(g, &grp);
        self.snapping = false;
        self.slot = 0;
        if let Err(e) = ran {
            self.abort_graphs();
            self.drop_feeds(&grp.at);
            return Err(e);
        }
        self.end_feeds(&grp.at, grp.snapping);
        grp.finished = true;
        self.groups[g] = Some(grp);
        Ok(())
    }

    fn finish_pass(&mut self, g: usize, grp: &Group) -> anyhow::Result<()> {
        let total: usize = grp.at.iter().map(|a| a.2).sum();
        let sg = self.side.as_ref().expect("callers check").gpu;
        self.graphing = self.use_graphs;
        self.slot = Self::group_slot(g);
        self.gpus[sg].started = false;
        self.snapping = grp.snapping;
        self.cross(self.layers[0].gpu, sg, total)?;
        let mut cur = sg;
        let (from, to) = (self.split(), self.layers.len());
        self.run_layers_of(from..to, total, 0, Some(&grp.at), &grp.ple, &mut cur)?;
        self.snapping = false;
        if self.mtp.is_some() {
            self.stash_batch(cur, &grp.at)?;
        }
        self.record(sg)?;
        self.head_pass(sg, false, 0, total, true)?;
        self.launch(sg)?;
        self.gpus[sg].enter()?;
        let st = &self.side.as_ref().expect("callers check").picks[g];
        // Safety: the staging holds 2 * HEAD_ROWS words and picks two per row; the
        // host reads it only after `copied`.
        unsafe {
            mem::copy_d_to_h_queued(st.host.cast::<u32>(), self.gpus[sg].s.picks, 2 * total)?
        };
        st.copied.record()?;
        Ok(())
    }

    /// Group `g`'s greedy picks, per slot as fed, once its head has run.
    pub fn group_collect(&mut self, g: usize) -> anyhow::Result<Vec<Vec<u32>>> {
        anyhow::ensure!(g < 2, "no group {g}");
        let Some(grp) = &self.groups[g] else {
            anyhow::bail!("group {g} is not in flight");
        };
        if !grp.finished {
            self.finish_group(g)?;
        }
        let grp = self.groups[g].take().expect("finished above");
        let st = &self
            .side
            .as_ref()
            .expect("a group implies the side head")
            .picks[g];
        st.copied.synchronize()?;
        let mut at = 0;
        Ok(grp
            .at
            .iter()
            .map(|&(_, _, t)| {
                // Safety: the copy above wrote 2 * total words, which `copied` waited for.
                let rows =
                    unsafe { std::slice::from_raw_parts(st.host.cast::<u32>(), 2 * HEAD_ROWS) };
                let picks = rows[2 * at..2 * (at + t)]
                    .iter()
                    .step_by(2)
                    .copied()
                    .collect();
                at += t;
                picks
            })
            .collect())
    }

    /// Queues the end of every group in flight, so other work sees their slots whole.
    pub fn flush(&mut self) -> anyhow::Result<()> {
        for g in 0..2 {
            if self.groups[g].as_ref().is_some_and(|grp| !grp.finished) {
                self.finish_group(g)?;
            }
        }
        Ok(())
    }

    /// [`Self::draft_picks`] of one token for several slots in one pass of the MTP
    /// block: each `(slot, next)` drafts the token after `next`, which the slot reads
    /// next (as [`Self::verify_batch`]'s first). Each slot's pass also covers the rows
    /// its batched steps left the block.
    pub fn draft_batch(&mut self, rows: &[(usize, u32)]) -> anyhow::Result<Vec<u32>> {
        anyhow::ensure!(self.mtp_live(), "no MTP block loaded");
        let b = rows.len();
        anyhow::ensure!(
            (1..=self.seqs.len()).contains(&b),
            "a batch of {b} rows with {} slots",
            self.seqs.len()
        );
        for (i, &(slot, _)) in rows.iter().enumerate() {
            anyhow::ensure!(slot < self.seqs.len(), "no slot {slot}");
            anyhow::ensure!(!self.in_flight(slot), "slot {slot} is in flight");
            anyhow::ensure!(
                rows[..i].iter().all(|&(o, _)| o != slot),
                "slot {slot} twice in a batch"
            );
        }
        let pending = |e: &Self| -> usize {
            rows.iter()
                .map(|&(slot, _)| e.slot_tokens(slot).len() + 1 - e.slot_mtp(slot).done)
                .sum()
        };
        if pending(self) > CHUNK {
            // Long-skipped slots catch up alone, a chunk at a time.
            self.flush()?;
            let back = self.cur;
            for &(slot, _) in rows {
                self.select(slot)?;
                self.settle()?;
            }
            self.select(back)?;
        }
        let total = pending(self);
        let c = self.cfg.clone();
        let hcd = c.hc_dim();
        // Each slot's rows from its first not done, then `next`'s, with its first
        // trunk row (the one before).
        let mut segs = Vec::with_capacity(b);
        let mut emb = Vec::with_capacity(total * c.embd);
        for &(slot, next) in rows {
            let m = self.slot_mtp(slot);
            let toks = self.slot_tokens(slot);
            let (first, p) = (m.done, toks.len());
            anyhow::ensure!(first <= p, "slot {slot}'s MTP block is ahead of it");
            let at = first as isize - 1 - m.base;
            anyhow::ensure!(
                at >= 0 && at as usize + p + 1 - first <= m.len,
                "slot {slot}'s MTP block lost its trunk rows"
            );
            self.embed(toks, first, p, &mut emb)?;
            self.g
                .rows("token_embd.weight", next as usize, 1, &mut emb)?;
            let h = m.h + (at as usize * hcd * 4) as Ptr;
            segs.push((slot, first, p + 1 - first, h));
        }
        let mg = self.mtp.as_ref().expect("checked above").layer.gpu;
        // The side head is on the block's GPU when there is one.
        let hg = self.side.as_ref().map_or(self.out_gpu, |s| s.gpu);
        self.graphing = self.use_graphs && total <= HEAD_ROWS;
        self.slot = Self::MTP_BATCH_SLOT;
        for g in &mut self.gpus {
            g.started = false;
        }
        let mut ran = self.record(mg);
        if ran.is_ok() {
            ran = self.mtp_batch_pass(&segs, &emb, total);
        }
        if ran.is_err() {
            self.abort_graphs();
            self.slot = 0;
            ran?;
        }
        let ran = self.launch(mg).and_then(|()| {
            // Each slot's last row (its draft's) to the front, in order: row i comes
            // from a row at or after i, so no source is overwritten before it is read.
            let s = &self.gpus[mg].s;
            let mut row = 0;
            for (i, &(_, _, t, _)) in segs.iter().enumerate() {
                row += t;
                if row - 1 != i {
                    // Safety: both rows are inside the residual's CHUNK rows.
                    unsafe {
                        mem::copy_d_to_d::<f32>(
                            s.r + (i * hcd * 4) as Ptr,
                            s.r + ((row - 1) * hcd * 4) as Ptr,
                            hcd,
                        )?
                    };
                }
            }
            if mg != hg {
                self.cross(mg, hg, b)?;
            }
            Ok(())
        });
        if ran.is_err() {
            self.slot = 0;
            ran?;
        }
        let head = self.head_on(hg, true, 0, b, true);
        self.slot = 0;
        let picks = head?.picks();
        for &(slot, next) in rows {
            let mut m = self.slot_mtp(slot);
            m.done = self.slot_tokens(slot).len() + 1;
            m.drafted = next;
            self.set_slot_mtp(slot, m);
            self.lag[slot] = false;
        }
        Ok(picks)
    }

    /// The MTP block over each `(slot, pos0, t, h)` segment's rows, into its GPU's
    /// residual one after the other; `emb` holds every row's token embedding.
    fn mtp_batch_pass(
        &self,
        segs: &[(usize, usize, usize, Ptr)],
        emb: &[f32],
        total: usize,
    ) -> anyhow::Result<()> {
        let c = &self.cfg;
        let m = self.mtp.as_ref().expect("callers check");
        let gpu = &self.gpus[m.layer.gpu];
        gpu.enter()?;
        let (k, s) = (&gpu.k, &gpu.s);
        self.upload(m.layer.gpu, s.emb, emb)?;
        let hcd = c.hc_dim();
        let li = self.layers.len();
        let mut row0 = 0;
        let mut rows = Vec::with_capacity(segs.len());
        for &(slot, pos0, t, h) in segs {
            for j in (0..t).step_by(MTP_ROWS) {
                let n = MTP_ROWS.min(t - j);
                run(
                    k.mtp_in,
                    [n as u32, 1, 1],
                    256,
                    &[
                        A::P(h + (j * hcd * 4) as Ptr),
                        A::P(s.emb + ((row0 + j) * c.embd * 4) as Ptr),
                        A::P(m.hnorm),
                        A::P(m.enorm),
                        A::P(m.input),
                        A::F(c.eps),
                    ],
                )?;
                m.eh.apply(k, s, m.input, s.r + ((row0 + j) * hcd * 4) as Ptr, n * c.hc)?;
            }
            rows.push(self.slot_rows(slot, li, row0, pos0, t));
            row0 += t;
        }
        self.layer(li, &rows, total, &[])
    }

    /// Slot `slot`'s MTP rows, wherever they live (the block must be loaded).
    fn slot_mtp(&self, slot: usize) -> MtpRows {
        if slot == self.cur {
            let m = self.mtp.as_ref().expect("callers check");
            MtpRows {
                h: m.h,
                base: m.base,
                len: m.len,
                done: m.done,
                drafted: m.drafted,
            }
        } else {
            self.seqs[slot].mtp
        }
    }

    fn set_slot_mtp(&mut self, slot: usize, r: MtpRows) {
        if slot == self.cur {
            let m = self.mtp.as_mut().expect("callers check");
            (m.h, m.base, m.len, m.done, m.drafted) = (r.h, r.base, r.len, r.done, r.drafted);
        } else {
            self.seqs[slot].mtp = r;
        }
    }

    /// Keeps each batched `(slot, pos0, t)` segment's trunk residuals (on GPU `at`, one
    /// segment after another) for its slot's MTP block, dropping the rows its block no
    /// longer needs. [`Self::feed_batch`] made room.
    fn stash_batch(&mut self, at: usize, segs: &[(usize, usize, usize)]) -> anyhow::Result<()> {
        let hcd = self.cfg.hc_dim();
        let mg = self.mtp.as_ref().expect("callers check").layer.gpu;
        let total = segs.iter().map(|s| s.2).sum();
        if at != mg {
            self.cross(at, mg, total)?;
        }
        self.gpus[mg].enter()?;
        let src = self.gpus[mg].s.r;
        let mut from = 0;
        for &(slot, _, t) in segs {
            let mut r = self.slot_mtp(slot);
            let row = |j: usize| r.h + (j * hcd * 4) as Ptr;
            // The block's next pass starts at `done`, pairing it with h[done - 1]; a
            // rollback of this segment's drafts goes back to the two rows before it.
            let keep = (r.done as isize - 1 - r.base).max(0) as usize;
            let drop = keep.min(r.len.saturating_sub(2));
            anyhow::ensure!(
                r.len - drop + t <= CHUNK + 2,
                "slot {slot}'s MTP rows are full"
            );
            // Safety: h holds CHUNK + 2 rows; each row moves down after the one before
            // it, so no source is overwritten before it is read.
            unsafe {
                if drop > 0 {
                    for j in 0..r.len - drop {
                        mem::copy_d_to_d::<f32>(row(j), row(j + drop), hcd)?;
                    }
                }
                mem::copy_d_to_d::<f32>(row(r.len - drop), src + (from * hcd * 4) as Ptr, t * hcd)?;
            }
            r.base += drop as isize;
            r.len += t - drop;
            self.set_slot_mtp(slot, r);
            from += t;
        }
        Ok(())
    }

    fn slot_tokens(&self, slot: usize) -> &[u32] {
        if slot == self.cur {
            &self.tokens
        } else {
            &self.seqs[slot].tokens
        }
    }

    /// [`Self::feed_batch`]'s work, the tokens already appended; `at` each slot's
    /// (slot, first position, tokens).
    fn batch_pass(&mut self, c: &Config, at: &[(usize, usize, usize)]) -> anyhow::Result<Vec<u32>> {
        let total: usize = at.iter().map(|a| a.2).sum();
        let (r, ple) = self.batch_inputs(c, at)?;
        let mut cur = self.layers[0].gpu;
        self.gpus[cur].enter()?;
        put(self.gpus[cur].s.r, &r)?;
        self.graphing = self.use_graphs;
        self.slot = Self::BATCH_SLOT;
        for g in &mut self.gpus {
            g.started = false;
        }
        let mut ran = self.run_layers_of(0..self.layers.len(), total, 0, Some(at), &ple, &mut cur);
        if ran.is_ok() && self.mtp.is_some() {
            ran = self.stash_batch(cur, at);
        }
        if ran.is_ok() && cur != self.out_gpu {
            ran = self.cross(cur, self.out_gpu, total);
        }
        if ran.is_err() {
            self.abort_graphs();
            self.slot = 0;
            ran?;
        }
        let head = self.head(false, 0, total, true);
        self.slot = 0;
        Ok(head?.picks())
    }

    /// A batch's residual rows and n-gram embedding rows.
    fn batch_inputs(
        &self,
        c: &Config,
        at: &[(usize, usize, usize)],
    ) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        let total: usize = at.iter().map(|a| a.2).sum();
        let mut emb = Vec::with_capacity(total * c.embd);
        for &(slot, pos0, t) in at {
            self.embed(self.slot_tokens(slot), pos0, pos0 + t, &mut emb)?;
        }
        let mut r = Vec::with_capacity(total * c.hc_dim());
        for row in emb.chunks_exact(c.embd) {
            for _ in 0..c.hc {
                r.extend_from_slice(row);
            }
        }
        let mut ple = Vec::with_capacity(total * c.embd);
        let mut ids = Vec::new();
        for &(slot, pos0, t) in at {
            for pos in pos0..pos0 + t {
                ids.clear();
                self.ple_rows(self.slot_tokens(slot), pos, &mut ids);
                for &row in &ids {
                    self.g
                        .rows("per_layer_token_embd.weight", row, 1, &mut ple)?;
                }
            }
        }
        Ok((r, ple))
    }

    fn verify_head(&mut self, tokens: &[u32], pick: bool) -> anyhow::Result<Head> {
        let t = tokens.len();
        anyhow::ensure!(self.mtp_live(), "no MTP block loaded");
        self.flush()?;
        self.settle()?;
        anyhow::ensure!(
            (2..=1 + MAX_DRAFTS).contains(&t),
            "a verify reads 2 to {} tokens",
            1 + MAX_DRAFTS
        );
        anyhow::ensure!(
            self.tokens.len() + t <= self.ctx,
            "the context holds {} positions",
            self.ctx
        );
        self.snapping = true;
        let at = self.chunk(tokens);
        self.snapping = false;
        let at = at?;
        self.verified[self.cur] = t;
        self.stash(at, t)?;
        if at != self.out_gpu {
            self.cross(at, self.out_gpu, t)?;
        }
        self.head(false, 0, t, pick)
    }

    /// Forgets the last `n` tokens of the last [`Self::verify`]: the recurrent states
    /// and n-gram history go back to their copies after the token kept last. The
    /// attention and indexer caches are by position, so later tokens overwrite them.
    pub fn rollback(&mut self, n: usize) -> anyhow::Result<()> {
        self.rollback_slot(self.cur, n)
    }

    /// [`Self::rollback`] of slot `slot`'s last verify, batched or not.
    pub fn rollback_slot(&mut self, slot: usize, n: usize) -> anyhow::Result<()> {
        anyhow::ensure!(slot < self.seqs.len(), "no slot {slot}");
        anyhow::ensure!(!self.in_flight(slot), "slot {slot} is in flight");
        let verified = self.verified[slot];
        anyhow::ensure!(
            (1..verified).contains(&n),
            "slot {slot}'s last verify read {verified} tokens; cannot take back {n}"
        );
        let keep = verified - n;
        // A later rollback (more of the same drafts) still has its snapshots.
        self.verified[slot] = keep;
        let c = &self.cfg;
        let words = c.ssm_v_heads * c.ssm_state * c.ssm_state;
        let ring = (c.conv_kernel - 1) * c.conv_dim();
        let hist = (c.ple_conv - 1) * c.ple_ngram * c.hc_dim();
        let parity = if slot == self.cur {
            self.parity
        } else {
            self.seqs[slot].parity
        };
        for (li, l) in self.layers.iter().enumerate() {
            let st = if slot == self.cur {
                self.live(li)
            } else {
                self.seqs[slot].layers[li]
            };
            self.gpus[l.gpu].enter()?;
            if matches!(l.mixer, Mixer::Gdn { .. }) {
                // Safety: snap holds a state then a ring per token but the last; the
                // verify wrote ring rings[parity] (it flipped the parity after).
                let at = st.snap + (4 * (keep - 1) * (words + ring)) as Ptr;
                unsafe {
                    mem::copy_d_to_d::<f32>(st.state, at, words)?;
                    mem::copy_d_to_d::<f32>(st.rings[parity], at + (4 * words) as Ptr, ring)?;
                }
            }
            if l.ple.is_some() {
                // Safety: psnap holds a history per token but the last.
                unsafe {
                    mem::copy_d_to_d::<f32>(
                        st.hist,
                        st.psnap + (4 * (keep - 1) * hist) as Ptr,
                        hist,
                    )?
                };
            }
        }
        let toks = if slot == self.cur {
            &mut self.tokens
        } else {
            &mut self.seqs[slot].tokens
        };
        toks.truncate(toks.len() - n);
        let len = toks.len();
        if self.mtp.is_some() {
            let mut m = self.slot_mtp(slot);
            m.len -= n;
            m.done = m.done.min(len);
            self.set_slot_mtp(slot, m);
        }
        Ok(())
    }

    /// Appends the last chunk's `t` residual rows (on GPU `at`) to the MTP block's
    /// pending rows, keeping the two before them: a draft redoes its previous row, and
    /// after a rollback that row's `h` is the one before the verify's.
    fn stash(&mut self, at: usize, t: usize) -> anyhow::Result<()> {
        let hcd = self.cfg.hc_dim();
        let Some(m) = &self.mtp else { return Ok(()) };
        let mg = m.layer.gpu;
        if at != mg {
            self.cross(at, mg, t)?;
        }
        let m = self.mtp.as_mut().expect("checked above");
        let s = &self.gpus[mg].s;
        self.gpus[mg].enter()?;
        let row = |i: usize| m.h + (i * hcd * 4) as Ptr;
        // Safety: h holds CHUNK + 2 rows, and the copies run in order (each source
        // after its destination).
        unsafe {
            if m.len > 2 {
                for i in 0..2 {
                    mem::copy_d_to_d::<f32>(row(i), row(m.len - 2 + i), hcd)?;
                }
                m.base += m.len as isize - 2;
                m.len = 2;
            }
            mem::copy_d_to_d::<f32>(row(m.len), s.r, t * hcd)?;
        }
        m.len += t;
        Ok(())
    }

    /// The MTP rows of a chunk the trunk read at `pos0`, for its caches.
    fn catch_up(&mut self, pos0: usize, tokens: &[u32]) -> anyhow::Result<()> {
        let m = self.mtp.as_ref().expect("callers check");
        let at = pos0 as isize - 1 - m.base;
        anyhow::ensure!(at >= 0, "the MTP block lost its trunk rows");
        let h = m.h + (at as usize * self.cfg.hc_dim() * 4) as Ptr;
        self.mtp_rows(pos0, tokens, h, Self::mtp_slot(tokens.len()))?;
        self.mtp.as_mut().expect("callers check").done = pos0 + tokens.len();
        Ok(())
    }

    /// The graph slot of the MTP block over `t` rows.
    fn mtp_slot(t: usize) -> usize {
        t.clamp(1, 1 + MAX_DRAFTS)
    }

    /// The graph slot of the chained draft.
    const CHAIN_SLOT: usize = 2 + MAX_DRAFTS;
    /// The graph slot of a batched step over several slots.
    const BATCH_SLOT: usize = 3 + MAX_DRAFTS;
    /// The graph slot of a batched MTP pass over several slots.
    const MTP_BATCH_SLOT: usize = 4 + MAX_DRAFTS;
    /// The graph slot of a pipelined batch's second group ([`Self::group_feed`]).
    const BATCH_B_SLOT: usize = 5 + MAX_DRAFTS;

    /// The MTP block over `tokens` at `pos0`, pairing them with pending rows `at..`,
    /// into its GPU's residual.
    fn mtp_rows(&mut self, pos0: usize, tokens: &[u32], h: Ptr, slot: usize) -> anyhow::Result<()> {
        let t = tokens.len();
        let mut emb = Vec::with_capacity(t * self.cfg.embd);
        for (j, &tok) in tokens.iter().enumerate() {
            // An image row is one the sequence holds already: read it there.
            if self.tokens.get(pos0 + j) == Some(&tok) {
                self.embed(&self.tokens, pos0 + j, pos0 + j + 1, &mut emb)?;
            } else {
                self.g
                    .rows("token_embd.weight", tok as usize, 1, &mut emb)?;
            }
        }
        let mg = self.mtp.as_ref().expect("callers check").layer.gpu;
        self.graphing = self.use_graphs && t <= 1 + MAX_DRAFTS;
        self.slot = slot;
        for g in &mut self.gpus {
            g.started = false;
        }
        self.record(mg)?;
        let ran = self.mtp_pass(pos0, &emb, t, h);
        if ran.is_err() {
            self.abort_graphs();
        }
        let ran = ran.and_then(|()| self.launch(mg));
        self.slot = 0;
        ran
    }

    /// `h`: the first row's residual, the others' following it.
    fn mtp_pass(&self, pos0: usize, emb: &[f32], t: usize, h: Ptr) -> anyhow::Result<()> {
        let c = &self.cfg;
        let m = self.mtp.as_ref().expect("callers check");
        let gpu = &self.gpus[m.layer.gpu];
        gpu.enter()?;
        let (k, s) = (&gpu.k, &gpu.s);
        self.upload(m.layer.gpu, s.emb, emb)?;
        let hcd = c.hc_dim();
        for j in (0..t).step_by(MTP_ROWS) {
            let n = MTP_ROWS.min(t - j);
            run(
                k.mtp_in,
                [n as u32, 1, 1],
                256,
                &[
                    A::P(h + (j * hcd * 4) as Ptr),
                    A::P(s.emb + (j * c.embd * 4) as Ptr),
                    A::P(m.hnorm),
                    A::P(m.enorm),
                    A::P(m.input),
                    A::F(c.eps),
                ],
            )?;
            m.eh.apply(k, s, m.input, s.r + (j * hcd * 4) as Ptr, n * c.hc)?;
        }
        let li = self.layers.len();
        self.layer(li, &[self.whole(li, t, pos0)], t, &[])
    }

    /// Slot `slot`'s `t` rows (from `row` of the step) at `pos` on layer `li`.
    fn slot_rows(&self, slot: usize, li: usize, row: usize, pos: usize, t: usize) -> SeqRows {
        if slot == self.cur {
            return SeqRows {
                row,
                ..self.whole(li, t, pos)
            };
        }
        let q = &self.seqs[slot];
        SeqRows {
            row,
            t,
            pos0: pos,
            st: q.layers[li],
            parity: q.parity,
            rp: self.rope_table(slot, li),
        }
    }

    /// Slot `slot`'s rope positions on layer `li`'s GPU, or null without images.
    fn rope_table(&self, slot: usize, li: usize) -> Ptr {
        if self.rope_on[slot] {
            self.rope_tabs[slot][self.layer_at(li).gpu]
        } else {
            0
        }
    }

    /// The selected sequence's `t` rows at `pos0` on layer `li`, as one segment.
    fn whole(&self, li: usize, t: usize, pos0: usize) -> SeqRows {
        SeqRows {
            row: 0,
            t,
            pos0,
            st: self.live(li),
            parity: self.parity,
            rp: self.rope_table(self.cur, li),
        }
    }

    /// Loads the vision tower of an mmproj file, so prompts can hold images.
    pub fn load_vision(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        let g = Gguf::open(path)?;
        self.gpus[self.out_gpu].enter()?;
        let v = vision::Vision::load(&g)?;
        anyhow::ensure!(
            v.out_width == self.cfg.embd,
            "the vision tower's rows are {} wide, the model's {}",
            v.out_width,
            self.cfg.embd
        );
        self.vision = Some(v);
        Ok(())
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// An image's rows in a prompt: its id (every row's) and how many rows it takes.
    /// The image is not read beyond its header until [`Self::embed_image`].
    pub fn image_tokens(&self, bytes: &[u8]) -> anyhow::Result<(u32, usize)> {
        anyhow::ensure!(self.vision.is_some(), "no vision tower loaded");
        let grid = vision::grid(bytes)?;
        // FNV-1a, folded below IMAGE_ID.
        let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        let id = IMAGE_ID | ((hash ^ (hash >> 32)) as u32 & !IMAGE_ID);
        Ok((id, grid.tokens()))
    }

    /// Whether image `id`'s rows can be read now (its embeddings are kept).
    pub fn image_ready(&self, id: u32) -> bool {
        self.images.get(&id).is_some_and(|i| i.emb.is_some())
    }

    /// Runs the vision tower over image `id` ([`Self::image_tokens`]'s), keeping its
    /// rows for the prompts that read them.
    pub fn embed_image(&mut self, id: u32, bytes: &[u8]) -> anyhow::Result<()> {
        if self.image_ready(id) {
            return Ok(());
        }
        self.flush()?;
        let v = self.vision.as_ref().context("no vision tower loaded")?;
        let patches = vision::preprocess(bytes)?;
        let grid = patches.grid;
        anyhow::ensure!(
            self.images.get(&id).is_none_or(|i| i.grid == grid),
            "image {id:#x} is not the one its rows were made for"
        );
        self.gpus[self.out_gpu].enter()?;
        let emb = v.encode(&patches)?;
        self.kept.retain(|&k| k != id);
        self.kept.push(id);
        while self.kept.len() > KEPT_IMAGES {
            let old = self.kept.remove(0);
            if let Some(i) = self.images.get_mut(&old) {
                i.emb = None;
            }
        }
        self.images.insert(
            id,
            Image {
                grid,
                emb: Some(emb),
            },
        );
        Ok(())
    }

    /// The embeddings of rows `from..to` of `toks`, onto `out`: a token's row of the
    /// table, or an image row's of its image.
    fn embed(
        &self,
        toks: &[u32],
        from: usize,
        to: usize,
        out: &mut Vec<f32>,
    ) -> anyhow::Result<()> {
        let embd = self.cfg.embd;
        let mut run = (u32::MAX, 0usize);
        for i in from..to {
            let tok = toks[i];
            if !is_image(tok) {
                self.g.rows("token_embd.weight", tok as usize, 1, out)?;
                continue;
            }
            if run.0 != tok {
                // Where this image's rows start: its id repeats back to there.
                let mut s = i;
                while s > 0 && toks[s - 1] == tok {
                    s -= 1;
                }
                run = (tok, s);
            }
            let img = self.images.get(&tok).context("a row of an unknown image")?;
            let emb = img
                .emb
                .as_ref()
                .with_context(|| format!("image {tok:#x}'s rows were not embedded"))?;
            let k = (i - run.1) % img.grid.tokens();
            out.extend_from_slice(&emb[k * embd..(k + 1) * embd]);
        }
        Ok(())
    }

    /// The rope positions (temporal, row, column) of rows `from..to` of `toks` (rows
    /// past its end as text), as llama.cpp's mtmd gives them: an image's rows all at
    /// the position its first takes, offset by their place in its grid, and the text
    /// after it max(nx, ny) positions on. None for a sequence without images, whose
    /// rows sit at their own index.
    fn rope_rows(&self, toks: &[u32], from: usize, to: usize) -> anyhow::Result<Option<Vec<i32>>> {
        if !toks.iter().any(|&t| is_image(t)) {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(3 * (to - from));
        let (mut delta, mut i) = (0i64, 0usize);
        while i < to {
            match toks.get(i) {
                Some(&id) if is_image(id) => {
                    let g = self
                        .images
                        .get(&id)
                        .context("a row of an unknown image")?
                        .grid;
                    let n = g.tokens();
                    let p0 = i as i64 + delta;
                    for k in 0..n.min(to - i) {
                        if i + k >= from {
                            out.extend(
                                [p0, p0 + (k / g.nx) as i64, p0 + (k % g.nx) as i64]
                                    .map(|v| v as i32),
                            );
                        }
                    }
                    i += n;
                    delta += g.nx.max(g.ny) as i64 - n as i64;
                }
                _ => {
                    if i >= from {
                        let p = (i as i64 + delta) as i32;
                        out.extend([p, p, p]);
                    }
                    i += 1;
                }
            }
        }
        Ok(Some(out))
    }

    /// Before slot `slot` reads rows `from..to`: its rope positions into its tables on
    /// every GPU, from the pool before `from` (pooled keys rotate to their first row's
    /// position) to ROPE_AHEAD rows past `to`; or, without images, the tables off.
    fn write_rope(&mut self, slot: usize, from: usize, to: usize) -> anyhow::Result<()> {
        let from = from.saturating_sub(KPOOL);
        let to = (to + ROPE_AHEAD).min(self.ctx + ROPE_AHEAD);
        let rows = self.rope_rows(self.slot_tokens(slot), from, to)?;
        self.rope_on[slot] = rows.is_some();
        let Some(rows) = rows else {
            return Ok(());
        };
        let bits: Vec<f32> = rows.iter().map(|&v| f32::from_bits(v as u32)).collect();
        for gpu in 0..self.gpus.len() {
            self.gpus[gpu].enter()?;
            self.stage(gpu, self.rope_tabs[slot][gpu] + (from * 12) as Ptr, &bits)?;
        }
        Ok(())
    }

    /// The n-gram table rows of token `i` of the conversation (spec 2.2).
    fn ple_rows(&self, tokens: &[u32], i: usize, rows: &mut Vec<usize>) {
        let c = &self.cfg;
        let tok = |t: u32| if is_image(t) { c.ple_image } else { t };
        let mut ctx = vec![c.ple_eos; c.ple_ngram];
        ctx[0] = tok(tokens[i]);
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
            let t = i.checked_sub(s).map(|j| tok(tokens[j]));
            cut |= t.is_none_or(|t| t == c.ple_eos);
            if !cut {
                *slot = t.unwrap_or(c.ple_eos);
            }
        }
        for len in 2..=c.ple_ngram {
            let mixed = (0..len).fold(0u64, |acc, j| {
                acc ^ u64::from(ctx[j]).wrapping_mul(c.ple_mult[j])
            });
            for g in 0..c.ple_heads_per_ngram {
                let h = (len - 2) * c.ple_heads_per_ngram + g;
                rows.push((mixed % c.ple_vocab[h] + c.ple_offsets[h]) as usize);
            }
        }
    }

    /// `t` tokens through every layer.
    /// Returns the GPU holding the chunk's final residual.
    fn chunk(&mut self, tokens: &[u32]) -> anyhow::Result<usize> {
        let c = self.cfg.clone();
        let t = tokens.len();
        let pos0 = self.tokens.len();
        if let Some(m) = &mut self.mtp
            && m.done > pos0
            && tokens.first() != Some(&m.drafted)
        {
            // The last draft's row paired a token the trunk is not reading.
            m.done = pos0;
        }
        self.tokens.extend_from_slice(tokens);
        // The embeddings, each as all the streams, and the n-gram rows.
        let mut emb = Vec::with_capacity(t * c.embd);
        let ran = self
            .embed(&self.tokens, pos0, pos0 + t, &mut emb)
            .and_then(|()| self.write_rope(self.cur, pos0, pos0 + t));
        if ran.is_err() {
            self.tokens.truncate(pos0);
            ran?;
        }
        let mut r = Vec::with_capacity(t * c.hc_dim());
        for row in emb.chunks_exact(c.embd) {
            for _ in 0..c.hc {
                r.extend_from_slice(row);
            }
        }
        let mut ple = Vec::with_capacity(t * c.embd);
        let mut rows = Vec::new();
        for i in pos0..pos0 + t {
            rows.clear();
            self.ple_rows(&self.tokens, i, &mut rows);
            for &row in &rows {
                self.g
                    .rows("per_layer_token_embd.weight", row, 1, &mut ple)?;
            }
        }
        let mut cur = self.layers[0].gpu;
        self.gpus[cur].enter()?;
        self.graphing = self.use_graphs && t <= 1 + MAX_DRAFTS;
        self.upload(cur, self.gpus[cur].s.r, &r)?;
        for g in &mut self.gpus {
            g.started = false;
        }
        let ran = self.run_layers(t, pos0, &ple, &mut cur);
        if ran.is_err() {
            self.abort_graphs();
        }
        ran?;
        self.parity ^= 1;
        Ok(cur)
    }

    fn run_layers(
        &mut self,
        t: usize,
        pos0: usize,
        ple: &[f32],
        cur: &mut usize,
    ) -> anyhow::Result<()> {
        self.run_layers_of(0..self.layers.len(), t, pos0, None, ple, cur)
    }

    /// [`Self::run_layers`] over the selected sequence's `t` rows at `pos0`, or a
    /// batch's rows, `n` per `(slot, position, n)`.
    fn run_layers_of(
        &mut self,
        ls: std::ops::Range<usize>,
        t: usize,
        pos0: usize,
        batch: Option<&[(usize, usize, usize)]>,
        ple: &[f32],
        cur: &mut usize,
    ) -> anyhow::Result<()> {
        self.record(*cur)?;
        // Every layer of a GPU reads the same n-gram rows: unrecorded, they go up once.
        let ple_on = |e: &Self, gpu: usize| -> anyhow::Result<()> {
            if e.graphing || ple.is_empty() {
                return Ok(());
            }
            e.upload(gpu, e.gpus[gpu].s.emb, ple)
        };
        ple_on(self, *cur)?;
        for l in ls {
            let gpu = self.layers[l].gpu;
            if gpu != *cur {
                self.launch(*cur)?;
                self.cross(*cur, gpu, t)?;
                *cur = gpu;
                self.record(gpu)?;
                ple_on(self, gpu)?;
            }
            match batch {
                None => self.layer(l, &[self.whole(l, t, pos0)], t, ple)?,
                Some(rows) => {
                    let mut row = 0;
                    let segs: Vec<SeqRows> = rows
                        .iter()
                        .map(|&(slot, pos, n)| {
                            row += n;
                            self.slot_rows(slot, l, row - n, pos, n)
                        })
                        .collect();
                    self.layer(l, &segs, t, ple)?;
                }
            }
            // A recorded step goes to the GPU in pieces, the first small: patching a
            // GPU's whole graph before launching it left the GPU idle meanwhile.
            if self.graphing && matches!(l + 1, 2 | 8 | 16 | 24 | 32) {
                self.launch(*cur)?;
                self.record(*cur)?;
            }
        }
        self.launch(*cur)
    }

    /// Starts recording this step's next work on `gpu`, when graphing.
    fn record(&mut self, gpu: usize) -> anyhow::Result<()> {
        if !self.graphing {
            return Ok(());
        }
        let g = &mut self.gpus[gpu];
        g.enter()?;
        let graph = g.graphs[self.slot]
            .as_mut()
            .expect("graphing implies the graphs exist");
        if g.started {
            graph.resume()
        } else {
            g.started = true;
            graph.begin()
        }
    }

    /// Launches what `gpu` recorded since [`Self::record`].
    fn launch(&mut self, gpu: usize) -> anyhow::Result<()> {
        if !self.graphing {
            return Ok(());
        }
        let g = &mut self.gpus[gpu];
        g.enter()?;
        g.graphs[self.slot]
            .as_mut()
            .expect("graphing implies the graphs exist")
            .end_and_launch()
    }

    fn abort_graphs(&mut self) {
        if self.graphing {
            for g in &mut self.gpus {
                if let Some(graph) = g.graphs[self.slot].as_mut() {
                    graph.abort();
                }
            }
        }
    }

    /// `v` into `dst` on GPU `gpu` (current), queued from pinned memory so the host
    /// goes on while the GPU works: two buffers alternate, so this waits only for the
    /// copy two uploads ago. Recorded steps upload as before.
    fn upload(&self, gpu: usize, dst: Ptr, v: &[f32]) -> anyhow::Result<()> {
        if self.graphing {
            return put(dst, v);
        }
        self.stage(gpu, dst, v)
    }

    /// [`Self::upload`]'s queued copy, also while recording: it goes on `gpu`'s stream
    /// at once, ahead of the piece being recorded and behind the ones launched.
    fn stage(&self, gpu: usize, dst: Ptr, v: &[f32]) -> anyhow::Result<()> {
        let g = &self.gpus[gpu];
        let i = g.staged.get();
        g.staged.set(i ^ 1);
        let st = &g.staging[i];
        anyhow::ensure!(v.len() <= st.words, "an upload of {} words", v.len());
        st.copied.synchronize()?;
        // Safety: `host` holds `words` floats, and its last copy has run.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), st.host, v.len());
            mem::copy_h_to_d_queued(dst, st.host, v.len())?;
        }
        st.copied.record()?;
        Ok(())
    }

    fn cross(&self, from: usize, to: usize, t: usize) -> anyhow::Result<()> {
        let n = t * self.cfg.hc_dim();
        // Queued, not waited for: `from` copies once `to` has finished its earlier work
        // (the residual it overwrites), and `to` goes on once the copy is done, so the
        // host can start `from` on the next chunk while `to` works on this one. The
        // step graphs launch on blocking streams, which the default stream's events
        // and copies order against.
        let (a, b) = (&self.gpus[from], &self.gpus[to]);
        b.enter()?;
        b.done.record()?;
        a.enter()?;
        b.done.wait()?;
        // Safety: both residual buffers hold CHUNK rows.
        unsafe { mem::copy_d_to_d::<f32>(b.s.r, a.s.r, n)? };
        a.sent.record()?;
        b.enter()?;
        a.sent.wait()
    }

    /// A hyper-connection mix of the residual's `t` rows into `s.h` (and the
    /// injection weights into `s.both`).
    fn mix(&self, k: &Kernels, s: &Scratch, m: &Mix, r: Ptr, t: usize) -> anyhow::Result<()> {
        let c = &self.cfg;
        let eps = c.eps;
        run(
            k.hc_norm,
            [c.hc as u32, t as u32, 1],
            256,
            &[A::P(r), A::P(m.norm), A::P(s.xn), A::F(eps)],
        )?;
        m.down.apply(k, s, s.xn, s.both, t)?;
        run(
            k.hc_act,
            [t as u32, 1, 1],
            c.hc_rank as u32,
            &[A::P(s.both), A::I(m.down.n() as i32), A::P(s.lo)],
        )?;
        m.up.apply(k, s, s.lo, s.gate, t)?;
        run(
            k.hc_collapse,
            [(c.embd / 256) as u32, t as u32, 1],
            256,
            &[A::P(s.xn), A::P(s.gate), A::P(s.h)],
        )
    }

    fn combine(&self, k: &Kernels, s: &Scratch, m: &Mix, t: usize) -> anyhow::Result<()> {
        run(
            k.hc_combine,
            [(self.cfg.embd / 256) as u32, t as u32, 1],
            256,
            &[A::P(s.r), A::P(s.y), A::P(s.both), A::I(m.down.n() as i32)],
        )
    }

    /// The indexer's caches for the chunk's tokens; then, once some token sees more than
    /// IDX_TOP blocks, each token's selection into `s.sel` and true. Until then the
    /// selection is every earlier token, which dense attention does.
    fn index(&self, k: &Kernels, s: &Scratch, ix: &Idx, g: &SeqRows) -> anyhow::Result<bool> {
        let c = &self.cfg;
        let (t, pos0) = (g.t, g.pos0);
        anyhow::ensure!(
            t + KPOOL <= RAW_RING,
            "{t} tokens overrun the raw indexer keys"
        );
        let h = s.h + (g.row * c.embd * 4) as Ptr;
        f32_proj(k, ix.q, h, s.iq, c.idx_heads * c.idx_dim, c.embd, t)?;
        f32_proj(k, ix.k, h, s.ik, c.idx_dim, c.embd, t)?;
        run(
            k.idx_prep,
            [(c.idx_heads + 1) as u32, t as u32, 1],
            c.idx_dim as u32,
            &[
                A::P(s.iq),
                A::P(s.ik),
                A::P(ix.q_norm),
                A::P(g.st.raw),
                A::I(pos0 as i32),
                A::F(c.rope_base),
                A::F(c.eps),
                A::P(g.rp),
            ],
        )?;
        let (b0, nb) = (pos0 / KPOOL, (pos0 + t) / KPOOL);
        if nb > b0 {
            run(
                k.idx_pool,
                [(nb - b0) as u32, 1, 1],
                c.idx_dim as u32,
                &[
                    A::P(g.st.raw),
                    A::P(ix.k_norm),
                    A::P(g.st.pooled),
                    A::I(b0 as i32),
                    A::F(c.rope_base),
                    A::F(c.eps),
                    A::P(g.rp),
                ],
            )?;
        }
        static QSA: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("TEENY_QWEN4_QSA").as_deref() != Ok("0"));
        if nb <= IDX_TOP || !*QSA {
            return Ok(false);
        }
        let batch = (SCORE_WORDS / nb).clamp(1, t);
        for t0 in (0..t).step_by(batch) {
            let tt = batch.min(t - t0);
            run(
                k.idx_score,
                [nb.div_ceil(64) as u32, tt.div_ceil(64) as u32, 1],
                256,
                &[
                    A::P(s.iq),
                    A::P(g.st.pooled),
                    A::P(s.score),
                    A::I(pos0 as i32),
                    A::I(t0 as i32),
                    A::I(tt as i32),
                    A::I(nb as i32),
                ],
            )?;
            run(
                k.idx_topk,
                [tt as u32, 1, 1],
                1024,
                &[
                    A::P(s.score),
                    A::P(s.sel),
                    A::I(pos0 as i32),
                    A::I(t0 as i32),
                    A::I(nb as i32),
                ],
            )?;
        }
        Ok(true)
    }

    /// The mixer's output into the residual, then the FFN block.
    fn finish(&self, k: &Kernels, s: &Scratch, layer: &Layer, t: usize) -> anyhow::Result<()> {
        self.combine(k, s, &layer.attn_mix, t)?;
        self.mix(k, s, &layer.ffn_mix, s.r, t)?;
        self.ffn(k, s, &layer.ffn, t)?;
        self.combine(k, s, &layer.ffn_mix, t)
    }

    /// Layer `li` over the step's rows: each sequence's `segs` (one segment of every
    /// row for a single sequence, a row each in a batch), `t` rows in all. Projections,
    /// norms and the FFN take every row at once; the attention, the recurrence and the
    /// n-gram convolution go a segment at a time, each with its sequence's buffers.
    fn layer(&self, li: usize, segs: &[SeqRows], t: usize, ple: &[f32]) -> anyhow::Result<()> {
        let c = &self.cfg;
        let layer = self.layer_at(li);
        let gpu = &self.gpus[layer.gpu];
        let (k, s) = (&gpu.k, &gpu.s);
        let off = |p: Ptr, row: usize, width: usize| p + (row * width * 4) as Ptr;
        let hcd = c.hc_dim();
        if let Some(p) = &layer.ple {
            // Unrecorded, run_layers_of uploaded it on entering this GPU; recorded,
            // it goes on this GPU's stream ahead of the piece being recorded.
            if self.graphing {
                self.stage(layer.gpu, s.emb, ple)?;
            }
            p.key.apply(k, s, s.emb, s.pkey, t)?;
            p.value.apply(k, s, s.emb, s.pval, t)?;
            run(
                k.ple_gate,
                [c.hc as u32, t as u32, 1],
                256,
                &[
                    A::P(s.pkey),
                    A::P(s.pval),
                    A::P(s.r),
                    A::P(p.nk),
                    A::P(p.nq),
                    A::P(p.nc),
                    A::P(s.pgated),
                    A::P(s.pxn),
                    A::F(c.eps),
                ],
            )?;
            for g in segs {
                run(
                    k.ple_conv,
                    [hcd.div_ceil(256) as u32, 1, 1],
                    256,
                    &[
                        A::P(off(s.r, g.row, hcd)),
                        A::P(off(s.pgated, g.row, hcd)),
                        A::P(off(s.pxn, g.row, hcd)),
                        A::P(g.st.hist),
                        A::P(p.conv),
                        A::I(g.t as i32),
                        A::P(if self.snapping { g.st.psnap } else { 0 }),
                    ],
                )?;
            }
        }
        self.mix(k, s, &layer.attn_mix, s.r, t)?;
        match &layer.mixer {
            Mixer::Gdn {
                qkvz,
                ba,
                conv,
                dt,
                a,
                norm,
                out,
                ..
            } => {
                qkvz.apply(k, s, s.h, s.big, t)?;
                ba.apply(k, s, s.h, s.ba, t)?;
                let vd = c.ssm_v_heads * c.ssm_state;
                for g in segs {
                    let (rin, rout) = (g.st.rings[g.parity], g.st.rings[g.parity ^ 1]);
                    if g.t >= TC_FROM {
                        let vh = c.ssm_v_heads as u32;
                        run(
                            k.gdc_prep,
                            [g.t as u32, (2 * c.ssm_k_heads) as u32 + vh, 1],
                            c.ssm_state as u32,
                            &[
                                A::P(off(s.big, g.row, qkvz.n())),
                                A::P(off(s.ba, g.row, ba.n())),
                                A::P(*dt),
                                A::P(*a),
                                A::P(*conv),
                                A::P(rin),
                                A::P(rout),
                                A::P(s.gdc),
                                A::I(g.t as i32),
                                A::F(c.eps),
                            ],
                        )?;
                        run(
                            k.gdc_piece,
                            [vh, g.t.div_ceil(64) as u32, 1],
                            256,
                            &[A::P(s.gdc), A::I(g.t as i32)],
                        )?;
                        run(
                            k.gdc_carry,
                            [vh, (c.ssm_state / 32) as u32, 1],
                            256,
                            &[
                                A::P(s.gdc),
                                A::P(g.st.state),
                                A::P(off(s.raw, g.row, vd)),
                                A::I(g.t as i32),
                            ],
                        )?;
                    } else {
                        run(
                            k.gdn_cols,
                            [c.ssm_v_heads as u32, (c.ssm_state / 16) as u32, 1],
                            32,
                            &[
                                A::P(off(s.big, g.row, qkvz.n())),
                                A::P(off(s.ba, g.row, ba.n())),
                                A::P(*dt),
                                A::P(*a),
                                A::P(*conv),
                                A::P(rin),
                                A::P(rout),
                                A::P(g.st.state),
                                A::P(off(s.raw, g.row, vd)),
                                A::I(g.t as i32),
                                A::F(c.eps),
                                A::P(if self.snapping { g.st.snap } else { 0 }),
                            ],
                        )?;
                    }
                }
                run(
                    k.gdn_norm,
                    [c.ssm_v_heads as u32, t as u32, 1],
                    c.ssm_state as u32,
                    &[
                        A::P(s.raw),
                        A::P(s.big),
                        A::P(*norm),
                        A::P(s.o),
                        A::F(c.eps),
                    ],
                )?;
                out.apply(k, s, s.o, s.y, t)?;
            }
            Mixer::Attn {
                q,
                k: kp,
                v,
                q_norm,
                k_norm,
                out,
                idx,
                ..
            } => {
                q.apply(k, s, s.h, s.big, t)?;
                kp.apply(k, s, s.h, s.k, t)?;
                v.apply(k, s, s.h, s.v, t)?;
                for g in segs {
                    self.attention(
                        k,
                        s,
                        g,
                        q.n(),
                        kp.n(),
                        v.n(),
                        *q_norm,
                        *k_norm,
                        idx.as_ref(),
                        layer.gpu,
                    )?;
                }
                out.apply(k, s, s.o, s.y, t)?;
            }
        }
        self.finish(k, s, layer, t)
    }

    /// One sequence's attention over its rows: q, k and v (widths `qn`, `kn`, `vn`) in,
    /// the gated output into its rows of `s.o`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        k: &Kernels,
        s: &Scratch,
        g: &SeqRows,
        qn: usize,
        kn: usize,
        vn: usize,
        q_norm: Ptr,
        k_norm: Ptr,
        idx: Option<&Idx>,
        gpu: usize,
    ) -> anyhow::Result<()> {
        let c = &self.cfg;
        let off = |p: Ptr, width: usize| p + (g.row * width * 4) as Ptr;
        let qd = c.heads * c.head_dim;
        let (t, pos0) = (g.t, g.pos0);
        let (sq, sag, so) = (off(s.q, qd), off(s.ag, qd), off(s.o, qd));
        run(
            k.attn_prep,
            [(c.heads + 2 * c.kv_heads) as u32, t as u32, 1],
            c.head_dim as u32,
            &[
                A::P(off(s.big, qn)),
                A::P(off(s.k, kn)),
                A::P(off(s.v, vn)),
                A::P(q_norm),
                A::P(k_norm),
                A::P(sq),
                A::P(sag),
                A::P(g.st.kc),
                A::P(g.st.vc),
                A::I(pos0 as i32),
                A::F(c.rope_base),
                A::F(c.eps),
                A::P(g.rp),
            ],
        )?;
        let n = pos0 + t;
        let sparse = match idx {
            Some(ix) => self.index(k, s, ix, g)?,
            None => false,
        };
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        if t >= TC_FROM {
            // Each token's selection as a bitmap, in the indexer's spent scores.
            let words = n / KPOOL / 32 + 1;
            if sparse {
                anyhow::ensure!(
                    t * words <= SCORE_WORDS,
                    "the QSA bitmap outgrows its buffer"
                );
                anyhow::ensure!(
                    4 * words <= FA_SEEN_BYTES,
                    "qwen4_attn_fa's selection bitmap holds {MAX_CONTEXT} positions"
                );
                run(
                    k.sel_mask,
                    [t as u32, 1, 1],
                    256,
                    &[A::P(s.sel), A::P(s.score), A::I(words as i32)],
                )?;
            }
            let len = t * qd;
            run(
                k.tc_half,
                [len.div_ceil(256) as u32, 1, 1],
                256,
                &[A::P(sq), A::P(s.half), A::I(len as i32)],
            )?;
            // Long contexts split each block's keys: a 1024-token chunk is only 128 blocks
            // of the kernel, each walking every key alone.
            let splits = (n / FA_SPLIT_KEYS).clamp(1, SPLIT_ROWS / t);
            let seen = if sparse { 4 * words as u32 } else { 0 };
            let fa = |splits: usize,
                      zall: usize,
                      zbase: usize,
                      keys: (usize, usize),
                      far: (usize, Ptr, Ptr)| {
                run_shared(
                    k.attn_fa,
                    [c.kv_heads as u32, t.div_ceil(16) as u32, splits as u32],
                    256,
                    seen,
                    &[
                        A::P(s.half),
                        A::P(g.st.kc),
                        A::P(g.st.vc),
                        A::P(if sparse { s.score } else { 0 }),
                        A::I(words as i32),
                        A::P(s.part),
                        A::I(pos0 as i32),
                        A::I(t as i32),
                        A::F(scale),
                        A::I(zall as i32),
                        A::I(zbase as i32),
                        A::I(keys.0 as i32),
                        A::I(keys.1 as i32),
                        A::I(far.0 as i32),
                        A::P(far.1),
                        A::P(far.2),
                    ],
                )
            };
            let all = (0, i32::MAX as usize);
            let zall = match self.gpus[gpu].stage {
                // Rows past `near` in host memory: copied to the GPU a window at a time,
                // as every block of the kernel reads them, each window a launch adding
                // one split.
                Some((sk, sv)) if n > self.near => {
                    let w = self.window;
                    let wins = (n - self.near).div_ceil(w);
                    let zmax = SPLIT_ROWS / t;
                    anyhow::ensure!(wins < zmax, "{wins} key windows for {t} tokens");
                    let first = (self.near / FA_SPLIT_KEYS).clamp(1, zmax - wins);
                    fa(
                        first,
                        first + wins,
                        0,
                        (0, self.near),
                        (i32::MAX as usize, g.st.kc, g.st.vc),
                    )?;
                    let row = c.kv_heads * c.head_dim * 2;
                    for i in 0..wins {
                        let w0 = self.near + i * w;
                        // To the last tile's end, within the window and the cache.
                        let len = (n.next_multiple_of(16) - w0)
                            .min(w)
                            .min(self.ctx + KV_PAD - w0);
                        let at = (w0 * row) as Ptr;
                        // Safety: the caches hold ctx + KV_PAD rows, the stages w.
                        unsafe {
                            mem::copy_d_to_d::<u8>(sk, g.st.kc + at, len * row)?;
                            mem::copy_d_to_d::<u8>(sv, g.st.vc + at, len * row)?;
                        }
                        fa(1, first + wins, first + i, (w0, w0 + w), (w0, sk, sv))?;
                    }
                    first + wins
                }
                _ => {
                    fa(
                        splits,
                        splits,
                        0,
                        all,
                        (i32::MAX as usize, g.st.kc, g.st.vc),
                    )?;
                    splits
                }
            };
            return run(
                k.attn_combine,
                [c.heads as u32, t as u32, 1],
                c.head_dim as u32,
                &[A::P(s.part), A::P(sag), A::P(so), A::I(zall as i32)],
            );
        }
        let (f, splits, per, keys) = if sparse {
            let lk = IDX_TOP * KPOOL + KPOOL;
            let splits = (lk / 512).min((SPLIT_ROWS / t).max(1));
            (k.attn_sparse, splits, lk.div_ceil(splits), s.sel)
        } else {
            // The kernel sizes each token's splits from its own position (at least
            // SPLIT_KEYS keys, at most 32 splits); enough splits for the last token.
            anyhow::ensure!(
                MAX_SPLITS == 32 && SPLIT_ROWS / t >= MAX_SPLITS,
                "attn_split takes 32 splits"
            );
            let splits = n.div_ceil(SPLIT_KEYS).clamp(1, MAX_SPLITS);
            (k.attn_split, splits, SPLIT_KEYS, 0)
        };
        let mut args = vec![A::P(sq), A::P(g.st.kc), A::P(g.st.vc)];
        if sparse {
            args.push(A::P(keys));
        }
        args.extend([
            A::P(s.part),
            A::I(pos0 as i32),
            A::I(per as i32),
            A::F(scale),
        ]);
        if sparse {
            // Selected rows in host memory, gathered to the GPU once for all 16 heads.
            let (near, kfar, vfar) = match self.gpus[gpu].stage {
                Some((sk, sv)) if n > self.near => {
                    anyhow::ensure!(
                        t * (IDX_TOP + 1) * KPOOL <= self.window,
                        "{t} tokens' selections outgrow the stage"
                    );
                    run(
                        k.kv_gather,
                        [IDX_TOP as u32 + 1, t as u32, 1],
                        128,
                        &[
                            A::P(g.st.kc),
                            A::P(g.st.vc),
                            A::P(s.sel),
                            A::I(pos0 as i32),
                            A::I(self.near as i32),
                            A::P(sk),
                            A::P(sv),
                        ],
                    )?;
                    (self.near, sk, sv)
                }
                _ => (i32::MAX as usize, g.st.kc, g.st.vc),
            };
            args.extend([A::I(near as i32), A::P(kfar), A::P(vfar)]);
        }
        run(f, [c.heads as u32, t as u32, splits as u32], 256, &args)?;
        run(
            k.attn_combine,
            [c.heads as u32, t as u32, 1],
            c.head_dim as u32,
            &[A::P(s.part), A::P(sag), A::P(so), A::I(splits as i32)],
        )
    }

    fn ffn(&self, k: &Kernels, s: &Scratch, f: &Ffn, t: usize) -> anyhow::Result<()> {
        let c = &self.cfg;
        let top = c.experts_used;
        let ff = f.gate.n;
        let rn = c.experts + 1;
        f32_proj(k, f.router, s.h, s.router, rn, c.embd, t)?;
        run(
            k.route,
            [t as u32, 1, 1],
            c.experts as u32,
            &[
                A::P(s.router),
                A::P(s.ids),
                A::P(s.wts),
                A::I(top as i32),
                A::I(rn as i32),
            ],
        )?;
        let grouped = t >= TC_FROM;
        if grouped {
            run(
                k.expert_lists,
                [c.experts.div_ceil(256) as u32, 1, 1],
                256,
                &[
                    A::P(s.ids),
                    A::I((t * top) as i32),
                    A::I(c.experts as i32),
                    A::I(CHUNK as i32),
                    A::P(s.lists),
                ],
            )?;
        }
        let fused =
            !grouped && f.gate.kind == f.up.kind && (f.gate.n, f.gate.k) == (f.up.n, f.up.k);
        if fused {
            run(
                k.native(f.gate.kind)?.gateup,
                [(ff / 4) as u32, (t * top) as u32, 1],
                128,
                &[
                    A::P(s.h),
                    A::P(f.gate.w),
                    A::P(f.up.w),
                    A::P(s.ids),
                    A::P(s.ea),
                    A::I(ff as i32),
                    A::I(f.gate.k as i32),
                    A::I(top as i32),
                    A::F(f32::INFINITY),
                ],
            )?;
        } else {
            f.gate.apply(k, s, s.h, s.eg, t, top, grouped)?;
            f.up.apply(k, s, s.h, s.eu, t, top, grouped)?;
            let n = t * top * ff;
            run(
                k.swiglu,
                [n.div_ceil(256) as u32, 1, 1],
                256,
                &[
                    A::P(s.eg),
                    A::P(s.eu),
                    A::P(s.ea),
                    A::I(n as i32),
                    A::F(f32::INFINITY),
                ],
            )?;
        }
        f.down.apply(k, s, s.ea, s.ed, t, 1, grouped)?;
        // The shared expert into y, gated, then the routed experts on top.
        f.sh_gate.apply(k, s, s.h, s.sg, t)?;
        f.sh_up.apply(k, s, s.h, s.su, t)?;
        let sn = t * f.sh_gate.n();
        run(
            k.swiglu,
            [sn.div_ceil(256) as u32, 1, 1],
            256,
            &[
                A::P(s.sg),
                A::P(s.su),
                A::P(s.sa),
                A::I(sn as i32),
                A::F(f32::INFINITY),
            ],
        )?;
        f.sh_down.apply(k, s, s.sa, s.y, t)?;
        run(
            k.scale_sigmoid,
            [(c.embd / 256) as u32, t as u32, 1],
            256,
            &[
                A::P(s.y),
                A::P(s.router + (c.experts * 4) as Ptr),
                A::I(rn as i32),
            ],
        )?;
        run(
            k.moe_combine,
            [(c.embd / 256) as u32, t as u32, 1],
            256,
            &[
                A::P(s.y),
                A::P(s.ed),
                A::P(s.wts),
                A::I(c.embd as i32),
                A::I(top as i32),
            ],
        )
    }

    /// The logits after rows `row..row + t` of the last chunk (or of the MTP block's
    /// output, `mtp`), `t` at most 2.
    /// With `pick`, only each row's greedy pick.
    fn head(&mut self, mtp: bool, row: usize, t: usize, pick: bool) -> anyhow::Result<Head> {
        self.head_on(self.out_gpu, mtp, row, t, pick)
    }

    /// [`Self::head`] on `gpu`'s residual, the output head's or the [`Side`] one's.
    fn head_on(
        &mut self,
        gpu: usize,
        mtp: bool,
        row: usize,
        t: usize,
        pick: bool,
    ) -> anyhow::Result<Head> {
        self.record(gpu)?;
        let head = self.head_pass(gpu, mtp, row, t, pick);
        if head.is_err() {
            self.abort_graphs();
        }
        head?;
        self.launch(gpu)?;
        let c = &self.cfg;
        let s = &self.gpus[gpu].s;
        synchronize()?;
        if pick {
            let mut out = vec![0u32; 2 * t];
            // Safety: picks holds two (index, value) pairs.
            unsafe { mem::copy_d_to_h(out.as_mut_ptr(), s.picks, 2 * t)? };
            return Ok(Head::Picks(out.into_iter().step_by(2).collect()));
        }
        let mut out = vec![0f32; t * c.vocab];
        // Safety: logits holds two rows of `vocab` floats.
        unsafe { mem::copy_d_to_h(out.as_mut_ptr(), s.logits, t * c.vocab)? };
        Ok(Head::Logits(out))
    }

    /// The output head on rows `row..row + t` of the residual, into the logits buffer.
    fn head_pass(
        &self,
        at: usize,
        mtp: bool,
        row: usize,
        t: usize,
        pick: bool,
    ) -> anyhow::Result<()> {
        let c = &self.cfg;
        let gpu = &self.gpus[at];
        gpu.enter()?;
        let (k, s) = (&gpu.k, &gpu.s);
        let r = s.r + (row * c.hc_dim() * 4) as Ptr;
        let (out, head, mtp_head) = match &self.side {
            Some(side) if at == side.gpu => (&side.out, &side.head, side.mtp_head.as_ref()),
            _ => {
                anyhow::ensure!(at == self.out_gpu, "no output head on GPU {at}");
                (&self.out, &self.head, self.mtp.as_ref().map(|m| &m.head))
            }
        };
        let head = match (mtp_head, mtp) {
            (Some(m), true) => m,
            _ => head,
        };
        self.mix(k, s, head, r, t)?;
        // A draft only has to guess: its argmax over the vocabulary's first ids (BPE's
        // earliest, most common merges) costs a fraction of the head's weight reads,
        // and the verify that follows reads the full head.
        let mut vocab = c.vocab;
        match *out {
            Proj::Native { w, kind, k: kk, .. } if mtp && pick && draft_vocab() < c.vocab => {
                vocab = draft_vocab();
                Proj::Native {
                    w,
                    kind,
                    n: vocab,
                    k: kk,
                }
                .apply(k, s, s.h, s.logits, t)?;
            }
            _ => out.apply(k, s, s.h, s.logits, t)?,
        }
        if pick {
            for i in 0..t {
                run(
                    k.argmax,
                    [64, 1, 1],
                    128,
                    &[
                        A::P(s.logits + (i * vocab * 4) as Ptr),
                        A::I(vocab as i32),
                        A::P(s.picks + (i * 8) as Ptr),
                        A::P(0),
                        A::P(0),
                    ],
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_room_refuses_what_would_starve_the_machine() {
        let (total, _) = host_memory().unwrap();
        assert!(ensure_host_room(total).is_err());
        assert!(ensure_host_room(0).is_ok() || host_memory().unwrap().1 < HOST_FLOOR);
    }
}
