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

//! GigaChat4 on CUDA: the [`super::reference`] forward pass, token by token, with
//! teeny-cuda's native kernels (`native/gigachat4.cu` and the i-quant expert
//! projections) launched directly.
//!
//! It does not go through teeny's op graph: every GigaChat4 kernel is hand-written
//! CUDA, and an op there needs a Triton kernel as well.
//!
//! - **Experts** stay in the GGUF's IQ3_XXS / IQ3_S / IQ4_XS blocks (15.7 GB).
//! - **Dense projections** are re-quantised to Q8_0 at load (int8 rows, an f32 scale
//!   per 32), small and norm weights kept in f32.
//! - **Layers** are split across the GPUs in order, most free memory first; the
//!   residual row crosses between them through the host.
//!
//! A prompt is fed in chunks of up to [`CHUNK`] tokens: each dense weight is read once
//! per 64 tokens of a chunk, and each expert's weights once per chunk. Past the DSA indexer's top-k (2048) each
//! attention layer reads only the positions its indexer picks.
//!
//! **Long contexts.** The attention layers' latent caches (18 KB a position) move to
//! host memory when they do not fit beside the weights, and only the rows the indexer
//! picks are brought to the GPU (see [`Pager`]); the indexer's own keys (f16, 2 KB a
//! position) stay on the GPUs, since every token scores every position. A million
//! positions take 19 GB of host memory. A long prompt's tokens between them pick
//! nearly every position, so a prompt is then read in batches of thousands of tokens
//! a layer at a time (see [`Batch`]), and each paged layer streams its whole cache
//! once a batch rather than its picks once a chunk.

use std::ffi::c_void;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use rayon::prelude::*;
use teeny_core::device::context::Context;
use teeny_cuda::device::{CudaDevice, context::Cuda, mem, synchronize};
use teeny_cuda::native::{Function, Module, launch};

use super::config::Config;
use super::gguf::Gguf;
use super::quants::Kind;

type Ptr = u64;

/// Space left free on each GPU for scratch, caches and the driver.
const RESERVE: usize = 1 << 30;

/// How much of a layer [`Engine::layer`] runs.
#[derive(Clone, Copy)]
enum Part {
    Whole,
    /// A paged attention layer up to its attention: the chunk's absorbed queries and
    /// gates are saved to `qa` and `gate`, its picks left in the scratch.
    Pre {
        qa: Ptr,
        gate: Ptr,
    },
    /// The rest, from the attention's output `ol` and the saved `gate`.
    Post {
        ol: Ptr,
        gate: Ptr,
    },
}

/// Locks a paged cache's store or bookkeeping.
fn lock<T>(m: &Mutex<T>) -> anyhow::Result<MutexGuard<'_, T>> {
    m.lock()
        .map_err(|_| anyhow::anyhow!("a paged cache's lock is poisoned"))
}

/// One kernel argument.
#[derive(Clone, Copy)]
enum A {
    P(Ptr),
    I(i32),
    F(f32),
}

fn run(f: Function, grid: [u32; 3], block: u32, args: &[A]) -> anyhow::Result<()> {
    let mut store = args.to_vec();
    let mut ptrs: Vec<*mut c_void> = store
        .iter_mut()
        .map(|a| match a {
            A::P(p) => (p as *mut Ptr).cast(),
            A::I(i) => (i as *mut i32).cast(),
            A::F(f) => (f as *mut f32).cast(),
        })
        .collect();
    // Safety: each kernel below is called with its C signature's arguments, and every
    // pointer is a live allocation of the size the kernel reads or writes.
    unsafe { launch(f, grid, block, &mut ptrs) }
}

fn upload<T: Copy>(v: &[T]) -> anyhow::Result<Ptr> {
    let p = mem::alloc(std::mem::size_of_val(v).max(4))?;
    // Safety: `p` holds `v`.
    unsafe { mem::copy_h_to_d(p, v.as_ptr(), v.len())? };
    Ok(p)
}

fn zeros(floats: usize) -> anyhow::Result<Ptr> {
    let p = mem::alloc(floats * 4)?;
    // Safety: `p` holds `floats` words.
    unsafe { mem::zero_words(p, floats)? };
    Ok(p)
}

/// Up to this many rows, the gated norm is spread over many blocks.
const NORM_SPLIT_ROWS: usize = 4;

/// gigachat4_topk_hist's bins and gigachat4_topk_gather's capacity per token.
const TOPK_BINS: usize = 4096;
const TOPK_CAP: usize = 32768;
/// Up to this many tokens of at least TOPK_MANY_FROM positions take TopkMany.
const TOPK_MANY_ROWS: usize = 4;
const TOPK_MANY_FROM: usize = 32768;

/// The kernels of the many-block top-k and their buffers (the counts kept zeroed
/// between uses).
struct TopkMany {
    hist: Function,
    cut: Function,
    gather: Function,
    cand: Function,
    counts: Ptr,
    tops: Ptr,
    scores: Ptr,
    idx: Ptr,
}

/// The kernels, resolved in one GPU's context.
struct Kernels {
    _modules: Vec<Module>,
    gemv_q8: Function,
    gemm_q8: Function,
    gemv_f32: Function,
    gated_norm: Function,
    /// The gated norm of a few rows over many blocks, and its gate activations
    /// [NORM_SPLIT_ROWS][16].
    gated_norm_gate: Function,
    gated_norm_apply: Function,
    norm_act: Ptr,
    route: Function,
    swiglu: Function,
    moe_combine: Function,
    softcap: Function,
    gdn_chunk: Function,
    rope: Function,
    rope_neox: Function,
    idx_key: Function,
    idx_score: Function,
    /// The FP8 indexer (gigachat4_fp8.cu), on GPUs with FP8 tensor cores: the keys'
    /// quantisation, the scores, and the scores of one token.
    fp8: Option<(Function, Function, Function)>,
    topk: Function,
    /// The top-k of a few tokens over many positions, spread over many blocks.
    topk_many: TopkMany,
    /// Attention for a few tokens, split over the keys, and the splits merged.
    mla_split: Function,
    mla_combine: Function,
    scatter_rows: Function,
    mla_absorb: Function,
    mla_attn_tc: Function,
    mla_out: Function,
    iq3xxs: Function,
    iq3s: Function,
    iq4xs: Function,
    /// The same on tensor cores, each expert's weights decoded once for all its slots
    /// in a chunk.
    iq3xxs_grouped: Function,
    iq3s_grouped: Function,
    iq4xs_grouped: Function,
    expert_lists: Function,
}

impl Kernels {
    fn load(fp8: bool) -> anyhow::Result<Self> {
        let g4 = Module::load("gigachat4")?;
        let f8 = if fp8 {
            let m = Module::load("gigachat4_fp8")?;
            let pair = (
                m.function("gigachat4_fp8_idx_quant")?,
                m.function("gigachat4_fp8_idx_score")?,
                m.function("gigachat4_fp8_idx_score1")?,
            );
            Some((m, pair))
        } else {
            None
        };
        let f = |n: &str| g4.function(&format!("gigachat4_{n}"));
        let exp = |n: &str| -> anyhow::Result<(Module, Function, Function)> {
            let m = Module::load(&format!("expert_gemv_{n}"))?;
            let f = m.function(&format!("expert_gemv_{n}_native"))?;
            let grouped = m.function(&format!("expert_gemv_{n}_native_tc"))?;
            Ok((m, f, grouped))
        };
        let (m1, iq3xxs, iq3xxs_grouped) = exp("iq3xxs")?;
        let (m2, iq3s, iq3s_grouped) = exp("iq3s")?;
        let (m3, iq4xs, iq4xs_grouped) = exp("iq4xs")?;
        Ok(Self {
            gemv_q8: f("gemv_q8")?,
            gemm_q8: f("gemm_q8")?,
            gemv_f32: f("gemv_f32")?,
            gated_norm: f("gated_norm")?,
            gated_norm_gate: f("gated_norm_gate")?,
            gated_norm_apply: f("gated_norm_apply")?,
            norm_act: zeros(NORM_SPLIT_ROWS * 16)?,
            route: f("route")?,
            swiglu: f("swiglu")?,
            moe_combine: f("moe_combine")?,
            softcap: f("softcap")?,
            gdn_chunk: f("gdn_chunk")?,
            rope: f("rope")?,
            rope_neox: f("rope_neox")?,
            idx_key: f("idx_key")?,
            idx_score: f("idx_score_mma")?,
            fp8: f8.as_ref().map(|(_, pair)| *pair),
            topk: f("topk")?,
            topk_many: TopkMany {
                hist: f("topk_hist")?,
                cut: f("topk_cut")?,
                gather: f("topk_gather")?,
                cand: f("topk_cand")?,
                counts: zeros(TOPK_MANY_ROWS * TOPK_BINS)?,
                tops: zeros(TOPK_MANY_ROWS * 2)?,
                scores: zeros(TOPK_MANY_ROWS * TOPK_CAP)?,
                idx: zeros(TOPK_MANY_ROWS * TOPK_CAP)?,
            },
            mla_split: f("mla_split")?,
            mla_combine: f("mla_combine")?,
            scatter_rows: f("scatter_rows")?,
            mla_absorb: f("mla_absorb")?,
            mla_attn_tc: f("mla_attn_tc")?,
            mla_out: f("mla_out")?,
            iq3xxs,
            iq3s,
            iq4xs,
            iq3xxs_grouped,
            iq3s_grouped,
            iq4xs_grouped,
            expert_lists: f("expert_lists")?,
            _modules: [g4, m1, m2, m3]
                .into_iter()
                .chain(f8.map(|(m, _)| m))
                .collect(),
        })
    }
}

/// Per-GPU scratch rows.
struct Scratch {
    x: Ptr,
    h: Ptr,
    a: Ptr,
    b: Ptr,
    c: Ptr,
    d: Ptr,
    e: Ptr,
    logits: Ptr,
    ids: Ptr,
    wts: Ptr,
    /// The indexer's query, key and head weights, its scores and its picks.
    iq: Ptr,
    ik: Ptr,
    iw: Ptr,
    score: Ptr,
    sel: Ptr,
    /// Each expert's slots in the chunk: a count, then up to CHUNK slot numbers.
    lists: Ptr,
    /// A chunk's absorbed queries and weighted latents, per token and head.
    qa: Ptr,
    ol: Ptr,
    /// Tokens the indexer scores at once, so `score` stays small at long contexts.
    score_rows: usize,
    /// With a paged cache: the chunk's new cache rows, the rows its attention reads
    /// (`STAGE` of them), and the picks renumbered to staged rows. Null otherwise.
    fresh: Ptr,
    stage: Ptr,
    psel: Ptr,
    /// The host buffer the stage's rows are gathered into, pinned in this GPU's
    /// context: pinned memory is only fast to copy to the context it was pinned in.
    pinned: *mut f32,
    /// A decoded token's newly picked rows, on their way to their resident slots.
    incoming: Ptr,
}

/// Cache rows a paged layer's attention can read at once. A token reads at most the
/// indexer's top-k, so a chunk's tokens are attended in groups whose rows fit.
const STAGE: usize = 32 * 1024;

/// Floats of indexer scores per GPU: one row of the context per token scored at once.
const SCORE_FLOATS: usize = 32 << 20;

/// Floats in each of the general scratch rows: the widest projection, GDN's qkv.
const ROW: usize = 8192;

/// Tokens of a prompt run together.
pub const CHUNK: usize = 256;

impl Scratch {
    fn new(c: &Config, ctx: usize) -> anyhow::Result<Self> {
        let slots = c.experts_used;
        let t = CHUNK;
        Ok(Self {
            x: zeros(t * c.embd)?,
            h: zeros(t * ROW)?,
            a: zeros(t * ROW.max(slots * c.ff_exp))?,
            b: zeros(t * ROW.max(slots * c.ff_exp))?,
            c: zeros(t * ROW.max(slots * c.embd))?,
            d: zeros(t * ROW)?,
            e: zeros(t * ROW)?,
            logits: zeros(c.vocab.max(t * c.experts))?,
            ids: zeros(t * slots)?,
            wts: zeros(t * slots)?,
            iq: zeros(t * c.idx_heads * c.idx_dim)?,
            ik: zeros(t * c.idx_dim)?,
            iw: zeros(t * c.idx_heads)?,
            // Also the partial attentions of up to 15 tokens split over the keys.
            score: zeros(
                (Self::score_rows(ctx) * ctx)
                    .max(15 * c.idx_top_k.div_ceil(32) * c.heads * (c.kv_lora + 2)),
            )?,
            score_rows: Self::score_rows(ctx),
            fresh: 0,
            stage: 0,
            psel: 0,
            pinned: std::ptr::null_mut(),
            incoming: 0,
            sel: zeros(t * c.idx_top_k)?,
            lists: zeros(c.experts * (t + 1))?,
            qa: zeros(t * c.heads * (c.kv_lora + c.rope_dims))?,
            ol: zeros(t * c.heads * c.kv_lora)?,
        })
    }

    fn score_rows(ctx: usize) -> usize {
        (SCORE_FLOATS / ctx).clamp(1, CHUNK)
    }

    /// The staging buffers a paged cache needs.
    fn page(&mut self, c: &Config) -> anyhow::Result<()> {
        let row = c.kv_lora + c.rope_dims;
        self.fresh = zeros(CHUNK * row)?;
        self.stage = zeros(STAGE * row)?;
        self.pinned = mem::alloc_host::<f32>(STAGE * row)?;
        self.psel = zeros(CHUNK * c.idx_top_k)?;
        self.incoming = zeros(c.idx_top_k * row)?;
        Ok(())
    }

    fn page_bytes(c: &Config) -> usize {
        let row = c.kv_lora + c.rope_dims;
        (CHUNK * row + STAGE * row + CHUNK * c.idx_top_k + c.idx_top_k * row) * 4
    }
}

struct Gpu {
    dev: CudaDevice<'static>,
    k: Kernels,
    s: Scratch,
}

/// A dense projection as Q8_0: `q` [n][k] int8, `s` [n][k / 32] f32.
struct Dense {
    q: Ptr,
    s: Ptr,
    n: usize,
    k: usize,
}

/// A gated norm's weights.
struct Norm {
    w: Ptr,
    up: Ptr,
    down: Ptr,
    dim: usize,
}

/// A stacked expert tensor as the GGUF stores it.
struct Experts {
    w: Ptr,
    kind: Kind,
    n: usize,
    k: usize,
}

enum Mixer {
    Gdn {
        qkv: Dense,
        z: Dense,
        beta: Dense,
        alpha: Dense,
        dt: Ptr,
        a: Ptr,
        conv_w: Ptr,
        norm_w: Ptr,
        out: Dense,
        /// Two `[conv_kernel - 1][conv_dim]` halves, read and written by turns.
        ring: Ptr,
        state: Ptr,
    },
    Mla {
        gate: Dense,
        q_a: Dense,
        q_a_norm: Norm,
        q_b: Dense,
        kv_a: Dense,
        kv_a_norm: Norm,
        wk_b: Ptr,
        wv_b: Ptr,
        out: Dense,
        /// The latent and rotated-key rows, one per position, on the GPU; null when
        /// the cache is paged, and the rows are in the [`Pager`]'s host store `host`.
        cache: Ptr,
        host: usize,
        idx_q_b: Dense,
        idx_k: Dense,
        idx_k_norm: Ptr,
        idx_proj: Dense,
        /// The indexer keys, one f16 row of `idx_dim` per position, or with the FP8
        /// indexer an e4m3 row per position and then a scale per position. They stay
        /// on the GPU even when the cache is paged: every token scores every position.
        idx_cache: Ptr,
    },
}

enum Ffn {
    Dense {
        gate: Dense,
        up: Dense,
        down: Dense,
    },
    Moe {
        router: Ptr,
        bias: Ptr,
        gate: Experts,
        up: Experts,
        down: Experts,
        sh_gate: Dense,
        sh_up: Dense,
        sh_down: Dense,
    },
}

struct Layer {
    gpu: usize,
    attn_norm: Norm,
    post_attn_norm: Norm,
    ffn_norm: Norm,
    post_ffw_norm: Norm,
    mixer: Mixer,
    ffn: Ffn,
    clamp_exp: f32,
    clamp_sh: f32,
}

pub struct Engine<'g> {
    g: &'g Gguf,
    pub cfg: Config,
    gpus: Vec<Gpu>,
    layers: Vec<Layer>,
    out_gpu: usize,
    out_norm: Norm,
    out: Dense,
    pos: usize,
    /// Positions the caches hold.
    ctx: usize,
    /// Whether the MLA caches live in host memory; see [`Pager`].
    paged: Option<Pager>,
    batch: Option<Batch>,
    /// Which half of each GDN ring the next chunk reads.
    parity: usize,
    /// The row of the residual buffer holding the last token fed.
    last: usize,
    _cuda: Cuda<'static>,
}

/// An engine's conversation state, from [`Engine::save`].
pub struct Snapshot {
    /// The cache rows kept.
    n: usize,
    pos: usize,
    parity: usize,
    last: usize,
    bufs: Vec<Vec<u8>>,
    host: Vec<Vec<f32>>,
}

impl Snapshot {
    /// The most tokens a conversation may reach before restoring would be wrong.
    pub fn rows(&self) -> usize {
        self.n
    }
}

/// Q8_0 of `rows` rows of `k` f32: int8 quants and one scale per 32.
fn quantize_q8(v: &[f32], k: usize) -> (Vec<i8>, Vec<f32>) {
    let blocks = v.len() / 32;
    let mut q = vec![0i8; v.len()];
    let mut s = vec![0f32; blocks];
    debug_assert!(k.is_multiple_of(32));
    q.par_chunks_mut(32)
        .zip(s.par_iter_mut())
        .zip(v.par_chunks(32))
        .for_each(|((q, s), v)| {
            let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            let d = amax / 127.0;
            *s = d;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            q.iter_mut()
                .zip(v)
                .for_each(|(q, x)| *q = (x * inv).round() as i8);
        });
    (q, s)
}

impl<'g> Engine<'g> {
    /// Opens every CUDA GPU and loads the model across them, with caches for `ctx`
    /// positions.
    pub fn load(g: &'g Gguf, ctx: usize) -> anyhow::Result<Self> {
        let cfg = Config::from_gguf(g)?;
        anyhow::ensure!(
            cfg.idx_heads == 64 && cfg.idx_dim == 128 && cfg.idx_top_k == 2048,
            "the indexer kernels are built for 64 heads of 128 and a top-k of 2048"
        );
        anyhow::ensure!(
            cfg.ssm_state == 128 && cfg.ssm_k_heads == 16 && cfg.ssm_v_heads == 32,
            "the GDN kernel is built for 16 key and 32 value heads of 128"
        );
        anyhow::ensure!(
            cfg.kv_lora == 512
                && cfg.rope_dims == 64
                && cfg.head_k == 192
                && cfg.head_v == 128
                && cfg.heads == 32,
            "the MLA kernels are built for 32 heads, a 512 latent, 64 RoPE, 192/128 heads"
        );
        anyhow::ensure!(
            cfg.conv_kernel == 4 && cfg.norm_gate_rank == 16,
            "conv kernel / gate rank"
        );
        let cuda = Cuda::try_new()?;
        let devices = cuda.list_devices()?;
        let count = i32::try_from(devices.len())?;
        anyhow::ensure!(count > 0, "no CUDA GPU");
        // The FP8 indexer where every GPU has FP8 tensor cores (8.9 and up), unless
        // TEENY_GIGACHAT4_FP8=0.
        let fp8 = devices.iter().all(|d| (d.major, d.minor) >= (8, 9))
            && std::env::var("TEENY_GIGACHAT4_FP8").as_deref() != Ok("0");
        let mut gpus = Vec::new();
        let mut free = Vec::new();
        for id in 0..count {
            let dev = CudaDevice::try_new(id)?;
            dev.make_current()?;
            let k = Kernels::load(fp8)?;
            let s = Scratch::new(&cfg, ctx)?;
            free.push(mem::mem_info()?.0.saturating_sub(RESERVE));
            gpus.push(Gpu { dev, k, s });
        }
        // Page the MLA caches out to host memory when they do not fit beside the
        // weights (or when TEENY_GIGACHAT4_PAGED says so, 1 for every layer or 0).
        let resident: usize = (0..cfg.layers)
            .map(|l| Self::layer_bytes(g, &cfg, l, ctx, false, fp8))
            .sum::<anyhow::Result<usize>>()?
            + Self::dense_bytes(g, "output.weight")?;
        let forced = std::env::var("TEENY_GIGACHAT4_PAGED").ok();
        let paged = match forced.as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => resident > free.iter().sum::<usize>(),
        };
        if paged {
            for (gpu, f) in gpus.iter_mut().zip(free.iter_mut()) {
                gpu.dev.make_current()?;
                gpu.s.page(&cfg)?;
                *f = f.saturating_sub(Scratch::page_bytes(&cfg));
            }
            eprintln!(
                "paging the attention caches to host memory ({:.1} GB)",
                (ctx * (cfg.kv_lora + cfg.rope_dims)
                    * 4
                    * (cfg.layers - (0..cfg.layers).filter(|&l| cfg.is_recurrent(l)).count()))
                    as f64
                    / 1e9
            );
        }
        // Most free memory first.
        let mut order: Vec<usize> = (0..gpus.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(free[i]));

        let mut layers = Vec::with_capacity(cfg.layers);
        let mut at = 0;
        let mut used = 0usize;
        let out_bytes = Self::dense_bytes(g, "output.weight")?;
        for l in 0..cfg.layers {
            let need = Self::layer_bytes(g, &cfg, l, ctx, paged, fp8)?
                + if l + 1 == cfg.layers { out_bytes } else { 0 };
            while used + need > free[order[at]] {
                at += 1;
                used = 0;
                anyhow::ensure!(
                    at < order.len(),
                    "the model does not fit the GPUs (layer {l})"
                );
            }
            used += need;
            let gpu = order[at];
            gpus[gpu].dev.make_current()?;
            layers.push(Self::load_layer(g, &cfg, l, gpu, ctx, paged, fp8)?);
            eprint!("\rloaded layer {}/{} on GPU {gpu}", l + 1, cfg.layers);
        }
        eprintln!();
        let out_gpu = layers.last().map_or(order[0], |l: &Layer| l.gpu);
        gpus[out_gpu].dev.make_current()?;
        let out_norm = Self::norm(g, "output_norm")?;
        let out = Self::dense(g, "output.weight")?;
        // Forced paging pages every layer, to test it.
        if paged && forced.is_none() {
            Self::unpage_what_fits(&gpus, &mut layers, &cfg, ctx)?;
        }
        let pager = if paged {
            Some(Pager::new(ctx, &cfg, &layers, gpus.len())?)
        } else {
            None
        };
        let batch = Self::batch_buffers(&gpus, &layers, &cfg)?;
        let mut me = Self {
            g,
            cfg,
            gpus,
            layers,
            out_gpu,
            out_norm,
            out,
            pos: 0,
            ctx,
            paged: pager,
            batch,
            parity: 0,
            last: 0,
            _cuda: cuda,
        };
        me.reset()?;
        Ok(me)
    }

    /// Gives each paged attention layer a GPU cache after all when its GPU has room
    /// left over, so only the caches that do not fit cross PCIe; a GPU on a narrow
    /// link (the second GPU here has two lanes) is then never paged at moderate
    /// contexts.
    fn unpage_what_fits(
        gpus: &[Gpu],
        layers: &mut [Layer],
        c: &Config,
        ctx: usize,
    ) -> anyhow::Result<()> {
        let floats = ctx * (c.kv_lora + c.rope_dims);
        // Fill the GPUs with the most room first.
        let mut order: Vec<usize> = (0..gpus.len()).collect();
        let mut room = Vec::new();
        for gpu in gpus {
            gpu.dev.make_current()?;
            room.push(mem::mem_info()?.0.saturating_sub(RESERVE));
        }
        order.sort_by_key(|&i| std::cmp::Reverse(room[i]));
        for &gi in &order {
            gpus[gi].dev.make_current()?;
            for layer in layers.iter_mut().filter(|l| l.gpu == gi) {
                if let Mixer::Mla { cache, .. } = &mut layer.mixer {
                    if *cache == 0 && room[gi] >= floats * 4 {
                        *cache = zeros(floats)?;
                        room[gi] -= floats * 4;
                    }
                }
            }
        }
        let left = layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Mla { cache: 0, .. }))
            .count();
        eprintln!("{left} attention layer caches paged to host memory");
        Ok(())
    }

    /// The batch buffers, as many tokens as fit (up to 8192, or TEENY_GIGACHAT4_BATCH),
    /// when some attention cache is paged.
    fn batch_buffers(gpus: &[Gpu], layers: &[Layer], c: &Config) -> anyhow::Result<Option<Batch>> {
        let paged_on = |gi: usize| {
            layers
                .iter()
                .any(|l| l.gpu == gi && matches!(l.mixer, Mixer::Mla { cache: 0, .. }))
        };
        if !(0..gpus.len()).any(paged_on) {
            return Ok(None);
        }
        let env = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        };
        let row = c.kv_lora + c.rope_dims;
        let per_x = c.embd * 4;
        let per_attn = (c.heads * (row + c.kv_lora + 2 + c.head_v) + c.idx_top_k + 2) * 4;
        let cap = env("TEENY_GIGACHAT4_BATCH").unwrap_or(16384);
        let mut tokens = vec![0; gpus.len()];
        for (gi, gpu) in gpus.iter().enumerate() {
            if !layers.iter().any(|l| l.gpu == gi) {
                continue;
            }
            gpu.dev.make_current()?;
            let free = mem::mem_info()?.0.saturating_sub(BATCH_RESERVE);
            let per = per_x + if paged_on(gi) { per_attn } else { 0 };
            tokens[gi] = cap.min(free / per) / CHUNK * CHUNK;
            if tokens[gi] < 2 * CHUNK {
                eprintln!("no room to read prompts in batches");
                return Ok(None);
            }
        }
        let mut bufs = vec![BatchBufs::default(); gpus.len()];
        for (gi, gpu) in gpus.iter().enumerate() {
            if tokens[gi] == 0 {
                continue;
            }
            gpu.dev.make_current()?;
            let b = &mut bufs[gi];
            let n = tokens[gi];
            b.x = zeros(n * c.embd)?;
            if paged_on(gi) {
                b.qa = zeros(n * c.heads * row)?;
                b.gate = zeros(n * c.heads * c.head_v)?;
                b.ol = zeros(n * c.heads * c.kv_lora)?;
                b.ml = zeros(n * c.heads * 2)?;
                b.sel = zeros(n * c.idx_top_k)?;
                b.rng = zeros(n * 2)?;
            }
        }
        let size = tokens.iter().copied().max().unwrap_or(0);
        let block = env("TEENY_GIGACHAT4_BLOCK")
            .unwrap_or(STAGE)
            .clamp(1, STAGE);
        eprintln!("reading prompts in batches of {size} tokens, per GPU {tokens:?}");
        Ok(Some(Batch {
            size,
            tokens,
            block,
            bufs,
        }))
    }

    fn dense_bytes(g: &Gguf, name: &str) -> anyhow::Result<usize> {
        Ok(g.info(name)?.elements() * 9 / 8)
    }

    fn layer_bytes(
        g: &Gguf,
        c: &Config,
        l: usize,
        ctx: usize,
        paged: bool,
        fp8: bool,
    ) -> anyhow::Result<usize> {
        let p = format!("blk.{l}.");
        let mut n = if c.is_recurrent(l) {
            0
        } else {
            let latent = if paged {
                0
            } else {
                (c.kv_lora + c.rope_dims) * 4
            };
            ctx * (latent + Self::idx_row_bytes(c, fp8))
        };
        for (name, info) in &g.tensors {
            if !name.starts_with(&p) {
                continue;
            }
            n += if name.contains("exps") {
                info.kind.bytes(info.elements())?
            } else {
                info.elements() * 9 / 8
            };
        }
        Ok(n)
    }

    fn f32s(g: &Gguf, name: &str) -> anyhow::Result<Ptr> {
        upload(&g.f32(name)?)
    }

    fn norm(g: &Gguf, prefix: &str) -> anyhow::Result<Norm> {
        let w = g.f32(&format!("{prefix}.weight"))?;
        Ok(Norm {
            dim: w.len(),
            w: upload(&w)?,
            up: Self::f32s(g, &format!("{prefix}_gate_up.weight"))?,
            down: Self::f32s(g, &format!("{prefix}_gate_down.weight"))?,
        })
    }

    /// A dense projection, decoded and re-quantised to Q8_0 a slab of rows at a time.
    fn dense(g: &Gguf, name: &str) -> anyhow::Result<Dense> {
        let info = g.info(name)?;
        let k = info.row();
        let n = info.elements() / k;
        anyhow::ensure!(k.is_multiple_of(128), "{name}: rows of {k}");
        let q = mem::alloc(n * k)?;
        let s = mem::alloc(n * k / 32 * 4)?;
        const SLAB: usize = 4096;
        let mut rows = Vec::new();
        for first in (0..n).step_by(SLAB) {
            let count = SLAB.min(n - first);
            rows.clear();
            g.rows(name, first, count, &mut rows)?;
            let (qq, ss) = quantize_q8(&rows, k);
            // Safety: the slab lies inside the allocations above.
            unsafe {
                mem::copy_h_to_d(q + (first * k) as Ptr, qq.as_ptr(), qq.len())?;
                mem::copy_h_to_d(s + (first * k / 32 * 4) as Ptr, ss.as_ptr(), ss.len())?;
            }
        }
        Ok(Dense { q, s, n, k })
    }

    fn experts(g: &Gguf, name: &str) -> anyhow::Result<Experts> {
        let info = g.info(name)?;
        anyhow::ensure!(
            matches!(info.kind, Kind::IQ3XXS | Kind::IQ3S | Kind::IQ4XS),
            "{name} is {:?}, which has no expert kernel",
            info.kind
        );
        Ok(Experts {
            w: upload(g.raw(name)?)?,
            kind: info.kind,
            k: info.ne[0],
            n: info.ne[1],
        })
    }

    /// An indexer key's bytes: f16, or e4m3 and an f32 scale.
    fn idx_row_bytes(c: &Config, fp8: bool) -> usize {
        if fp8 { c.idx_dim + 4 } else { c.idx_dim * 2 }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_layer(
        g: &Gguf,
        c: &Config,
        l: usize,
        gpu: usize,
        ctx: usize,
        paged: bool,
        fp8: bool,
    ) -> anyhow::Result<Layer> {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mixer = if c.is_recurrent(l) {
            let conv_dim = 2 * c.ssm_k_heads * c.ssm_state + c.ssm_v_heads * c.ssm_state;
            Mixer::Gdn {
                qkv: Self::dense(g, &p("attn_qkv.weight"))?,
                z: Self::dense(g, &p("attn_gate.weight"))?,
                beta: Self::dense(g, &p("ssm_beta.weight"))?,
                alpha: Self::dense(g, &p("ssm_alpha.weight"))?,
                dt: Self::f32s(g, &p("ssm_dt.bias"))?,
                a: Self::f32s(g, &p("ssm_a"))?,
                conv_w: Self::f32s(g, &p("ssm_conv1d.weight"))?,
                norm_w: Self::f32s(g, &p("ssm_norm.weight"))?,
                out: Self::dense(g, &p("ssm_out.weight"))?,
                ring: zeros(2 * (c.conv_kernel - 1) * conv_dim)?,
                state: zeros(c.ssm_v_heads * c.ssm_state * c.ssm_state)?,
            }
        } else {
            Mixer::Mla {
                gate: Self::dense(g, &p("attn_gate.weight"))?,
                q_a: Self::dense(g, &p("attn_q_a.weight"))?,
                q_a_norm: Self::norm(g, &p("attn_q_a_norm"))?,
                q_b: Self::dense(g, &p("attn_q_b.weight"))?,
                kv_a: Self::dense(g, &p("attn_kv_a_mqa.weight"))?,
                kv_a_norm: Self::norm(g, &p("attn_kv_a_norm"))?,
                wk_b: Self::f32s(g, &p("attn_k_b.weight"))?,
                wv_b: Self::f32s(g, &p("attn_v_b.weight"))?,
                out: Self::dense(g, &p("attn_output.weight"))?,
                cache: if paged {
                    0
                } else {
                    zeros(ctx * (c.kv_lora + c.rope_dims))?
                },
                host: (0..l).filter(|&m| !c.is_recurrent(m)).count(),
                idx_q_b: Self::dense(g, &p("indexer.attn_q_b.weight"))?,
                idx_k: Self::dense(g, &p("indexer.attn_k.weight"))?,
                idx_k_norm: Self::f32s(g, &p("indexer.k_norm.weight"))?,
                idx_proj: Self::dense(g, &p("indexer.proj.weight"))?,
                idx_cache: zeros(ctx * Self::idx_row_bytes(c, fp8) / 4)?,
            }
        };
        let ffn = if l < c.dense_lead {
            Ffn::Dense {
                gate: Self::dense(g, &p("ffn_gate.weight"))?,
                up: Self::dense(g, &p("ffn_up.weight"))?,
                down: Self::dense(g, &p("ffn_down.weight"))?,
            }
        } else {
            Ffn::Moe {
                router: Self::f32s(g, &p("ffn_gate_inp.weight"))?,
                bias: Self::f32s(g, &p("exp_probs_b.bias"))?,
                gate: Self::experts(g, &p("ffn_gate_exps.weight"))?,
                up: Self::experts(g, &p("ffn_up_exps.weight"))?,
                down: Self::experts(g, &p("ffn_down_exps.weight"))?,
                sh_gate: Self::dense(g, &p("ffn_gate_shexp.weight"))?,
                sh_up: Self::dense(g, &p("ffn_up_shexp.weight"))?,
                sh_down: Self::dense(g, &p("ffn_down_shexp.weight"))?,
            }
        };
        Ok(Layer {
            gpu,
            attn_norm: Self::norm(g, &p("attn_norm"))?,
            post_attn_norm: Self::norm(g, &p("post_attention_norm"))?,
            ffn_norm: Self::norm(g, &p("ffn_norm"))?,
            post_ffw_norm: Self::norm(g, &p("post_ffw_norm"))?,
            mixer,
            ffn,
            clamp_exp: c.clamp_exp[l],
            clamp_sh: c.clamp_shexp[l],
        })
    }

    /// Forgets the context: the recurrent states and convolution rings go back to zero
    /// (the attention caches are simply overwritten).
    pub fn reset(&mut self) -> anyhow::Result<()> {
        let c = &self.cfg;
        let conv_dim = 2 * c.ssm_k_heads * c.ssm_state + c.ssm_v_heads * c.ssm_state;
        for l in &self.layers {
            if let Mixer::Gdn { ring, state, .. } = &l.mixer {
                self.gpus[l.gpu].dev.make_current()?;
                // Safety: the sizes they were allocated with.
                unsafe {
                    mem::zero_words(*ring, 2 * (c.conv_kernel - 1) * conv_dim)?;
                    mem::zero_words(*state, c.ssm_v_heads * c.ssm_state * c.ssm_state)?;
                }
            }
        }
        for gpu in &self.gpus {
            gpu.dev.make_current()?;
            synchronize()?;
        }
        self.pos = 0;
        self.parity = 0;
        if let Some(p) = &self.paged {
            p.invalidate();
        }
        Ok(())
    }

    /// The most tokens the cache holds.
    pub fn context(&self) -> usize {
        self.ctx
    }

    /// The state a conversation of `n` or fewer tokens overwrites: the recurrent
    /// layers' states and the first `n` rows of the attention and indexer caches. A
    /// short unrelated request can then run, and [`Self::restore`] put back the
    /// longer conversation the caches held before, without reading it again.
    pub fn save(&self, n: usize) -> anyhow::Result<Snapshot> {
        let n = n.min(self.pos);
        for gpu in &self.gpus {
            gpu.dev.make_current()?;
            synchronize()?;
        }
        let mut bufs = Vec::new();
        for (gpu, dev, len) in self.regions(n) {
            self.gpus[gpu].dev.make_current()?;
            let mut b = vec![0u8; len];
            // Safety: regions() gives spans inside the buffers' allocations.
            unsafe { mem::copy_d_to_h(b.as_mut_ptr(), dev, len)? };
            bufs.push(b);
        }
        let row = self.cfg.kv_lora + self.cfg.rope_dims;
        let mut host = Vec::new();
        if let Some(p) = &self.paged {
            for h in &p.host {
                host.push(lock(h)?[..n * row].to_vec());
            }
        }
        Ok(Snapshot {
            n,
            pos: self.pos,
            parity: self.parity,
            last: self.last,
            bufs,
            host,
        })
    }

    /// Puts back what [`Self::save`] saved. The caller makes sure that since then no
    /// conversation went past the snapshot's `n` tokens, nor did the engine reload.
    pub fn restore(&mut self, snap: &Snapshot) -> anyhow::Result<()> {
        for ((gpu, dev, len), b) in self.regions(snap.n).into_iter().zip(&snap.bufs) {
            self.gpus[gpu].dev.make_current()?;
            anyhow::ensure!(b.len() == len, "a snapshot of another engine");
            // Safety: as in save().
            unsafe { mem::copy_h_to_d(dev, b.as_ptr(), len)? };
        }
        let row = self.cfg.kv_lora + self.cfg.rope_dims;
        if let Some(p) = &self.paged {
            for (h, b) in p.host.iter().zip(&snap.host) {
                lock(h)?[..snap.n * row].copy_from_slice(b);
            }
            p.invalidate();
        }
        for gpu in &self.gpus {
            gpu.dev.make_current()?;
            synchronize()?;
        }
        self.pos = snap.pos;
        self.parity = snap.parity;
        self.last = snap.last;
        Ok(())
    }

    /// The GPU spans save() keeps, in a fixed order: (GPU, address, bytes).
    fn regions(&self, n: usize) -> Vec<(usize, Ptr, usize)> {
        let c = &self.cfg;
        let conv_dim = 2 * c.ssm_k_heads * c.ssm_state + c.ssm_v_heads * c.ssm_state;
        let row = c.kv_lora + c.rope_dims;
        let mut out = Vec::new();
        for l in &self.layers {
            let g = l.gpu;
            match &l.mixer {
                Mixer::Gdn { ring, state, .. } => {
                    out.push((g, *ring, 4 * 2 * (c.conv_kernel - 1) * conv_dim));
                    out.push((g, *state, 4 * c.ssm_v_heads * c.ssm_state * c.ssm_state));
                }
                Mixer::Mla {
                    cache, idx_cache, ..
                } => {
                    if *cache != 0 {
                        out.push((g, *cache, 4 * n * row));
                    }
                    if self.gpus[g].k.fp8.is_some() {
                        out.push((g, *idx_cache, n * c.idx_dim));
                        out.push((g, *idx_cache + (self.ctx * c.idx_dim) as Ptr, 4 * n));
                    } else {
                        out.push((g, *idx_cache, 2 * n * c.idx_dim));
                    }
                }
            }
        }
        out
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Feeds `tokens` at the next positions and returns the last one's logits.
    /// How many prompt tokens to feed [`Self::forward`] at a time when a caller wants
    /// to check between pieces (to stop for a client that left) without slowing the
    /// read: a few batches when they are read in batches, else 4096.
    pub fn piece(&self) -> usize {
        self.batch.as_ref().map_or(4096, |b| 2 * b.size)
    }

    pub fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(!tokens.is_empty(), "no tokens");
        anyhow::ensure!(
            self.pos + tokens.len() <= self.ctx,
            "{} tokens past position {} overflow the {}-token context",
            tokens.len(),
            self.pos,
            self.ctx
        );
        match self.batch.as_ref().map(|b| b.size) {
            Some(_) if tokens.len() > CHUNK => self.feed_batches(tokens)?,
            _ => {
                for chunk in tokens.chunks(CHUNK) {
                    self.chunk(chunk)?;
                }
            }
        }
        self.read_logits()
    }

    fn gemv(k: &Kernels, w: &Dense, x: Ptr, y: Ptr, t: usize) -> anyhow::Result<()> {
        // Tensor cores for a chunk's wide projections; measured slower below these.
        if t >= 16 && w.n >= 256 {
            return run(
                k.gemm_q8,
                [w.n.div_ceil(32) as u32, t.div_ceil(64) as u32, 1],
                128,
                &[
                    A::P(w.q),
                    A::P(w.s),
                    A::P(x),
                    A::P(y),
                    A::I(w.n as i32),
                    A::I(w.k as i32),
                    A::I(t as i32),
                ],
            );
        }
        run(
            k.gemv_q8,
            [w.n.div_ceil(4) as u32, 1, 1],
            128,
            &[
                A::P(w.q),
                A::P(w.s),
                A::P(x),
                A::P(y),
                A::I(w.n as i32),
                A::I(w.k as i32),
                A::I(t as i32),
            ],
        )
    }

    /// The gated norm of `t` rows of `x` (row stride `sin`), times `mult`, into `out`
    /// or added to `residual` (row stride `sout`).
    #[allow(clippy::too_many_arguments)]
    fn norm_into(
        k: &Kernels,
        n: &Norm,
        x: Ptr,
        out: Ptr,
        residual: Ptr,
        eps: f32,
        mult: f32,
        t: usize,
        sin: usize,
        sout: usize,
    ) -> anyhow::Result<()> {
        if t <= NORM_SPLIT_ROWS {
            run(
                k.gated_norm_gate,
                [16, t as u32, 1],
                256,
                &[
                    A::P(x),
                    A::P(n.w),
                    A::P(n.up),
                    A::P(k.norm_act),
                    A::I(n.dim as i32),
                    A::F(eps),
                    A::I(sin as i32),
                ],
            )?;
            return run(
                k.gated_norm_apply,
                [n.dim.div_ceil(256) as u32, t as u32, 1],
                256,
                &[
                    A::P(x),
                    A::P(n.w),
                    A::P(n.down),
                    A::P(k.norm_act),
                    A::P(out),
                    A::P(residual),
                    A::I(n.dim as i32),
                    A::F(eps),
                    A::F(mult),
                    A::I(sin as i32),
                    A::I(sout as i32),
                ],
            );
        }
        run(
            k.gated_norm,
            [t as u32, 1, 1],
            256,
            &[
                A::P(x),
                A::P(n.w),
                A::P(n.up),
                A::P(n.down),
                A::P(out),
                A::P(residual),
                A::I(n.dim as i32),
                A::F(eps),
                A::F(mult),
                A::I(sin as i32),
                A::I(sout as i32),
            ],
        )
    }

    /// [`Self::norm_into`] over packed rows of `dim`.
    #[allow(clippy::too_many_arguments)]
    fn norm_rows(
        k: &Kernels,
        n: &Norm,
        x: Ptr,
        out: Ptr,
        residual: Ptr,
        eps: f32,
        mult: f32,
        t: usize,
    ) -> anyhow::Result<()> {
        Self::norm_into(k, n, x, out, residual, eps, mult, t, n.dim, n.dim)
    }

    fn swiglu(k: &Kernels, g: Ptr, u: Ptr, out: Ptr, n: usize, limit: f32) -> anyhow::Result<()> {
        run(
            k.swiglu,
            [n.div_ceil(256) as u32, 1, 1],
            256,
            &[A::P(g), A::P(u), A::P(out), A::I(n as i32), A::F(limit)],
        )
    }

    /// Slot `s`'s projection by expert `ids[s]`: `x` row `s / top_k`. With `lists`
    /// (a prompt chunk's), each expert's weights are decoded once for all its slots.
    #[allow(clippy::too_many_arguments)]
    fn expert(
        k: &Kernels,
        e: &Experts,
        x: Ptr,
        ids: Ptr,
        y: Ptr,
        slots: usize,
        top_k: usize,
        lists: Option<(Ptr, usize)>,
    ) -> anyhow::Result<()> {
        let (f, grouped) = match e.kind {
            Kind::IQ3XXS => (k.iq3xxs, k.iq3xxs_grouped),
            Kind::IQ3S => (k.iq3s, k.iq3s_grouped),
            Kind::IQ4XS => (k.iq4xs, k.iq4xs_grouped),
            other => anyhow::bail!("no expert kernel for {other:?}"),
        };
        if let Some((lists, experts)) = lists {
            return run(
                grouped,
                [(e.n / 32) as u32, experts as u32, CHUNK.div_ceil(32) as u32],
                128,
                &[
                    A::P(x),
                    A::P(e.w),
                    A::P(lists),
                    A::P(y),
                    A::I(e.n as i32),
                    A::I(e.k as i32),
                    A::I(top_k as i32),
                    A::I(CHUNK as i32),
                ],
            );
        }
        run(
            f,
            [(e.n / 8) as u32, slots as u32, 1],
            128,
            &[
                A::P(x),
                A::P(e.w),
                A::P(ids),
                A::P(y),
                A::I(e.n as i32),
                A::I(e.k as i32),
                A::I(top_k as i32),
                A::I(top_k as i32),
                A::I(0),
                A::P(0),
                A::P(0),
            ],
        )
    }

    /// Moves the `t` residual rows from GPU `from` to GPU `to`, through the host.
    fn cross(&self, from: usize, to: usize, t: usize) -> anyhow::Result<()> {
        let n = t * self.cfg.embd;
        let mut rows = vec![0f32; n];
        self.gpus[from].dev.make_current()?;
        synchronize()?;
        // Safety: both residual buffers hold CHUNK rows of embd.
        unsafe { mem::copy_d_to_h(rows.as_mut_ptr(), self.gpus[from].s.x, n)? };
        self.gpus[to].dev.make_current()?;
        unsafe { mem::copy_h_to_d(self.gpus[to].s.x, rows.as_ptr(), n)? };
        Ok(())
    }

    /// Up to [`CHUNK`] tokens through every layer, from `self.pos`.
    fn chunk(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let t = tokens.len();
        debug_assert!(t <= CHUNK);
        let mut cur = self.layers[0].gpu;
        let rows = self.embed(tokens)?;
        self.gpus[cur].dev.make_current()?;
        // Safety: `x` holds CHUNK rows of embd.
        unsafe { mem::copy_h_to_d(self.gpus[cur].s.x, rows.as_ptr(), rows.len())? };
        for li in 0..self.layers.len() {
            let gpu = self.layers[li].gpu;
            if gpu != cur {
                self.cross(cur, gpu, t)?;
                cur = gpu;
            }
            let x = self.gpus[cur].s.x;
            self.layer(li, x, t, self.pos, self.parity, Part::Whole)?;
        }
        if cur != self.out_gpu {
            self.cross(cur, self.out_gpu, t)?;
        }
        self.pos += t;
        self.parity ^= 1;
        self.last = t - 1;
        Ok(())
    }

    /// A long prompt through every layer, from `self.pos`, in batches. Each GPU's run
    /// of layers has its own thread, which takes a batch in parts its buffers hold and
    /// passes the batch's residual rows on to the next GPU's thread, so the GPUs work
    /// on successive batches at once.
    fn feed_batches(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let b = self
            .batch
            .take()
            .ok_or_else(|| anyhow::anyhow!("no batch buffers"))?;
        let fed = Shared(&*self).feed(&b, tokens);
        self.batch = Some(b);
        let last = fed?;
        let embd = self.cfg.embd;
        // The last token's row where read_logits looks.
        let out = &self.gpus[self.out_gpu];
        out.dev.make_current()?;
        // Safety: a row of embd.
        unsafe { mem::copy_h_to_d(out.s.x, last[last.len() - embd..].as_ptr(), embd)? };
        self.last = 0;
        self.pos += tokens.len();
        self.parity ^= tokens.len().div_ceil(CHUNK) & 1;
        Ok(())
    }

    /// GPU `gpu`'s `layers` for a batch's `rows`, at positions `pos ..`, its first
    /// chunk reading GDN ring half `parity`: in parts of the size the GPU's buffers
    /// hold.
    #[allow(clippy::too_many_arguments)]
    fn segment(
        &self,
        b: &Batch,
        sel: &mut [i32],
        gpu: usize,
        layers: std::ops::Range<usize>,
        rows: &mut [f32],
        pos: usize,
        parity: usize,
    ) -> anyhow::Result<()> {
        let embd = self.cfg.embd;
        let n = rows.len() / embd;
        let size = b.tokens[gpu];
        for sub in (0..n).step_by(size) {
            let m = size.min(n - sub);
            let part = &mut rows[sub * embd..(sub + m) * embd];
            // Safety: the GPU's batch residual holds `size` rows of embd.
            unsafe { mem::copy_h_to_d(b.bufs[gpu].x, part.as_ptr(), part.len())? };
            let parity = parity ^ ((sub / CHUNK) & 1);
            self.sub_batch(b, sel, gpu, layers.clone(), pos + sub, parity, m)?;
            synchronize()?;
            unsafe { mem::copy_d_to_h(part.as_mut_ptr(), b.bufs[gpu].x, part.len())? };
        }
        Ok(())
    }

    /// GPU `gpu`'s `layers` for `n` tokens of a batch at positions `pos ..`, their
    /// residual rows in its batch buffer, the first chunk reading GDN ring half
    /// `parity`.
    #[allow(clippy::too_many_arguments)]
    fn sub_batch(
        &self,
        b: &Batch,
        sel: &mut [i32],
        gpu: usize,
        layers: std::ops::Range<usize>,
        pos: usize,
        parity: usize,
        n: usize,
    ) -> anyhow::Result<()> {
        let (embd, heads, top) = (self.cfg.embd, self.cfg.heads, self.cfg.idx_top_k);
        let row = self.cfg.kv_lora + self.cfg.rope_dims;
        let (kv_lora, head_v) = (self.cfg.kv_lora, self.cfg.head_v);
        let chunks = n.div_ceil(CHUNK);
        let span = |i: usize| (i * CHUNK, (n - i * CHUNK).min(CHUNK));
        let bufs = b.bufs[gpu];
        let x = |a: usize| bufs.x + (a * embd * 4) as Ptr;
        let parity = |i: usize| parity ^ (i & 1);
        let sel = &mut sel[..n * top];
        for li in layers {
            let host = match self.layers[li].mixer {
                Mixer::Mla { cache: 0, host, .. } => Some(host),
                _ => None,
            };
            let Some(host) = host else {
                for i in 0..chunks {
                    let (a, t) = span(i);
                    self.layer(li, x(a), t, pos + a, parity(i), Part::Whole)?;
                }
                continue;
            };
            for i in 0..chunks {
                let (a, t) = span(i);
                let part = Part::Pre {
                    qa: bufs.qa + (a * heads * row * 4) as Ptr,
                    gate: bufs.gate + (a * heads * head_v * 4) as Ptr,
                };
                self.layer(li, x(a), t, pos + a, parity(i), part)?;
                if pos + a + t > top {
                    synchronize()?;
                    // Safety: the scratch holds t rows of picks, `sel` n.
                    unsafe {
                        mem::copy_d_to_h(
                            sel[a * top..].as_mut_ptr(),
                            self.gpus[gpu].s.sel,
                            t * top,
                        )?
                    };
                }
            }
            self.stream(b, sel, gpu, host, pos, n)?;
            for i in 0..chunks {
                let (a, t) = span(i);
                let part = Part::Post {
                    ol: bufs.ol + (a * heads * kv_lora * 4) as Ptr,
                    gate: bufs.gate + (a * heads * head_v * 4) as Ptr,
                };
                self.layer(li, x(a), t, pos + a, parity(i), part)?;
            }
        }
        Ok(())
    }

    /// A paged attention layer's attention for the batch's `n` tokens, whose absorbed
    /// queries are in the batch buffers and picks in `sel`: the layer's host cache
    /// goes to the GPU in blocks of contiguous positions, each token attending to its
    /// picks in the block and merging with the blocks before.
    fn stream(
        &self,
        b: &Batch,
        sel: &mut [i32],
        gpu: usize,
        host: usize,
        pos: usize,
        n: usize,
    ) -> anyhow::Result<()> {
        let c = &self.cfg;
        let (top, row) = (c.idx_top_k, c.kv_lora + c.rope_dims);
        let end = pos + n;
        let Gpu { k, s, .. } = &self.gpus[gpu];
        let bufs = b.bufs[gpu];
        let pager = self
            .paged
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a paged layer without a pager"))?;
        pager.invalidate();
        let store = lock(&pager.host[host])?;
        // Tokens that see no more than the top-k read every position they see; the
        // rest their picks. Sorted, a block's picks are a contiguous run of each row.
        sel.par_chunks_mut(top).enumerate().for_each(|(i, p)| {
            let seen = pos + i + 1;
            if seen <= top {
                for (j, v) in p.iter_mut().enumerate() {
                    *v = if j < seen { j as i32 } else { i32::MAX };
                }
            } else {
                p.sort_unstable();
            }
        });
        // Safety: n rows of picks, two words a token's stats per head, and n rows of
        // outputs, within the batch buffers.
        unsafe {
            mem::copy_h_to_d(bufs.sel, sel.as_ptr(), n * top)?;
            mem::zero_words(bufs.ol, n * c.heads * c.kv_lora)?;
            mem::zero_words(bufs.ml, n * c.heads * 2)?;
        }
        let mut rng = vec![0i32; n * 2];
        // Safety: the pinned buffer holds STAGE rows, and a block is at most that.
        let pinned = unsafe { std::slice::from_raw_parts_mut(s.pinned, b.block * row) };
        for lo in (0..end).step_by(b.block) {
            let hi = (lo + b.block).min(end);
            rng.par_chunks_mut(2)
                .zip(sel.par_chunks(top))
                .for_each(|(r, p)| {
                    let first = p.partition_point(|&v| (v as usize) < lo);
                    let last = p.partition_point(|&v| (v as usize) < hi);
                    r[0] = first as i32;
                    r[1] = (last - first) as i32;
                });
            let rows = &store[lo * row..hi * row];
            pinned[..rows.len()]
                .par_chunks_mut(row * 256)
                .zip(rows.par_chunks(row * 256))
                .for_each(|(d, r)| d.copy_from_slice(r));
            // Blocking copies on the stream the previous block's attention runs on,
            // so they overwrite its ranges and rows only after it.
            unsafe {
                mem::copy_h_to_d(bufs.rng, rng.as_ptr(), rng.len())?;
                mem::copy_h_to_d(s.stage, s.pinned.cast_const(), rows.len())?;
            }
            run(
                k.mla_attn_tc,
                [n as u32, 1, 1],
                128,
                &[
                    A::P(bufs.qa),
                    A::P(s.stage),
                    A::P(bufs.ol),
                    A::I(pos as i32),
                    A::F(c.kq_scale()),
                    A::P(bufs.sel),
                    A::I(lo as i32),
                    A::P(bufs.rng),
                    A::P(bufs.ml),
                ],
            )?;
        }
        Ok(())
    }

    /// The tokens' embedding rows.
    fn embed(&self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let mut rows = Vec::with_capacity(tokens.len() * self.cfg.embd);
        for &tok in tokens {
            self.g
                .rows("token_embd.weight", tok as usize, 1, &mut rows)?;
        }
        Ok(rows)
    }

    /// Layer `li` for the `t` residual rows at `x` on its GPU, at positions `pos ..`,
    /// reading GDN ring half `parity`. `part` is the whole layer or, for a batch, the
    /// halves before and after a paged attention.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        li: usize,
        x: Ptr,
        t: usize,
        pos: usize,
        parity: usize,
        part: Part,
    ) -> anyhow::Result<()> {
        let Self {
            cfg,
            gpus,
            layers,
            paged: pager,
            ctx,
            ..
        } = self;
        let ctx = *ctx;
        let c = cfg;
        let layer = &layers[li];
        let Gpu { k, s, .. } = &gpus[layer.gpu];
        let eps = c.eps;
        let embd = c.embd;
        let conv_half = ((c.conv_kernel - 1)
            * (2 * c.ssm_k_heads * c.ssm_state + c.ssm_v_heads * c.ssm_state)
            * 4) as Ptr;
        let [corr0, corr1] = c.yarn_corr_dims();
        let yarn = [
            A::I(pos as i32),
            A::F(c.rope_base),
            A::F(c.rope_scale),
            A::F(corr0),
            A::F(corr1),
        ];
        Self::norm_rows(k, &layer.attn_norm, x, s.h, 0, eps, 1.0, t)?;
        match &layer.mixer {
            Mixer::Gdn {
                qkv,
                z,
                beta,
                alpha,
                dt,
                a,
                conv_w,
                norm_w,
                out,
                ring,
                state,
            } => {
                Self::gemv(k, qkv, s.h, s.a, t)?;
                Self::gemv(k, z, s.h, s.b, t)?;
                Self::gemv(k, beta, s.h, s.d, t)?;
                Self::gemv(k, alpha, s.h, s.e, t)?;
                let (ring_in, ring_out) = if parity == 0 {
                    (*ring, *ring + conv_half)
                } else {
                    (*ring + conv_half, *ring)
                };
                run(
                    k.gdn_chunk,
                    [c.ssm_v_heads as u32, 1, 1],
                    c.ssm_state as u32,
                    &[
                        A::P(s.a),
                        A::P(s.b),
                        A::P(s.d),
                        A::P(s.e),
                        A::P(*dt),
                        A::P(*a),
                        A::P(*conv_w),
                        A::P(*norm_w),
                        A::P(ring_in),
                        A::P(ring_out),
                        A::P(*state),
                        A::P(s.c),
                        A::I(t as i32),
                        A::F(eps),
                    ],
                )?;
                Self::gemv(k, out, s.c, s.a, t)?;
            }
            Mixer::Mla {
                gate,
                q_a,
                q_a_norm,
                q_b,
                kv_a,
                kv_a_norm,
                wk_b,
                wv_b,
                out,
                cache,
                host,
                idx_q_b,
                idx_k,
                idx_k_norm,
                idx_proj,
                idx_cache,
            } => {
                let row_len = c.kv_lora + c.rope_dims;
                if let Part::Post { ol, gate: gates } = part {
                    // Safety: t rows of each, the sizes of the batch's and the
                    // scratch buffers.
                    unsafe {
                        mem::copy_d_to_d::<f32>(s.ol, ol, t * c.heads * c.kv_lora)?;
                        mem::copy_d_to_d::<f32>(s.b, gates, t * c.heads * c.head_v)?;
                    }
                    run(
                        k.mla_out,
                        [c.heads as u32, t as u32, 1],
                        128,
                        &[A::P(s.ol), A::P(*wv_b), A::P(s.b), A::P(s.c)],
                    )?;
                    Self::gemv(k, out, s.c, s.a, t)?;
                } else {
                    let qrow = c.heads * c.head_k;
                    Self::gemv(k, gate, s.h, s.b, t)?;
                    Self::gemv(k, q_a, s.h, s.d, t)?;
                    let alpha_q = (embd as f32 / c.q_lora as f32).sqrt();
                    Self::norm_rows(k, q_a_norm, s.d, s.e, 0, eps, alpha_q, t)?;
                    Self::gemv(k, q_b, s.e, s.a, t)?;
                    run(
                        k.rope,
                        [c.heads as u32, t as u32, 1],
                        (c.rope_dims / 2) as u32,
                        &[
                            [
                                A::P(s.a),
                                A::I(c.head_k as i32),
                                A::I((c.head_k - c.rope_dims) as i32),
                                A::I(qrow as i32),
                            ]
                            .as_slice(),
                            &yarn,
                        ]
                        .concat(),
                    )?;
                    // The chunk's latents and rotated keys into the cache rows.
                    Self::gemv(k, kv_a, s.h, s.d, t)?;
                    let paged = *cache == 0;
                    let slot = if paged {
                        s.fresh
                    } else {
                        *cache + (pos * row_len * 4) as Ptr
                    };
                    let alpha_kv = (embd as f32 / c.kv_lora as f32).sqrt();
                    Self::norm_into(
                        k, kv_a_norm, s.d, slot, 0, eps, alpha_kv, t, row_len, row_len,
                    )?;
                    run(
                        k.rope,
                        [1, t as u32, 1],
                        (c.rope_dims / 2) as u32,
                        &[
                            [
                                A::P(s.d),
                                A::I(row_len as i32),
                                A::I(c.kv_lora as i32),
                                A::I(row_len as i32),
                            ]
                            .as_slice(),
                            &yarn,
                        ]
                        .concat(),
                    )?;
                    // Safety: t rows of the rotated keys, after each cache row's latent.
                    unsafe {
                        mem::copy_2d_d_to_d(
                            slot + (c.kv_lora * 4) as Ptr,
                            row_len * 4,
                            s.d + (c.kv_lora * 4) as Ptr,
                            row_len * 4,
                            c.rope_dims * 4,
                            t,
                        )?
                    };
                    if let Some(pager) = pager.as_ref().filter(|_| paged) {
                        let mut store = lock(&pager.host[*host])?;
                        let rows = &mut store[pos * row_len..(pos + t) * row_len];
                        synchronize()?;
                        // Safety: `rows` holds the t new rows.
                        unsafe { mem::copy_d_to_h(rows.as_mut_ptr(), s.fresh, t * row_len)? };
                    }
                    // The DSA indexer: the chunk's keys into its cache, and for the
                    // tokens that see more than the top-k, the positions they read.
                    Self::gemv(k, idx_k, s.h, s.ik, t)?;
                    // FP8 keys go through the query rows' scratch, free until the
                    // queries below, as f16.
                    let kscale = *idx_cache + (ctx * c.idx_dim) as Ptr;
                    let key = match k.fp8 {
                        Some(_) => s.iq,
                        None => *idx_cache + (pos * c.idx_dim * 2) as Ptr,
                    };
                    run(
                        k.idx_key,
                        [t as u32, 1, 1],
                        c.idx_dim as u32,
                        &[[A::P(s.ik), A::P(*idx_k_norm), A::P(key)].as_slice(), &yarn].concat(),
                    )?;
                    if let Some((quant, _, _)) = k.fp8 {
                        run(
                            quant,
                            [t as u32, 1, 1],
                            c.idx_dim as u32,
                            &[A::P(s.iq), A::P(*idx_cache), A::P(kscale), A::I(pos as i32)],
                        )?;
                    }
                    let last_seen = pos + t;
                    if last_seen > c.idx_top_k {
                        let irow = c.idx_heads * c.idx_dim;
                        Self::gemv(k, idx_q_b, s.e, s.iq, t)?;
                        run(
                            k.rope_neox,
                            [c.idx_heads as u32, t as u32, 1],
                            (c.rope_dims / 2) as u32,
                            &[
                                [A::P(s.iq), A::I(c.idx_dim as i32), A::I(irow as i32)].as_slice(),
                                &yarn,
                            ]
                            .concat(),
                        )?;
                        Self::gemv(k, idx_proj, s.h, s.iw, t)?;
                        for a in (0..t).step_by(s.score_rows) {
                            let n = s.score_rows.min(t - a);
                            let seen = pos + a + n;
                            if seen <= c.idx_top_k {
                                continue;
                            }
                            let (f, keys, per, threads): (Function, &[A], usize, u32) = match k.fp8
                            {
                                Some((_, _, one)) if n == 1 => {
                                    (one, &[A::P(*idx_cache), A::P(kscale)], 1, 128)
                                }
                                Some((_, score, _)) => {
                                    (score, &[A::P(*idx_cache), A::P(kscale)], 4, 512)
                                }
                                None => (k.idx_score, &[A::P(*idx_cache)], 4, 512),
                            };
                            run(
                                f,
                                [seen.div_ceil(2048) as u32, n.div_ceil(per) as u32, 1],
                                threads,
                                &[
                                    [A::P(s.iq + (a * irow * 4) as Ptr)].as_slice(),
                                    keys,
                                    &[
                                        A::P(s.iw + (a * c.idx_heads * 4) as Ptr),
                                        A::P(s.score),
                                        A::I((pos + a) as i32),
                                        A::I(ctx as i32),
                                        A::I(c.idx_top_k as i32),
                                        A::F(1.0 / ((c.idx_dim * c.idx_heads) as f32).sqrt()),
                                        A::I(n as i32),
                                    ]
                                    .as_slice(),
                                ]
                                .concat(),
                            )?;
                            if n <= TOPK_MANY_ROWS && seen >= TOPK_MANY_FROM {
                                let m = &k.topk_many;
                                let blocks = seen.div_ceil(256 * 16).min(256) as u32;
                                let common = [
                                    A::P(s.score),
                                    A::I((pos + a) as i32),
                                    A::I(ctx as i32),
                                    A::I(c.idx_top_k as i32),
                                ];
                                run(
                                    m.hist,
                                    [blocks, n as u32, 1],
                                    256,
                                    &[common.as_slice(), &[A::P(m.counts)]].concat(),
                                )?;
                                run(
                                    m.cut,
                                    [n as u32, 1, 1],
                                    1024,
                                    &[
                                        A::I((pos + a) as i32),
                                        A::I(c.idx_top_k as i32),
                                        A::P(m.counts),
                                        A::P(m.tops),
                                    ],
                                )?;
                                run(
                                    m.gather,
                                    [blocks, n as u32, 1],
                                    256,
                                    &[
                                        common.as_slice(),
                                        &[A::P(m.tops), A::P(m.tops), A::P(m.scores), A::P(m.idx)],
                                    ]
                                    .concat(),
                                )?;
                                run(
                                    m.cand,
                                    [n as u32, 1, 1],
                                    1024,
                                    &[
                                        common.as_slice(),
                                        &[
                                            A::P(m.tops),
                                            A::P(m.scores),
                                            A::P(m.idx),
                                            A::P(s.sel + (a * c.idx_top_k * 4) as Ptr),
                                        ],
                                    ]
                                    .concat(),
                                )?;
                                continue;
                            }
                            run(
                                k.topk,
                                [n as u32, 1, 1],
                                1024,
                                &[
                                    A::P(s.score),
                                    A::I((pos + a) as i32),
                                    A::I(ctx as i32),
                                    A::I(c.idx_top_k as i32),
                                    A::P(s.sel + (a * c.idx_top_k * 4) as Ptr),
                                ],
                            )?;
                        }
                    }
                    // A chunk's heads share each key row on tensor cores; a few tokens
                    // split their keys across blocks instead.
                    let tc = t >= 16;
                    run(
                        k.mla_absorb,
                        [c.heads as u32, t as u32, 1],
                        128,
                        &[A::P(s.a), A::P(*wk_b), A::P(s.qa)],
                    )?;
                    if let Part::Pre { qa, gate: gates } = part {
                        // Safety: t rows of each, as above.
                        unsafe {
                            mem::copy_d_to_d::<f32>(qa, s.qa, t * c.heads * row_len)?;
                            mem::copy_d_to_d::<f32>(gates, s.b, t * c.heads * c.head_v)?;
                        }
                        return Ok(());
                    }
                    let attend = |rows: Ptr, sel: Ptr, a: usize, n: usize| {
                        Self::attend(k, s, c, tc, rows, sel, pos, a, n)
                    };
                    match pager.as_ref().filter(|_| paged) {
                        None => attend(*cache, s.sel, 0, t)?,
                        Some(pager)
                            if t == 1
                                && pos >= c.idx_top_k
                                && pager.decode(k, s, *host, pos, c.idx_top_k, row_len)? =>
                        {
                            attend(s.stage, s.psel, 0, 1)?;
                        }
                        Some(pager) => {
                            pager.invalidate();
                            let groups = lock(&pager.picks)?.groups(s, pos, t, c.idx_top_k)?;
                            for g in groups {
                                pager.stage(s, *host, &g, row_len)?;
                                // No wait: the CPU gathers the next group while this one
                                // runs. Its upload is a blocking copy on the same stream,
                                // so it overwrites the stage only after this attention.
                                attend(s.stage, s.psel, g.first, g.tokens)?;
                            }
                        }
                    }
                    run(
                        k.mla_out,
                        [c.heads as u32, t as u32, 1],
                        128,
                        &[A::P(s.ol), A::P(*wv_b), A::P(s.b), A::P(s.c)],
                    )?;
                    Self::gemv(k, out, s.c, s.a, t)?;
                }
            }
        }
        Self::norm_rows(k, &layer.post_attn_norm, s.a, 0, x, eps, 1.0, t)?;
        Self::norm_rows(k, &layer.ffn_norm, x, s.h, 0, eps, 1.0, t)?;
        match &layer.ffn {
            Ffn::Dense { gate, up, down } => {
                Self::gemv(k, gate, s.h, s.a, t)?;
                Self::gemv(k, up, s.h, s.b, t)?;
                Self::swiglu(k, s.a, s.b, s.d, t * gate.n, layer.clamp_sh)?;
                Self::gemv(k, down, s.d, s.e, t)?;
            }
            Ffn::Moe {
                router,
                bias,
                gate,
                up,
                down,
                sh_gate,
                sh_up,
                sh_down,
            } => {
                let top = c.experts_used;
                let slots = t * top;
                run(
                    k.gemv_f32,
                    [c.experts.div_ceil(4) as u32, 1, 1],
                    128,
                    &[
                        A::P(*router),
                        A::P(s.h),
                        A::P(s.logits),
                        A::I(c.experts as i32),
                        A::I(embd as i32),
                        A::I(t as i32),
                    ],
                )?;
                run(
                    k.route,
                    [t as u32, 1, 1],
                    256,
                    &[
                        A::P(s.logits),
                        A::P(*bias),
                        A::P(s.ids),
                        A::P(s.wts),
                        A::I(c.experts as i32),
                        A::I(top as i32),
                        A::F(c.expert_scale),
                        A::I(i32::from(c.expert_norm)),
                    ],
                )?;
                // The shared expert into `e`, the routed ones added to it.
                Self::gemv(k, sh_gate, s.h, s.a, t)?;
                Self::gemv(k, sh_up, s.h, s.b, t)?;
                Self::swiglu(k, s.a, s.b, s.d, t * sh_gate.n, layer.clamp_sh)?;
                Self::gemv(k, sh_down, s.d, s.e, t)?;
                // A chunk groups its slots by expert; a token runs them as they come.
                let lists = if t > 1 {
                    run(
                        k.expert_lists,
                        [c.experts.div_ceil(256) as u32, 1, 1],
                        256,
                        &[
                            A::P(s.ids),
                            A::I(slots as i32),
                            A::I(c.experts as i32),
                            A::I(CHUNK as i32),
                            A::P(s.lists),
                        ],
                    )?;
                    Some((s.lists, c.experts))
                } else {
                    None
                };
                Self::expert(k, gate, s.h, s.ids, s.a, slots, top, lists)?;
                Self::expert(k, up, s.h, s.ids, s.b, slots, top, lists)?;
                Self::swiglu(k, s.a, s.b, s.d, slots * gate.n, layer.clamp_exp)?;
                // Each slot's activations are their own row: one slot per "token".
                Self::expert(k, down, s.d, s.ids, s.c, slots, 1, lists)?;
                run(
                    k.moe_combine,
                    [embd.div_ceil(256) as u32, t as u32, 1],
                    256,
                    &[
                        A::P(s.e),
                        A::P(s.c),
                        A::P(s.wts),
                        A::I(embd as i32),
                        A::I(top as i32),
                    ],
                )?;
            }
        }
        Self::norm_rows(k, &layer.post_ffw_norm, s.e, 0, x, eps, 1.0, t)?;
        Ok(())
    }

    /// The logits of the last token fed.
    /// MLA attention for tokens `a .. a + n` of the chunk, reading cache rows from
    /// `rows` and, for tokens past the top-k, the picks in `sel` (from token `a`).
    #[allow(clippy::too_many_arguments)]
    fn attend(
        k: &Kernels,
        s: &Scratch,
        c: &Config,
        tc: bool,
        rows: Ptr,
        sel: Ptr,
        pos: usize,
        a: usize,
        n: usize,
    ) -> anyhow::Result<()> {
        let row_len = c.kv_lora + c.rope_dims;
        if tc {
            run(
                k.mla_attn_tc,
                [n as u32, 1, 1],
                128,
                &[
                    A::P(s.qa + (a * c.heads * row_len * 4) as Ptr),
                    A::P(rows),
                    A::P(s.ol + (a * c.heads * c.kv_lora * 4) as Ptr),
                    A::I((pos + a) as i32),
                    A::F(c.kq_scale()),
                    A::P(sel),
                    A::I(0),
                    A::P(0),
                    A::P(0),
                ],
            )
        } else {
            // Few tokens: the keys split across blocks, as many as the most keys a
            // token reads need, so a decoded token still fills the GPU.
            let seen = (pos + a + n).min(c.idx_top_k);
            let splits = seen.div_ceil(32);
            run(
                k.mla_split,
                [splits as u32, n as u32, 1],
                256,
                &[
                    A::P(s.qa + (a * c.heads * row_len * 4) as Ptr),
                    A::P(rows),
                    A::P(sel),
                    A::P(s.score),
                    A::I((pos + a) as i32),
                    A::F(c.kq_scale()),
                    A::I(splits as i32),
                ],
            )?;
            run(
                k.mla_combine,
                [c.heads as u32, n as u32, 1],
                128,
                &[
                    A::P(s.score),
                    A::P(s.ol + (a * c.heads * c.kv_lora * 4) as Ptr),
                    A::I(splits as i32),
                ],
            )
        }
    }

    fn read_logits(&mut self) -> anyhow::Result<Vec<f32>> {
        let c = &self.cfg;
        let Gpu { dev, k, s } = &self.gpus[self.out_gpu];
        dev.make_current()?;
        let x = s.x + (self.last * c.embd * 4) as Ptr;
        Self::norm_rows(k, &self.out_norm, x, s.h, 0, c.eps, 1.0, 1)?;
        Self::gemv(k, &self.out, s.h, s.logits, 1)?;
        if c.softcap > 0.0 {
            run(
                k.softcap,
                [c.vocab.div_ceil(256) as u32, 1, 1],
                256,
                &[A::P(s.logits), A::I(c.vocab as i32), A::F(c.softcap)],
            )?;
        }
        synchronize()?;
        let mut logits = vec![0f32; c.vocab];
        // Safety: `logits` holds vocab floats.
        unsafe { mem::copy_d_to_h(logits.as_mut_ptr(), s.logits, c.vocab)? };
        Ok(logits)
    }
}

/// A paged MLA cache: every position's latent row in host memory.
///
/// For each attention layer of a chunk, the rows its tokens read (the first positions,
/// for tokens that see no more than the top-k, and each other token's picks) are
/// copied into a pinned buffer, sent to the GPU's stage in one transfer, and the
/// picks renumbered to stage rows; the attention kernels then run on the stage
/// unchanged. Attention is exact: the indexer already chose what each token reads,
/// and paging only moves those rows.
///
/// The store is ordinary memory, not pinned: pinning a million positions (19 GB)
/// would exceed the usual locked-memory limit.
struct Pager {
    /// One store per attention layer, `ctx` rows each, locked so that the GPUs'
    /// threads reading a batch each use their own layers'.
    host: Vec<Mutex<Vec<f32>>>,
    /// The chunk-by-chunk path's bookkeeping.
    picks: Mutex<Picks>,
    /// Per attention layer, when paged: the rows decoding keeps on the GPU.
    resident: Vec<Option<Mutex<Resident>>>,
    /// Bumped whenever something else writes the stage, which the resident rows
    /// live in.
    stage_gen: AtomicU64,
}

/// A paged layer's rows kept on the GPU while decoding, in its share of its GPU's
/// stage: consecutive tokens pick mostly the same positions, so each uploads only
/// the rows it newly picks, into the slots of rows no longer picked.
struct Resident {
    /// The first stage row of the layer's share, and its rows.
    base: usize,
    len: usize,
    /// The stage generation the slots are valid for.
    generation: u64,
    /// Each position's slot or -1, and each slot's position or -1.
    slot_of: Vec<i32>,
    pos_of: Vec<i32>,
    /// The token that last used each slot, and the current one.
    used: Vec<u32>,
    token: u32,
    /// Where the search for a slot to reuse resumes.
    clock: usize,
}

/// Which stage row each position went to, for [`Pager::stage`].
struct Picks {
    /// The chunk's picks, read back from the GPU.
    sel: Vec<i32>,
    /// For each position, the group that last staged it and its stage row.
    stamp: Vec<u32>,
    slot: Vec<i32>,
    group: u32,
}

/// A paged prompt's batch: [`Engine::feed_batch`] takes this many tokens through one
/// layer at a time, so each paged attention layer streams its host cache to the GPU
/// once a batch, in contiguous blocks, instead of once a chunk. (A chunk's tokens
/// between them pick nearly every position.)
struct Batch {
    /// Tokens a batch: the most any GPU takes at once.
    size: usize,
    /// Tokens each GPU takes at once.
    tokens: Vec<usize>,
    /// Cache rows a block of the stream, at most [`STAGE`].
    block: usize,
    bufs: Vec<BatchBufs>,
}

/// The engine as the threads reading a batch share it.
struct Shared<'e, 'g>(&'e Engine<'g>);

// Safety: each thread uses only its own GPU: that GPU's context (made current on the
// thread), scratch, batch buffers and layers, whose paged stores are behind locks. The
// CUDA driver API may be called from any thread.
unsafe impl Sync for Shared<'_, '_> {}

impl Shared<'_, '_> {
    /// The prompt's tokens through every layer, from the engine's position; returns
    /// the last batch's residual rows.
    fn feed(&self, b: &Batch, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let e = self.0;
        let (embd, top) = (e.cfg.embd, e.cfg.idx_top_k);
        let (pos, parity) = (e.pos, e.parity);
        // Each GPU's run of layers, in order.
        let mut segments: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
        for (li, l) in e.layers.iter().enumerate() {
            match segments.last_mut() {
                Some((g, r)) if *g == l.gpu => r.end = li + 1,
                _ => segments.push((l.gpu, li..li + 1)),
            }
        }
        anyhow::ensure!(
            segments
                .iter()
                .enumerate()
                .all(|(i, (g, _))| segments[..i].iter().all(|(h, _)| h != g)),
            "a GPU holds layers apart"
        );
        type Rows = (usize, Vec<f32>);
        std::thread::scope(|scope| {
            let (feed, mut rx) = std::sync::mpsc::sync_channel::<Rows>(1);
            let mut threads = Vec::new();
            for (gpu, layers) in segments {
                let (tx, next) = std::sync::mpsc::sync_channel::<Rows>(1);
                let input = std::mem::replace(&mut rx, next);
                // The thread takes the engine as Shared, which may cross threads.
                let this = self;
                threads.push(scope.spawn(move || -> anyhow::Result<()> {
                    let e = this.0;
                    e.gpus[gpu].dev.make_current()?;
                    let mut sel = vec![0i32; b.tokens[gpu] * top];
                    for (start, mut rows) in input {
                        let par = parity ^ ((start / CHUNK) & 1);
                        e.segment(
                            b,
                            &mut sel,
                            gpu,
                            layers.clone(),
                            &mut rows,
                            pos + start,
                            par,
                        )?;
                        if tx.send((start, rows)).is_err() {
                            break;
                        }
                    }
                    Ok(())
                }));
            }
            // The last GPU's batches drain as they come, or its thread would wait on
            // a full channel while this one waits to feed the first GPU.
            let drain = scope.spawn(move || rx.into_iter().last());
            let mut start = 0;
            for batch in tokens.chunks(b.size) {
                let rows = e.embed(batch)?;
                if feed.send((start, rows)).is_err() {
                    break;
                }
                start += batch.len();
            }
            drop(feed);
            let last = drain
                .join()
                .map_err(|_| anyhow::anyhow!("the batch drain panicked"))?;
            for t in threads {
                t.join()
                    .map_err(|_| anyhow::anyhow!("a GPU's thread panicked"))??;
            }
            let (_, rows) = last.ok_or_else(|| anyhow::anyhow!("no batch came through"))?;
            debug_assert_eq!(rows.len() % embd, 0);
            Ok(rows)
        })
    }
}

/// A GPU's batch buffers: the residual rows (on every GPU with layers) and, on a
/// GPU with paged attention layers, the absorbed queries, gates, attention outputs,
/// softmax maxima and sums, picks and ranges. Null where absent.
#[derive(Clone, Copy, Default)]
struct BatchBufs {
    x: Ptr,
    qa: Ptr,
    gate: Ptr,
    ol: Ptr,
    ml: Ptr,
    sel: Ptr,
    rng: Ptr,
}

/// Free memory each GPU keeps beside the batch buffers.
const BATCH_RESERVE: usize = 256 << 20;

/// Chunk tokens whose rows are staged together.
struct Group {
    first: usize,
    tokens: usize,
    /// The position of each stage row.
    list: Vec<i32>,
    /// Each token's picks as stage rows, `top` per token.
    psel: Vec<i32>,
}

impl Pager {
    fn new(ctx: usize, c: &Config, all: &[Layer], gpus: usize) -> anyhow::Result<Self> {
        let row = c.kv_lora + c.rope_dims;
        let layers = (0..c.layers).filter(|&l| !c.is_recurrent(l)).count();
        // Each GPU's stage split evenly between its paged layers.
        let mut resident: Vec<Option<Mutex<Resident>>> = (0..layers).map(|_| None).collect();
        for gpu in 0..gpus {
            let hosts: Vec<usize> = all
                .iter()
                .filter(|l| l.gpu == gpu)
                .filter_map(|l| match l.mixer {
                    Mixer::Mla { cache: 0, host, .. } => Some(host),
                    _ => None,
                })
                .collect();
            let Some(len) = STAGE.checked_div(hosts.len()) else {
                continue;
            };
            if len < c.idx_top_k {
                continue;
            }
            for (i, &h) in hosts.iter().enumerate() {
                resident[h] = Some(Mutex::new(Resident {
                    base: i * len,
                    len,
                    generation: u64::MAX,
                    slot_of: Vec::new(),
                    pos_of: Vec::new(),
                    used: Vec::new(),
                    token: 0,
                    clock: 0,
                }));
            }
        }
        Ok(Self {
            resident,
            stage_gen: AtomicU64::new(0),
            // Zeroed allocations are mapped lazily, so only the positions used cost
            // memory.
            host: (0..layers)
                .map(|_| Mutex::new(vec![0f32; ctx * row]))
                .collect(),
            picks: Mutex::new(Picks {
                sel: Vec::new(),
                stamp: vec![0; ctx],
                slot: vec![0; ctx],
                group: 0,
            }),
        })
    }

    /// Marks the resident rows stale: the stage is about to hold something else.
    fn invalidate(&self) {
        self.stage_gen.fetch_add(1, Ordering::Relaxed);
    }

    /// For a decoded token at `pos` past the top-k, its picks (in the scratch) of
    /// paged attention layer `layer` as rows of the stage: the picks already resident
    /// stay, the rest are uploaded into slots no pick uses. Returns false when the
    /// layer keeps no resident rows.
    fn decode(
        &self,
        k: &Kernels,
        s: &Scratch,
        layer: usize,
        pos: usize,
        top: usize,
        row: usize,
    ) -> anyhow::Result<bool> {
        let Some(res) = self.resident[layer].as_ref() else {
            return Ok(false);
        };
        let mut r = lock(res)?;
        let current = self.stage_gen.load(Ordering::Relaxed);
        if r.generation != current {
            let ctx = lock(&self.host[layer])?.len() / row;
            r.slot_of = vec![-1; ctx];
            r.pos_of = vec![-1; r.len];
            r.used = vec![0; r.len];
            r.clock = 0;
            r.generation = current;
        }
        // This token's own row was just written: never serve an older one.
        let old = r.slot_of[pos];
        if old >= 0 {
            r.pos_of[old as usize] = -1;
            r.slot_of[pos] = -1;
        }
        r.token = r.token.wrapping_add(1).max(1);
        let token = r.token;
        let mut picks = vec![0i32; top];
        synchronize()?;
        // Safety: the scratch holds a token's `top` picks.
        unsafe { mem::copy_d_to_h(picks.as_mut_ptr(), s.sel, top)? };
        let mut psel = vec![0i32; top];
        let mut new = Vec::new();
        for (i, &p) in picks.iter().enumerate() {
            let slot = r.slot_of[p as usize];
            if slot >= 0 {
                r.used[slot as usize] = token;
                psel[i] = (r.base + slot as usize) as i32;
            } else {
                new.push(i);
            }
        }
        let mut slots = Vec::with_capacity(new.len());
        for &i in &new {
            // A slot no pick of this token uses; there are len >= top of them.
            let slot = loop {
                let c = r.clock;
                r.clock = (c + 1) % r.len;
                if r.used[c] != token {
                    break c;
                }
            };
            let p = picks[i];
            let gone = r.pos_of[slot];
            if gone >= 0 {
                r.slot_of[gone as usize] = -1;
            }
            r.pos_of[slot] = p;
            r.slot_of[p as usize] = slot as i32;
            r.used[slot] = token;
            psel[i] = (r.base + slot) as i32;
            slots.push(psel[i]);
        }
        if !new.is_empty() {
            let store = lock(&self.host[layer])?;
            // Sent as f16, half the bytes over GPU1's narrow link; the rows are
            // widened back on the GPU. Safety: the pinned buffer holds STAGE >= top
            // rows of f32, so twice that of f16.
            let pinned = unsafe {
                std::slice::from_raw_parts_mut(s.pinned.cast::<half::f16>(), new.len() * row)
            };
            // Hundreds of scattered rows a token: one thread alone takes ~100 us.
            pinned
                .par_chunks_mut(row * 32)
                .zip(new.par_chunks(32))
                .for_each(|(dst, idx)| {
                    for (d, &i) in dst.chunks_mut(row).zip(idx) {
                        let p = picks[i] as usize;
                        for (d, &v) in d.iter_mut().zip(&store[p * row..(p + 1) * row]) {
                            *d = half::f16::from_f32(v);
                        }
                    }
                });
            let dst = s.psel + (top * 4) as Ptr;
            // Safety: at most `top` rows into `incoming`, and their slots after the
            // picks in psel, which holds CHUNK * top.
            unsafe {
                mem::copy_h_to_d(s.incoming, pinned.as_ptr(), new.len() * row)?;
                mem::copy_h_to_d(dst, slots.as_ptr(), slots.len())?;
            }
            run(
                k.scatter_rows,
                [new.len() as u32, 1, 1],
                128,
                &[A::P(s.incoming), A::P(s.stage), A::P(dst)],
            )?;
        }
        // Safety: a token's picks.
        unsafe { mem::copy_h_to_d(s.psel, psel.as_ptr(), top)? };
        Ok(true)
    }

    /// Puts group `g`'s rows of attention layer `layer` and its renumbered picks on
    /// the GPU.
    fn stage(&self, s: &Scratch, layer: usize, g: &Group, row: usize) -> anyhow::Result<()> {
        let n = g.list.len();
        // Safety: the pinned buffer holds STAGE rows, and a group stages at most that.
        let pinned = unsafe { std::slice::from_raw_parts_mut(s.pinned, n * row) };
        let store = lock(&self.host[layer])?;
        pinned
            .par_chunks_mut(row * 64)
            .zip(g.list.par_chunks(64))
            .for_each(|(dst, rows)| {
                for (d, &p) in dst.chunks_mut(row).zip(rows) {
                    d.copy_from_slice(&store[p as usize * row..(p as usize + 1) * row]);
                }
            });
        // Safety: at most STAGE rows and CHUNK tokens of picks, the sizes allocated.
        unsafe {
            mem::copy_h_to_d(s.stage, s.pinned.cast_const(), n * row)?;
            mem::copy_h_to_d(s.psel, g.psel.as_ptr(), g.psel.len().max(1))?;
        }
        Ok(())
    }
}

impl Picks {
    /// Splits the chunk's `t` tokens at `pos` into groups whose rows fit the stage.
    fn groups(
        &mut self,
        s: &Scratch,
        pos: usize,
        t: usize,
        top: usize,
    ) -> anyhow::Result<Vec<Group>> {
        if pos + t > top {
            self.sel.resize(t * top, 0);
            synchronize()?;
            // Safety: `sel` holds t rows of `top` picks.
            unsafe { mem::copy_d_to_h(self.sel.as_mut_ptr(), s.sel, t * top)? };
        }
        let mut groups = Vec::new();
        let mut g = Self::open(&mut self.group, 0);
        for i in 0..t {
            let seen = pos + i + 1;
            if seen <= top {
                // Tokens that see every position come first in a chunk and read rows
                // 0 .. seen in order, so they extend the stage's leading positions.
                for p in g.list.len()..seen {
                    self.stamp[p] = self.group;
                    self.slot[p] = p as i32;
                    g.list.push(p as i32);
                }
                g.psel.resize(g.psel.len() + top, 0);
            } else {
                let picks = &self.sel[i * top..(i + 1) * top];
                let new = picks
                    .iter()
                    .filter(|&&p| self.stamp[p as usize] != self.group)
                    .count();
                if g.list.len() + new > STAGE {
                    g.tokens = i - g.first;
                    groups.push(std::mem::replace(&mut g, Self::open(&mut self.group, i)));
                }
                for &p in picks {
                    let p = p as usize;
                    if self.stamp[p] != self.group {
                        self.stamp[p] = self.group;
                        self.slot[p] = g.list.len() as i32;
                        g.list.push(p as i32);
                    }
                    g.psel.push(self.slot[p]);
                }
            }
        }
        g.tokens = t - g.first;
        groups.push(g);
        Ok(groups)
    }

    fn open(group: &mut u32, first: usize) -> Group {
        // A new stamp marks every position unstaged; zero is never one.
        *group = group.wrapping_add(1).max(1);
        Group {
            first,
            tokens: 0,
            list: Vec::new(),
            psel: Vec::new(),
        }
    }
}
