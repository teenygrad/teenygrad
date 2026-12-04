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
//! attention layer reads only the positions its indexer picks; the context is capped
//! by the caches allocated at load.

use std::ffi::c_void;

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

/// The kernels, resolved in one GPU's context.
struct Kernels {
    _modules: Vec<Module>,
    gemv_q8: Function,
    gemm_q8: Function,
    gemv_f32: Function,
    gated_norm: Function,
    route: Function,
    swiglu: Function,
    moe_combine: Function,
    softcap: Function,
    gdn_chunk: Function,
    rope: Function,
    rope_neox: Function,
    idx_key: Function,
    idx_score: Function,
    topk: Function,
    mla: Function,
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
    fn load() -> anyhow::Result<Self> {
        let g4 = Module::load("gigachat4")?;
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
            route: f("route")?,
            swiglu: f("swiglu")?,
            moe_combine: f("moe_combine")?,
            softcap: f("softcap")?,
            gdn_chunk: f("gdn_chunk")?,
            rope: f("rope")?,
            rope_neox: f("rope_neox")?,
            idx_key: f("idx_key")?,
            idx_score: f("idx_score")?,
            topk: f("topk")?,
            mla: f("mla")?,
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
            _modules: vec![g4, m1, m2, m3],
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
}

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
            score: zeros(t * ctx)?,
            sel: zeros(t * c.idx_top_k)?,
            lists: zeros(c.experts * (t + 1))?,
            qa: zeros(t * c.heads * (c.kv_lora + c.rope_dims))?,
            ol: zeros(t * c.heads * c.kv_lora)?,
        })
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
        cache: Ptr,
        idx_q_b: Dense,
        idx_k: Dense,
        idx_k_norm: Ptr,
        idx_proj: Dense,
        /// The indexer keys, one row of `idx_dim` per position.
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
    /// Which half of each GDN ring the next chunk reads.
    parity: usize,
    /// The row of the residual buffer holding the last token fed.
    last: usize,
    _cuda: Cuda<'static>,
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
        let count = i32::try_from(cuda.list_devices()?.len())?;
        anyhow::ensure!(count > 0, "no CUDA GPU");
        let mut gpus = Vec::new();
        let mut free = Vec::new();
        for id in 0..count {
            let dev = CudaDevice::try_new(id)?;
            dev.make_current()?;
            let k = Kernels::load()?;
            let s = Scratch::new(&cfg, ctx)?;
            free.push(mem::mem_info()?.0.saturating_sub(RESERVE));
            gpus.push(Gpu { dev, k, s });
        }
        // Most free memory first.
        let mut order: Vec<usize> = (0..gpus.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(free[i]));

        let mut layers = Vec::with_capacity(cfg.layers);
        let mut at = 0;
        let mut used = 0usize;
        let out_bytes = Self::dense_bytes(g, "output.weight")?;
        for l in 0..cfg.layers {
            let need = Self::layer_bytes(g, &cfg, l, ctx)?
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
            layers.push(Self::load_layer(g, &cfg, l, gpu, ctx)?);
            eprint!("\rloaded layer {}/{} on GPU {gpu}", l + 1, cfg.layers);
        }
        eprintln!();
        let out_gpu = layers.last().map_or(order[0], |l: &Layer| l.gpu);
        gpus[out_gpu].dev.make_current()?;
        let out_norm = Self::norm(g, "output_norm")?;
        let out = Self::dense(g, "output.weight")?;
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
            parity: 0,
            last: 0,
            _cuda: cuda,
        };
        me.reset()?;
        Ok(me)
    }

    fn dense_bytes(g: &Gguf, name: &str) -> anyhow::Result<usize> {
        Ok(g.info(name)?.elements() * 9 / 8)
    }

    fn layer_bytes(g: &Gguf, c: &Config, l: usize, ctx: usize) -> anyhow::Result<usize> {
        let p = format!("blk.{l}.");
        let mut n = if c.is_recurrent(l) {
            0
        } else {
            ctx * (c.kv_lora + c.rope_dims + c.idx_dim) * 4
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

    fn load_layer(g: &Gguf, c: &Config, l: usize, gpu: usize, ctx: usize) -> anyhow::Result<Layer> {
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
                cache: zeros(ctx * (c.kv_lora + c.rope_dims))?,
                idx_q_b: Self::dense(g, &p("indexer.attn_q_b.weight"))?,
                idx_k: Self::dense(g, &p("indexer.attn_k.weight"))?,
                idx_k_norm: Self::f32s(g, &p("indexer.k_norm.weight"))?,
                idx_proj: Self::dense(g, &p("indexer.proj.weight"))?,
                idx_cache: zeros(ctx * c.idx_dim)?,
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
        Ok(())
    }

    /// The most tokens the cache holds.
    pub fn context(&self) -> usize {
        self.ctx
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Feeds `tokens` at the next positions and returns the last one's logits.
    pub fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(!tokens.is_empty(), "no tokens");
        anyhow::ensure!(
            self.pos + tokens.len() <= self.ctx,
            "{} tokens past position {} overflow the {}-token context",
            tokens.len(),
            self.pos,
            self.ctx
        );
        for chunk in tokens.chunks(CHUNK) {
            self.chunk(chunk)?;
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
        let c = &self.cfg;
        let t = tokens.len();
        debug_assert!(t <= CHUNK);
        let mut rows = Vec::with_capacity(t * c.embd);
        for &tok in tokens {
            self.g
                .rows("token_embd.weight", tok as usize, 1, &mut rows)?;
        }
        let mut cur = self.layers[0].gpu;
        self.gpus[cur].dev.make_current()?;
        // Safety: `x` holds CHUNK rows of embd.
        unsafe { mem::copy_h_to_d(self.gpus[cur].s.x, rows.as_ptr(), t * c.embd)? };
        let pos = self.pos;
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
        for layer in &self.layers {
            if layer.gpu != cur {
                self.cross(cur, layer.gpu, t)?;
                cur = layer.gpu;
            }
            let Gpu { k, s, .. } = &self.gpus[cur];
            Self::norm_rows(k, &layer.attn_norm, s.x, s.h, 0, eps, 1.0, t)?;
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
                    let (ring_in, ring_out) = if self.parity == 0 {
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
                    idx_q_b,
                    idx_k,
                    idx_k_norm,
                    idx_proj,
                    idx_cache,
                } => {
                    let row_len = c.kv_lora + c.rope_dims;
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
                    let slot = *cache + (pos * row_len * 4) as Ptr;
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
                    // The DSA indexer: the chunk's keys into its cache, and for the
                    // tokens that see more than the top-k, the positions they read.
                    Self::gemv(k, idx_k, s.h, s.ik, t)?;
                    let key = *idx_cache + (pos * c.idx_dim * 4) as Ptr;
                    run(
                        k.idx_key,
                        [t as u32, 1, 1],
                        c.idx_dim as u32,
                        &[[A::P(s.ik), A::P(*idx_k_norm), A::P(key)].as_slice(), &yarn].concat(),
                    )?;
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
                        run(
                            k.idx_score,
                            [last_seen.div_ceil(4).min(1024) as u32, t as u32, 1],
                            128,
                            &[
                                A::P(s.iq),
                                A::P(*idx_cache),
                                A::P(s.iw),
                                A::P(s.score),
                                A::I(pos as i32),
                                A::I(self.ctx as i32),
                                A::I(c.idx_top_k as i32),
                                A::F(1.0 / ((c.idx_dim * c.idx_heads) as f32).sqrt()),
                            ],
                        )?;
                        run(
                            k.topk,
                            [t as u32, 1, 1],
                            1024,
                            &[
                                A::P(s.score),
                                A::I(pos as i32),
                                A::I(self.ctx as i32),
                                A::I(c.idx_top_k as i32),
                                A::P(s.sel),
                            ],
                        )?;
                    }
                    if t >= 16 {
                        // A chunk: the heads share each key row on tensor cores.
                        let grid = [c.heads as u32, t as u32, 1];
                        run(
                            k.mla_absorb,
                            grid,
                            128,
                            &[A::P(s.a), A::P(*wk_b), A::P(s.qa)],
                        )?;
                        run(
                            k.mla_attn_tc,
                            [t as u32, 1, 1],
                            128,
                            &[
                                A::P(s.qa),
                                A::P(*cache),
                                A::P(s.ol),
                                A::I(pos as i32),
                                A::F(c.kq_scale()),
                                A::P(s.sel),
                            ],
                        )?;
                        run(
                            k.mla_out,
                            grid,
                            128,
                            &[A::P(s.ol), A::P(*wv_b), A::P(s.b), A::P(s.c)],
                        )?;
                    } else {
                        run(
                            k.mla,
                            [c.heads as u32, t as u32, 1],
                            128,
                            &[
                                A::P(s.a),
                                A::P(*cache),
                                A::P(*wk_b),
                                A::P(*wv_b),
                                A::P(s.b),
                                A::P(s.c),
                                A::I(pos as i32),
                                A::F(c.kq_scale()),
                                A::P(s.sel),
                            ],
                        )?;
                    }
                    Self::gemv(k, out, s.c, s.a, t)?;
                }
            }
            Self::norm_rows(k, &layer.post_attn_norm, s.a, 0, s.x, eps, 1.0, t)?;
            Self::norm_rows(k, &layer.ffn_norm, s.x, s.h, 0, eps, 1.0, t)?;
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
            Self::norm_rows(k, &layer.post_ffw_norm, s.e, 0, s.x, eps, 1.0, t)?;
        }
        if cur != self.out_gpu {
            self.cross(cur, self.out_gpu, t)?;
        }
        self.pos += t;
        self.parity ^= 1;
        self.last = t - 1;
        Ok(())
    }

    /// The logits of the last token fed.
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
