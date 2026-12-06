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

//! Qwen4's vision tower (the mmproj file, a Qwen3-VL encoder), as llama.cpp's mtmd
//! runs it: an image resized to a multiple of 32 pixels a side, cut into 16-pixel
//! patches, 27 transformer layers over them and a merger that turns each 2 x 2 block
//! of patches into one row of the language model's embeddings.
//!
//! The weights stay in pinned host memory and go up a layer at a time: the GPUs have
//! no room left beside the language model, and a layer's upload takes about a
//! millisecond.

use teeny_cuda::device::mem;
use teeny_cuda::native::{Function, Module};

use super::{A, Ptr, run};
use crate::models::gigachat4::gguf::Gguf;
use crate::models::gigachat4::quants::Kind;

const PATCH: usize = 16;
/// A merged token's side in pixels: 2 x 2 patches.
const TILE: usize = 2 * PATCH;
const WIDTH: usize = 1152;
const HEADS: usize = 16;
const HD: usize = WIDTH / HEADS;
/// The feed-forward width, 4304, padded with zero rows and columns to the GEMM's
/// 64-column tiles: a zero row's GELU is zero, so the down projection is unchanged.
const FF: usize = 4352;
/// Patch rows read both temporal kernels of the same image, side by side.
const PATCH_K: usize = 2 * 3 * PATCH * PATCH;
/// The learned position grid's side.
const POS_SIDE: usize = 48;
/// llama.cpp's limits on an image's merged tokens: 8 to 46 x 46.
const MIN_TOKENS: usize = 8;
const MAX_TOKENS: usize = 46 * 46;

/// An image's size after [`target_size`], in merged tokens a side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
}

impl Grid {
    pub fn tokens(self) -> usize {
        self.nx * self.ny
    }
}

/// transformers' smart_resize as llama.cpp computes it: each side rounded (half to
/// even) to a multiple of 32, then scaled into the token limits keeping the shape.
pub fn target_size(width: usize, height: usize) -> (usize, usize) {
    let f = TILE as f32;
    let (min_pixels, max_pixels) = (
        (MIN_TOKENS * TILE * TILE) as f32,
        (MAX_TOKENS * TILE * TILE) as f32,
    );
    let round = |x: f32| ((x / f).round_ties_even() as usize) * TILE;
    let ceil = |x: f32| ((x / f).ceil() as usize) * TILE;
    let floor = |x: f32| ((x / f).floor() as usize) * TILE;
    let (w, h) = (width as f32, height as f32);
    let mut wb = round(w).max(TILE);
    let mut hb = round(h).max(TILE);
    if (wb * hb) as f32 > max_pixels {
        let beta = (h * w / max_pixels).sqrt();
        hb = floor(h / beta).max(TILE);
        wb = floor(w / beta).max(TILE);
    } else if ((wb * hb) as f32) < min_pixels {
        let beta = (min_pixels / (h * w)).sqrt();
        hb = ceil(h * beta);
        wb = ceil(w * beta);
    }
    (wb, hb)
}

/// The merged token grid an encoded image takes, from its header alone.
pub fn grid(bytes: &[u8]) -> anyhow::Result<Grid> {
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()?
        .into_dimensions()
        .map_err(|e| anyhow::anyhow!("reading the image: {e}"))?;
    anyhow::ensure!(w > 0 && h > 0, "the image is empty");
    let (w, h) = target_size(w as usize, h as usize);
    Ok(Grid {
        nx: w / TILE,
        ny: h / TILE,
    })
}

/// An image ready for the tower: its patch rows in llama.cpp's order (each 2 x 2 block
/// of patches in turn, row by row within it), and each patch's (row, column).
pub struct Patches {
    pub grid: Grid,
    /// [patches][PATCH_K]: the patch's normalised pixels by channel, row and column,
    /// twice.
    rows: Vec<f32>,
    pos: Vec<i32>,
}

impl Patches {
    pub fn count(&self) -> usize {
        self.pos.len() / 2
    }
}

/// Decodes, resizes and cuts an image. The resize is Pillow's bicubic, as llama.cpp
/// computes it (in floating point here, so a pixel may differ by a level).
pub fn preprocess(bytes: &[u8]) -> anyhow::Result<Patches> {
    let img =
        image::load_from_memory(bytes).map_err(|e| anyhow::anyhow!("decoding the image: {e}"))?;
    // RGB, an alpha channel dropped as stb_image does.
    let rgb = img.to_rgb8();
    let (w, h) = target_size(rgb.width() as usize, rgb.height() as usize);
    let rgb = if (w, h) == (rgb.width() as usize, rgb.height() as usize) {
        rgb
    } else {
        image::imageops::resize(
            &rgb,
            w as u32,
            h as u32,
            image::imageops::FilterType::CatmullRom,
        )
    };
    let grid = Grid {
        nx: w / TILE,
        ny: h / TILE,
    };
    let px = |x: usize, y: usize, c: usize| {
        f32::from(rgb.get_pixel(x as u32, y as u32)[c]) / 255.0 * 2.0 - 1.0
    };
    let n = grid.tokens() * 4;
    let mut rows = Vec::with_capacity(n * PATCH_K);
    let mut pos = Vec::with_capacity(2 * n);
    for ty in 0..grid.ny {
        for tx in 0..grid.nx {
            for dy in 0..2 {
                for dx in 0..2 {
                    let (py, pxi) = (2 * ty + dy, 2 * tx + dx);
                    let start = rows.len();
                    for c in 0..3 {
                        for ky in 0..PATCH {
                            for kx in 0..PATCH {
                                rows.push(px(pxi * PATCH + kx, py * PATCH + ky, c));
                            }
                        }
                    }
                    rows.extend_from_within(start..);
                    pos.extend_from_slice(&[py as i32, pxi as i32]);
                }
            }
        }
    }
    Ok(Patches { grid, rows, pos })
}

/// A tensor's place in the pinned weights, in bf16 elements.
#[derive(Clone, Copy)]
struct Span {
    at: usize,
    len: usize,
}

/// One layer's weights: bf16 matrices in the pinned buffer (one upload), f32 norms
/// and biases resident on the GPU.
struct Layer {
    weights: Span,
    qkv: usize,
    out: usize,
    up: usize,
    down: usize,
    ln1: (Ptr, Ptr),
    ln2: (Ptr, Ptr),
    qkv_b: Ptr,
    out_b: Ptr,
    up_b: Ptr,
    down_b: Ptr,
}

struct Kernels {
    _gemm_m: Module,
    _m: Module,
    gemm: Function,
    layernorm: Function,
    rope: Function,
    /// The attention kernel and the queries each block takes.
    attn: (Function, usize),
}

/// The tower, on one GPU.
pub(super) struct Vision {
    k: Kernels,
    /// Host bf16 weights: each layer's matrices, then the merger's. Pinned, unless
    /// pinning failed (with little free RAM the driver refuses large pinned buffers):
    /// then in `pageable`, and each upload waits for its copy.
    host: *mut u16,
    host_len: usize,
    pageable: Option<Vec<u16>>,
    layers: Vec<Layer>,
    merger: Span,
    mm0_b: Ptr,
    mm2_b: Ptr,
    /// [WIDTH][PATCH_K] bf16, resident.
    patch_w: Ptr,
    patch_b: Vec<f32>,
    post_ln: (Ptr, Ptr),
    /// [POS_SIDE * POS_SIDE][WIDTH], on the host: resized for each image there.
    pos_embd: Vec<f32>,
    eps: f32,
    /// The merger's output width: the language model's embedding.
    pub out_width: usize,
    /// The largest upload (the merger's matrices), in bf16 elements.
    stage_len: usize,
}

// Safety: the pinned buffer is owned, and only the engine's thread touches it.
unsafe impl Send for Vision {}

impl Drop for Vision {
    fn drop(&mut self) {
        if self.pageable.is_none() {
            // Safety: `host` came from alloc_host; the GPU's context is current while
            // the engine drops (see Gpu's drop), and nothing reads it any more.
            let _ = unsafe { mem::free_host(self.host) };
        }
    }
}

fn bf16_rows(
    g: &Gguf,
    name: &str,
    rows: usize,
    cols: usize,
    pad_rows: usize,
    pad_cols: usize,
) -> anyhow::Result<Vec<u16>> {
    let info = g.info(name)?;
    anyhow::ensure!(
        info.kind == Kind::BF16 && info.ne == [cols, rows],
        "{name}: expected a bf16 [{cols}, {rows}] tensor, found {:?} {:?}",
        info.kind,
        info.ne
    );
    let raw = g.raw(name)?;
    let mut out = vec![0u16; pad_rows * pad_cols];
    for r in 0..rows {
        for c in 0..cols {
            let i = 2 * (r * cols + c);
            out[r * pad_cols + c] = u16::from_le_bytes([raw[i], raw[i + 1]]);
        }
    }
    Ok(out)
}

fn f32s_padded(g: &Gguf, name: &str, len: usize) -> anyhow::Result<Ptr> {
    let mut v = g.f32(name)?;
    anyhow::ensure!(v.len() <= len, "{name} has {} values", v.len());
    v.resize(len, 0.0);
    super::upload(&v)
}

impl Vision {
    /// Loads the mmproj file's tower onto the current GPU and pinned memory.
    pub fn load(g: &Gguf) -> anyhow::Result<Self> {
        anyhow::ensure!(
            g.str("clip.projector_type")? == "qwen3vl_merger"
                && g.usize("clip.vision.embedding_length")? == WIDTH
                && g.usize("clip.vision.attention.head_count")? == HEADS
                && g.usize("clip.vision.patch_size")? == PATCH
                && g.usize("clip.vision.spatial_merge_size")? == 2
                && g.usize("clip.vision.feed_forward_length")? <= FF,
            "the vision kernels are built for Qwen4's Qwen3-VL tower"
        );
        anyhow::ensure!(
            !g.bools("clip.vision.is_deepstack_layers")
                .unwrap_or_default()
                .iter()
                .any(|&d| d),
            "deepstack layers are not supported"
        );
        let blocks = g.usize("clip.vision.block_count")?;
        let ff = g.usize("clip.vision.feed_forward_length")?;
        let eps = g.float("clip.vision.attention.layer_norm_epsilon")? as f32;
        let out_width = g.info("mm.2.bias")?.ne[0];
        let gemm_m = Module::load("vision_gemm")?;
        let m = Module::load("qwen4_vision")?;
        let k = Kernels {
            gemm: gemm_m.function("vision_gemm_native")?,
            layernorm: m.function("qwen4v_layernorm")?,
            rope: m.function("qwen4v_rope")?,
            // TEENY_QWEN4_VISION_ATTN=simple keeps the f32 CUDA-core kernel, to compare against.
            attn: if std::env::var("TEENY_QWEN4_VISION_ATTN").as_deref() == Ok("simple") {
                (m.function("qwen4v_attn")?, 32)
            } else {
                (m.function("qwen4v_attn_tc")?, 64)
            },
            _gemm_m: gemm_m,
            _m: m,
        };
        let mut host_vec: Vec<u16> = Vec::new();
        let mut put = |v: Vec<u16>| -> usize {
            let at = host_vec.len();
            host_vec.extend_from_slice(&v);
            at
        };
        let mut layers = Vec::with_capacity(blocks);
        for l in 0..blocks {
            let p = |n: &str| format!("v.blk.{l}.{n}");
            let start = put(Vec::new());
            let qkv = put(bf16_rows(
                g,
                &p("attn_qkv.weight"),
                3 * WIDTH,
                WIDTH,
                3 * WIDTH,
                WIDTH,
            )?);
            let out = put(bf16_rows(
                g,
                &p("attn_out.weight"),
                WIDTH,
                WIDTH,
                WIDTH,
                WIDTH,
            )?);
            let up = put(bf16_rows(g, &p("ffn_up.weight"), ff, WIDTH, FF, WIDTH)?);
            let down = put(bf16_rows(g, &p("ffn_down.weight"), WIDTH, ff, WIDTH, FF)?);
            let end = put(Vec::new());
            layers.push(Layer {
                weights: Span {
                    at: start,
                    len: end - start,
                },
                qkv: qkv - start,
                out: out - start,
                up: up - start,
                down: down - start,
                ln1: (
                    f32s_padded(g, &p("ln1.weight"), WIDTH)?,
                    f32s_padded(g, &p("ln1.bias"), WIDTH)?,
                ),
                ln2: (
                    f32s_padded(g, &p("ln2.weight"), WIDTH)?,
                    f32s_padded(g, &p("ln2.bias"), WIDTH)?,
                ),
                qkv_b: f32s_padded(g, &p("attn_qkv.bias"), 3 * WIDTH)?,
                out_b: f32s_padded(g, &p("attn_out.bias"), WIDTH)?,
                up_b: f32s_padded(g, &p("ffn_up.bias"), FF)?,
                down_b: f32s_padded(g, &p("ffn_down.bias"), WIDTH)?,
            });
        }
        let merged = 4 * WIDTH;
        let start = put(Vec::new());
        put(bf16_rows(g, "mm.0.weight", merged, merged, merged, merged)?);
        put(bf16_rows(
            g,
            "mm.2.weight",
            out_width,
            merged,
            out_width,
            merged,
        )?);
        let merger = Span {
            at: start,
            len: host_vec.len() - start,
        };
        // The two temporal kernels side by side: each row reads the patch twice.
        let w0 = g.f32("v.patch_embd.weight")?;
        let w1 = g.f32("v.patch_embd.weight.1")?;
        let half = PATCH_K / 2;
        anyhow::ensure!(
            w0.len() == WIDTH * half && w1.len() == w0.len(),
            "patch kernels' shape"
        );
        let mut pw = Vec::with_capacity(WIDTH * PATCH_K);
        for n in 0..WIDTH {
            for w in [&w0, &w1] {
                // The checkpoint's bf16 values, widened to f32 in the file: exact.
                pw.extend(
                    w[n * half..(n + 1) * half]
                        .iter()
                        .map(|v| (v.to_bits() >> 16) as u16),
                );
            }
        }
        let pos_embd = g.f32("v.position_embd.weight")?;
        anyhow::ensure!(
            pos_embd.len() == POS_SIDE * POS_SIDE * WIDTH,
            "position grid's shape"
        );
        let stage_len = layers
            .iter()
            .map(|l| l.weights.len)
            .chain([merger.len])
            .max()
            .unwrap_or(0);
        let host_len = host_vec.len();
        let (host, pageable) = match mem::alloc_host::<u16>(host_len) {
            Ok(host) => {
                // Safety: `host` holds host_len elements.
                unsafe { std::ptr::copy_nonoverlapping(host_vec.as_ptr(), host, host_len) };
                (host, None)
            }
            Err(e) => {
                eprintln!("the vision weights stay in pageable memory: pinning them failed: {e:#}");
                let mut v = host_vec;
                (v.as_mut_ptr(), Some(v))
            }
        };
        Ok(Self {
            k,
            host,
            host_len,
            pageable,
            layers,
            merger,
            mm0_b: f32s_padded(g, "mm.0.bias", merged)?,
            mm2_b: f32s_padded(g, "mm.2.bias", out_width)?,
            patch_w: super::upload(&pw)?,
            patch_b: g.f32("v.patch_embd.bias")?,
            post_ln: (
                f32s_padded(g, "v.post_ln.weight", WIDTH)?,
                f32s_padded(g, "v.post_ln.bias", WIDTH)?,
            ),
            pos_embd,
            eps,
            out_width,
            stage_len,
        })
    }

    /// The learned position embeddings resized (bilinear, corners aligned) to the
    /// patch grid, in the patch rows' order, plus the patch bias.
    fn additive(&self, p: &Patches) -> Vec<f32> {
        let (w, h) = (2 * p.grid.nx, 2 * p.grid.ny);
        let scale = |dst: usize| {
            if dst > 1 {
                (dst - 1) as f32 / (POS_SIDE - 1) as f32
            } else {
                dst as f32 / POS_SIDE as f32
            }
        };
        let (sx, sy) = (scale(w), scale(h));
        let taps = |i: usize, s: f32| {
            let f = i as f32 / s;
            let i0 = (f.floor() as usize).min(POS_SIDE - 1);
            let i1 = (i0 + 1).min(POS_SIDE - 1);
            (i0, i1, (f - i0 as f32).clamp(0.0, 1.0))
        };
        let mut out = Vec::with_capacity(p.count() * WIDTH);
        for pp in p.pos.chunks_exact(2) {
            let (y0, y1, dy) = taps(pp[0] as usize, sy);
            let (x0, x1, dx) = taps(pp[1] as usize, sx);
            let row = |y: usize, x: usize| &self.pos_embd[(y * POS_SIDE + x) * WIDTH..][..WIDTH];
            let (a, b, c, d) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
            for i in 0..WIDTH {
                let v = a[i] * (1.0 - dx) * (1.0 - dy)
                    + b[i] * dx * (1.0 - dy)
                    + c[i] * (1.0 - dx) * dy
                    + d[i] * dx * dy;
                out.push(v + self.patch_b[i]);
            }
        }
        out
    }

    /// y[m, n] = r[m, n] + act(x[m, :] . w[n, :] + bias[n]) on the current GPU.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        x: Ptr,
        w: Ptr,
        bias: Ptr,
        r: Ptr,
        y: Ptr,
        m: usize,
        n: usize,
        k: usize,
        gelu: bool,
    ) -> anyhow::Result<()> {
        run(
            self.k.gemm,
            [(n / 64) as u32, m.div_ceil(64) as u32, 1],
            128,
            &[
                A::P(x),
                A::P(w),
                A::P(bias),
                A::P(r),
                A::P(0),
                A::P(y),
                A::I(m as i32),
                A::I(n as i32),
                A::I(k as i32),
                A::I(k as i32),
                A::I(n as i32),
                A::I(n as i32),
                A::I(if gelu { 2 } else { 0 }),
                A::P(0),
                A::P(0),
            ],
        )
    }

    fn layernorm(&self, x: Ptr, w: (Ptr, Ptr), y: Ptr, rows: usize) -> anyhow::Result<()> {
        run(
            self.k.layernorm,
            [rows as u32, 1, 1],
            256,
            &[
                A::P(x),
                A::P(w.0),
                A::P(w.1),
                A::P(y),
                A::I(WIDTH as i32),
                A::F(self.eps),
            ],
        )
    }

    /// Queues `span`'s weights into `dst` on the current stream.
    fn stage(&self, span: Span, dst: Ptr) -> anyhow::Result<()> {
        anyhow::ensure!(
            span.at + span.len <= self.host_len,
            "a span past the weights"
        );
        // Safety: the span lies in the pinned buffer and `dst` holds stage_len elements.
        unsafe { mem::copy_h_to_d_queued(dst, self.host.add(span.at), span.len) }
    }

    /// The image's rows of the language model's embeddings, [tokens][out_width], on
    /// the current GPU (its stream current).
    pub fn encode(&self, p: &Patches) -> anyhow::Result<Vec<f32>> {
        let t = p.count();
        let mut bufs = Bufs::default();
        let words = |n: usize| (t * n * 4).max(4);
        let x = bufs.alloc(words(WIDTH))?;
        let h = bufs.alloc(words(WIDTH))?;
        let qkv = bufs.alloc(words(3 * WIDTH))?;
        let u = bufs.alloc(words(FF.max(PATCH_K)))?;
        let wts = bufs.alloc(self.stage_len * 2)?;
        let pos = bufs.alloc(t * 2 * 4)?;
        let add = self.additive(p);
        // Safety: each buffer holds what is copied into it, and the host vectors live
        // until the synchronize below.
        unsafe {
            mem::copy_h_to_d(u, p.rows.as_ptr(), p.rows.len())?;
            mem::copy_h_to_d(qkv, add.as_ptr(), add.len())?;
            mem::copy_h_to_d(pos, p.pos.as_ptr(), p.pos.len())?;
        }
        self.linear(u, self.patch_w, 0, qkv, x, t, WIDTH, PATCH_K, false)?;
        let scale = 1.0 / (HD as f32).sqrt();
        let bf = |off: usize| wts + (off * 2) as Ptr;
        for l in &self.layers {
            self.stage(l.weights, wts)?;
            self.layernorm(x, l.ln1, h, t)?;
            self.linear(h, bf(l.qkv), l.qkv_b, 0, qkv, t, 3 * WIDTH, WIDTH, false)?;
            run(
                self.k.rope,
                [t as u32, HEADS as u32, 1],
                (HD / 2) as u32,
                &[A::P(qkv), A::P(pos), A::F(10_000.0)],
            )?;
            run(
                self.k.attn.0,
                [t.div_ceil(self.k.attn.1) as u32, HEADS as u32, 1],
                128,
                &[A::P(qkv), A::P(h), A::I(t as i32), A::F(scale)],
            )?;
            self.linear(h, bf(l.out), l.out_b, x, x, t, WIDTH, WIDTH, false)?;
            self.layernorm(x, l.ln2, h, t)?;
            self.linear(h, bf(l.up), l.up_b, 0, u, t, FF, WIDTH, true)?;
            self.linear(u, bf(l.down), l.down_b, x, x, t, WIDTH, FF, false)?;
        }
        self.layernorm(x, self.post_ln, h, t)?;
        self.stage(self.merger, wts)?;
        let (rows, merged) = (t / 4, 4 * WIDTH);
        self.linear(h, wts, self.mm0_b, 0, qkv, rows, merged, merged, true)?;
        let w2 = wts + (merged * merged * 2) as Ptr;
        self.linear(
            qkv,
            w2,
            self.mm2_b,
            0,
            h,
            rows,
            self.out_width,
            merged,
            false,
        )?;
        let mut out = vec![0f32; rows * self.out_width];
        teeny_cuda::device::synchronize()?;
        // Safety: h holds rows * out_width floats, written by the work just waited for.
        unsafe { mem::copy_d_to_h(out.as_mut_ptr(), h, out.len())? };
        Ok(out)
    }
}

/// Buffers for one encode, freed when it ends.
#[derive(Default)]
struct Bufs(Vec<Ptr>);

impl Bufs {
    fn alloc(&mut self, bytes: usize) -> anyhow::Result<Ptr> {
        let p = mem::alloc(bytes)?;
        self.0.push(p);
        Ok(p)
    }
}

impl Drop for Bufs {
    fn drop(&mut self) {
        // The work reading them is done: encode synchronizes before returning, and on
        // an error the context synchronizes here first.
        let _ = teeny_cuda::device::synchronize();
        for &p in &self.0 {
            let _ = mem::free(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_smart_resize() {
        // Already a multiple of 32 and within the limits: kept.
        assert_eq!(target_size(768, 512), (768, 512));
        // Rounded half to even per side: 784 / 32 = 24.5 -> 24.
        assert_eq!(target_size(784, 800), (768, 800));
        // Too many pixels: scaled down to the limit, floored.
        let (w, h) = target_size(4000, 3000);
        assert!(w * h <= MAX_TOKENS * TILE * TILE && w % TILE == 0 && h % TILE == 0);
        // Too few: scaled up.
        let (w, h) = target_size(20, 20);
        assert!(w * h >= MIN_TOKENS * TILE * TILE);
    }
}
