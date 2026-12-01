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

//! Inkling-2's vision tower: an image to one embedding per image token, which takes the
//! place of the prompt's `<|unused_200054|>` placeholders after the text embedding's
//! norm (transformers' `Inkling2VisionModel` and `Inkling2Model.forward`).
//!
//! **Preprocessing** (`Inkling2ImageProcessor`) does not resize. An image with alpha is
//! composited onto an 8-pixel checkerboard of 204 and 153, padded with -1 (on the
//! 0-255 scale) to a multiple of 40 pixels, scaled to `[-1, 1]` and cut into 40x40
//! tiles, one an image token in raster order, each four 20x20 patches.
//!
//! **The tower** is a ViT of 23 pre-norm layers, 1024 wide with 16 heads of 64: patch
//! embedding (no bias) plus a learned 32x32 position table resampled bilinearly to
//! the patch grid, a class token in front, a pre-LayerNorm, then in each layer
//! LayerNorm, attention with a 2-D rotary embedding on the queries and keys, a residual
//! scaled per channel (`ls_1`), LayerNorm, a GELU MLP and another scaled residual. The
//! merger concatenates each token's four patches (dropping the class token) and maps
//! the 4096 values through a GELU MLP to the language model's 2304.
//!
//! It runs on teeny-cuda's `vision_*` kernels, a launch at a time: an image is encoded
//! once, as its prompt is read, so a graph would buy nothing.

use std::path::Path;

use anyhow::Context as _;

use teeny_core::device::Device as _;
use teeny_core::device::buffer::Buffer as _;
use teeny_core::device::program::ArgVisitor;
use teeny_test::model::{PackedArgs, PackedKernel, runtime};

use super::weights::Checkpoint;

/// The tower's shape: `config.json`'s `vision_config` for Inkling-2-Mini, and the
/// processor's tile.
#[derive(Clone, Copy, Debug)]
pub struct VisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub patch: usize,
    pub merge: usize,
    pub grid: usize,
    pub projection: usize,
    pub text_hidden: usize,
    pub eps: f32,
    pub rope_theta: f32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            hidden: 1024,
            layers: 23,
            heads: 16,
            patch: 20,
            merge: 2,
            grid: 32,
            projection: 4096,
            text_hidden: 2304,
            eps: 1e-5,
            rope_theta: 10000.0,
        }
    }
}

impl VisionConfig {
    /// Pixels on a side of an image token's tile.
    pub fn tile(&self) -> usize {
        self.patch * self.merge
    }

    /// Values a patch's pixels flatten to: 20 x 20 x RGB.
    pub fn patch_values(&self) -> usize {
        self.patch * self.patch * 3
    }

    /// [`Self::patch_values`] rounded up to the GEMM's 32-element steps, zero-padded.
    pub fn patch_width(&self) -> usize {
        self.patch_values().div_ceil(32) * 32
    }
}

/// An image cut into the tower's input: `rows` x `cols` image tokens.
pub struct Patches {
    pub rows: usize,
    pub cols: usize,
    /// `[1 + patches, patch_width]`: a zero row for the class token, then each token's
    /// four patches (in 2x2 block order), each row its pixels (row, column, channel).
    pub values: Vec<f32>,
}

impl Patches {
    /// Image tokens: one a 40x40 tile.
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }
}

/// Decodes `bytes` (PNG, JPEG, WebP, GIF or BMP) and cuts it as
/// `Inkling2ImageProcessor` does.
pub fn preprocess(bytes: &[u8], cfg: &VisionConfig) -> anyhow::Result<Patches> {
    preprocess_within(bytes, cfg, usize::MAX)
}

/// [`preprocess`], first scaling an image of more than `max_tokens` image tokens down,
/// keeping its shape, until it has no more. The reference never resizes; this bounds
/// what one image costs the context and the vision tower's memory, as other models'
/// APIs do (a 4K screenshot is 5184 tokens at full size).
pub fn preprocess_within(bytes: &[u8], cfg: &VisionConfig, max_tokens: usize) -> anyhow::Result<Patches> {
    let mut img = image::load_from_memory(bytes).map_err(|e| anyhow::anyhow!("decoding the image: {e}"))?;
    let tile = cfg.tile() as f64;
    let tokens = |w: u32, h: u32| (f64::from(w) / tile).ceil() * (f64::from(h) / tile).ceil();
    if tokens(img.width(), img.height()) > max_tokens as f64 {
        let mut scale = (max_tokens as f64 / tokens(img.width(), img.height())).sqrt();
        let (mut w, mut h);
        loop {
            w = ((f64::from(img.width()) * scale).floor() as u32).max(1);
            h = ((f64::from(img.height()) * scale).floor() as u32).max(1);
            if tokens(w, h) <= max_tokens as f64 {
                break;
            }
            scale *= 0.98;
        }
        img = img.resize_exact(w, h, image::imageops::FilterType::Triangle);
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    anyhow::ensure!(w > 0 && h > 0, "the image is empty");
    // RGB on the 0-255 scale, alpha composited onto the processor's checkerboard.
    let rgb: Vec<f32> = if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let mut out = Vec::with_capacity(w * h * 3);
        for (y, row) in rgba.rows().enumerate() {
            for (x, p) in row.enumerate() {
                let bg: i32 = if ((y / 8) + (x / 8)) % 2 == 0 { 204 } else { 153 };
                let a = i32::from(p[3]);
                for c in 0..3 {
                    out.push(((i32::from(p[c]) * a + bg * (255 - a) + 127) / 255) as f32);
                }
            }
        }
        out
    } else {
        img.to_rgb8().into_raw().into_iter().map(f32::from).collect()
    };
    Ok(cut(&rgb, w, h, cfg))
}

/// [`preprocess`] from RGB already decoded: `rgb` is `[h, w, 3]` on the 0-255 scale.
pub fn cut(rgb: &[f32], w: usize, h: usize, cfg: &VisionConfig) -> Patches {
    let tile = cfg.tile();
    let (rows, cols) = (h.div_ceil(tile), w.div_ceil(tile));
    let (patch, merge, width) = (cfg.patch, cfg.merge, cfg.patch_width());
    // Padding is -1 on the 0-255 scale, scaled and normalised like the pixels.
    let norm = |v: f32| (v * (1.0 / 255.0) - 0.5) / 0.5;
    let pad = norm(-1.0);
    let patches = rows * cols * merge * merge;
    let mut values = vec![0.0f32; (1 + patches) * width];
    let mut r = 1;
    for tr in 0..rows {
        for tc in 0..cols {
            for ir in 0..merge {
                for ic in 0..merge {
                    let row = &mut values[r * width..(r + 1) * width];
                    for pr in 0..patch {
                        let y = tr * tile + ir * patch + pr;
                        for pc in 0..patch {
                            let x = tc * tile + ic * patch + pc;
                            for c in 0..3 {
                                row[(pr * patch + pc) * 3 + c] =
                                    if y < h && x < w { norm(rgb[(y * w + x) * 3 + c]) } else { pad };
                            }
                        }
                    }
                    r += 1;
                }
            }
        }
    }
    Patches { rows, cols, values }
}

/// Each row's (patch row, patch column), as the reference's block order lays them
/// out: tokens in raster order, each token's 2x2 patches in raster order within it.
/// The class token has none and is not included.
fn patch_positions(rows: usize, cols: usize, merge: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(rows * cols * merge * merge);
    for tr in 0..rows {
        for tc in 0..cols {
            for ir in 0..merge {
                for ic in 0..merge {
                    out.push((tr * merge + ir, tc * merge + ic));
                }
            }
        }
    }
    out
}

/// One axis of the bilinear resampling of a `side`-long table to `size` positions
/// (`align_corners=False`, edges clamped): the two taps and their weights for `index`.
fn axis_taps(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let src = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let floor = src.floor();
    let f = src - floor;
    let tap = |o: f32| ((floor + o).max(0.0) as usize).min(side - 1);
    [(tap(0.0), (1.0 - f).max(0.0)), (tap(1.0), f.max(0.0))]
}

/// The tower on a device: its weights there, and the programs that run it. Every call
/// takes the device it was loaded on, which the tower does not hold so that a model's
/// engine can lend it its own.
pub struct VisionTower<'d> {
    cfg: VisionConfig,
    gemm: runtime::Program<'static, PackedKernel>,
    layernorm: runtime::Program<'static, PackedKernel>,
    rope: runtime::Program<'static, PackedKernel>,
    attention: runtime::Program<'static, PackedKernel>,
    /// Kept on the host: the position table and the class token, which preprocessing
    /// combines per image.
    pos_table: Vec<f32>,
    cls: Vec<f32>,
    patch_w: Bf16<'d>,
    pre_ln: (F32<'d>, F32<'d>),
    /// The encoder layers' weights, a layer's in one array laid out as
    /// [`LayerLayout`]: on the device when it has room, else in host memory.
    layers: LayerWeights<'d>,
    layout: LayerLayout,
    proj_in: Bf16<'d>,
    proj_out: Bf16<'d>,
    /// Every buffer an image needs, made once for the largest image allowed: a model's
    /// layers leave the second GPU little room, and what they take while serving left
    /// none for an image's buffers made on demand.
    ws: Workspace<'d>,
}

/// Rows of the MLP's hidden state held at once: the layer's MLP runs a chunk at a time.
const MLP_ROWS: usize = 1024;

/// [`VisionTower`]'s buffers, for up to `rows` rows (an image's patches and its class
/// token). Some hold two things at different times: the patch values and the merger's
/// hidden state go in `qkv`, the position embeddings in `attn`, the output in `normed`.
struct Workspace<'d> {
    rows: usize,
    h: F32<'d>,
    normed: F32<'d>,
    attn: F32<'d>,
    qkv: F32<'d>,
    mlp: F32<'d>,
    cos: F32<'d>,
    sin: F32<'d>,
}

type F32<'d> = runtime::Buffer<'d, f32>;

/// bf16 weights, two to an f32 word, as the GEMM reads them.
struct Bf16<'d> {
    buf: F32<'d>,
    rows: usize,
    cols: usize,
}

/// The encoder layers' arrays, back to back, in page-locked host memory on CUDA: a
/// copy from it runs at the bus's speed, where one from ordinary memory took 0.35 s an
/// image to stage.
/// Where the encoder layers' 0.55 GB of weights live.
enum LayerWeights<'d> {
    /// All of them on the device, read in place.
    Device(F32<'d>),
    /// In pinned host memory, each layer copied into `slot` just before it runs: for
    /// a device that cannot spare the memory, at 50-90 ms of copying an image (more
    /// behind a narrow PCIe link).
    Host { layers: HostLayers, slot: F32<'d> },
}

/// Device memory the vision tower leaves free when it keeps its layers on the
/// device: what the language model's prompts still allocate.
const RESIDENT_SPARE_BYTES: usize = 512 << 20;

struct HostLayers {
    ptr: *mut f32,
    words: usize,
    count: usize,
}

impl HostLayers {
    fn new(words: usize, count: usize) -> anyhow::Result<Self> {
        #[cfg(feature = "cuda")]
        let ptr = teeny_cuda::device::mem::alloc_host::<f32>(words * count)
            .with_context(|| format!("pinning {} MB of host memory for the layers", words * count * 4 >> 20))?;
        #[cfg(not(feature = "cuda"))]
        let ptr = Box::leak(vec![0.0f32; words * count].into_boxed_slice()).as_mut_ptr();
        Ok(Self { ptr, words, count })
    }

    fn layer(&self, i: usize) -> &[f32] {
        assert!(i < self.count);
        // Safety: inside the allocation of `words * count`, which lives as long as self.
        unsafe { std::slice::from_raw_parts(self.ptr.add(i * self.words), self.words) }
    }

    fn layer_mut(&mut self, i: usize) -> &mut [f32] {
        assert!(i < self.count);
        // Safety: as `layer`, and `&mut self` makes it the only view.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(i * self.words), self.words) }
    }
}

impl Drop for HostLayers {
    fn drop(&mut self) {
        // Safety: allocated by `new` and freed once, here.
        #[cfg(feature = "cuda")]
        unsafe {
            let _ = teeny_cuda::device::mem::free_host(self.ptr);
        }
        #[cfg(not(feature = "cuda"))]
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.words * self.count)));
        }
    }
}

/// Where each of a layer's parameters sits in its one array, in f32 words: the
/// matrices bf16 two to a word, the vectors f32, each part starting on a 16-byte
/// boundary for the GEMM's loads.
#[derive(Clone, Copy, Debug, Default)]
struct LayerLayout {
    ln1_w: usize,
    ln1_b: usize,
    qkv: usize,
    qkv_bias: usize,
    out: usize,
    out_bias: usize,
    ls1: usize,
    ln2_w: usize,
    ln2_b: usize,
    fc1: usize,
    fc1_bias: usize,
    fc2: usize,
    fc2_bias: usize,
    ls2: usize,
    words: usize,
}

impl LayerLayout {
    fn new(d: usize) -> Self {
        let mut at = 0;
        let mut take = |words: usize| {
            let here = at;
            at += words.div_ceil(4) * 4;
            here
        };
        let mut l = LayerLayout {
            ln1_w: take(d),
            ln1_b: take(d),
            qkv: take(3 * d * d / 2),
            qkv_bias: take(3 * d),
            out: take(d * d / 2),
            out_bias: take(d),
            ls1: take(d),
            ln2_w: take(d),
            ln2_b: take(d),
            fc1: take(4 * d * d / 2),
            fc1_bias: take(4 * d),
            fc2: take(4 * d * d / 2),
            fc2_bias: take(d),
            ls2: take(d),
            words: 0,
        };
        l.words = at;
        l
    }
}

/// bf16 values (exact in f32) back to bf16, two to a word, rows padded to `cols`.
fn pack_bf16(v: &[f32], rows: usize, src_cols: usize, cols: usize) -> Vec<f32> {
    let mut words = vec![0.0f32; rows * cols / 2];
    for r in 0..rows {
        for c in (0..cols).step_by(2) {
            let at = |c: usize| if c < src_cols { v[r * src_cols + c].to_bits() >> 16 } else { 0 };
            words[(r * cols + c) / 2] = f32::from_bits(at(c) | (at(c + 1) << 16));
        }
    }
    words
}

/// `model.visual.<name>`, widened to f32.
fn read(ck: &mut Checkpoint, name: &str) -> anyhow::Result<Vec<f32>> {
    Ok(ck.tensor(&format!("model.visual.{name}"))?.0)
}

fn ptr(buf: &F32<'_>) -> *mut core::ffi::c_void {
    buf.as_device_ptr().cast()
}

impl<'d> VisionTower<'d> {
    /// Loads the `model.visual.*` tensors of the checkpoint at `dir` onto `device`, and
    /// makes the buffers for images of up to `max_tokens` image tokens.
    pub fn load(
        device: &runtime::Device<'d>,
        dir: &Path,
        cfg: VisionConfig,
        max_tokens: usize,
    ) -> anyhow::Result<Self> {
        runtime::make_current(device)?;
        let mut ck = Checkpoint::open(dir)?;
        let upload = |v: &[f32]| -> anyhow::Result<F32<'d>> {
            let mut b = device.buffer::<f32>(v.len().max(1)).context("allocating a weight")?;
            b.to_device(v).context("uploading a weight")?;
            Ok(b)
        };
        let bf16 = |v: &[f32], rows: usize, src_cols: usize, cols: usize| -> anyhow::Result<Bf16<'d>> {
            Ok(Bf16 { buf: upload(&pack_bf16(v, rows, src_cols, cols))?, rows, cols })
        };
        let d = cfg.hidden;
        let pos_table = read(&mut ck, "backbone.embeddings.position_embedding")?;
        let class = read(&mut ck, "backbone.embeddings.class_embedding")?;
        let cls_pos = read(&mut ck, "backbone.embeddings.cls_position_embedding")?;
        let cls: Vec<f32> = class.iter().zip(&cls_pos).map(|(a, b)| a + b).collect();
        let pw = read(&mut ck, "backbone.embeddings.patch_embedding.weight")?;
        let patch_w = bf16(&pw, d, cfg.patch_values(), cfg.patch_width())?;
        let pre_ln = (upload(&read(&mut ck, "backbone.ln_pre.weight")?)?, upload(&read(&mut ck, "backbone.ln_pre.bias")?)?);
        let layout = LayerLayout::new(d);
        let mut all = vec![0f32; layout.words * cfg.layers];
        for l in 0..cfg.layers {
            let p = format!("backbone.layers.{l}");
            let mut t = |n: &str| read(&mut ck, &format!("{p}.{n}"));
            let w = &mut all[l * layout.words..(l + 1) * layout.words];
            let mut put = |at: usize, v: &[f32]| w[at..at + v.len()].copy_from_slice(v);
            put(layout.ln1_w, &t("ln_1.weight")?);
            put(layout.ln1_b, &t("ln_1.bias")?);
            // q, k and v as one [3D, D] projection, so a layer reads its input once.
            let mut qkv = Vec::with_capacity(3 * d * d);
            let mut qkv_bias = Vec::with_capacity(3 * d);
            for which in ["q", "k", "v"] {
                qkv.extend(t(&format!("self_attn.{which}_proj.weight"))?);
                qkv_bias.extend(t(&format!("self_attn.{which}_proj.bias"))?);
            }
            put(layout.qkv, &pack_bf16(&qkv, 3 * d, d, d));
            put(layout.qkv_bias, &qkv_bias);
            put(layout.out, &pack_bf16(&t("self_attn.out_proj.weight")?, d, d, d));
            put(layout.out_bias, &t("self_attn.out_proj.bias")?);
            put(layout.ls1, &t("ls_1.gamma")?);
            put(layout.ln2_w, &t("ln_2.weight")?);
            put(layout.ln2_b, &t("ln_2.bias")?);
            put(layout.fc1, &pack_bf16(&t("mlp.c_fc.weight")?, 4 * d, d, d));
            put(layout.fc1_bias, &t("mlp.c_fc.bias")?);
            put(layout.fc2, &pack_bf16(&t("mlp.c_proj.weight")?, d, 4 * d, 4 * d));
            put(layout.fc2_bias, &t("mlp.c_proj.bias")?);
            put(layout.ls2, &t("ls_2.gamma")?);
        }
        let bytes = all.len() * 4;
        let room = runtime::memory().is_some_and(|(free, _)| free as usize >= bytes + RESIDENT_SPARE_BYTES);
        let layers = if room {
            LayerWeights::Device(upload(&all).context("keeping the layers on the device")?)
        } else {
            let mut layers = HostLayers::new(layout.words, cfg.layers)?;
            for l in 0..cfg.layers {
                layers.layer_mut(l).copy_from_slice(&all[l * layout.words..(l + 1) * layout.words]);
            }
            let slot = device.buffer::<f32>(layout.words).context("allocating the layer slot")?;
            LayerWeights::Host { layers, slot }
        };
        drop(all);
        let merged = cfg.merge * cfg.merge * d;
        let proj_in = bf16(&read(&mut ck, "proj_in.weight")?, cfg.projection, merged, merged)?;
        let proj_out = bf16(&read(&mut ck, "proj_out.weight")?, cfg.text_hidden, cfg.projection, cfg.projection)?;
        let program = |name: &str| -> anyhow::Result<runtime::Program<'static, PackedKernel>> {
            #[cfg(feature = "cuda")]
            {
                let path = teeny_cuda::native::kernel(name)?;
                runtime::load_program::<PackedKernel>(&path.to_string_lossy())
                    .with_context(|| format!("loading the {name} kernel"))
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("the vision tower's kernels ({name}) are CUDA's; this build has no CUDA")
            }
        };
        let rows = 1 + max_tokens * cfg.merge * cfg.merge;
        let d = cfg.hidden;
        let alloc = |n: usize| -> anyhow::Result<F32<'d>> {
            device.buffer::<f32>(n.max(1)).with_context(|| format!("allocating {} MB of workspace", n * 4 >> 20))
        };
        // `qkv` also holds the patch values and the merger's hidden state; `normed` the
        // output.
        anyhow::ensure!(cfg.patch_width() <= 3 * d && cfg.text_hidden <= cfg.merge * cfg.merge * d);
        let ws = Workspace {
            rows,
            h: alloc(rows * d)?,
            normed: alloc(rows * d)?,
            attn: alloc(rows * d)?,
            qkv: alloc(rows * 3 * d)?,
            mlp: alloc(MLP_ROWS * 4 * d)?,
            cos: alloc(rows * d / cfg.heads / 2)?,
            sin: alloc(rows * d / cfg.heads / 2)?,
        };
        Ok(Self {
            cfg,
            ws,
            gemm: program("vision_gemm")?,
            layernorm: program("vision_layernorm")?,
            rope: program("vision_rope")?,
            attention: program("vision_attention")?,
            pos_table,
            cls,
            patch_w,
            pre_ln,
            layers,
            layout,
            proj_in,
            proj_out,
        })
    }

    fn launch(
        &self,
        device: &runtime::Device<'d>,
        program: &runtime::Program<'static, PackedKernel>,
        grid: [u32; 3],
        args: impl FnOnce(&mut PackedArgs),
    ) -> anyhow::Result<()> {
        let mut packed = PackedArgs::default();
        args(&mut packed);
        let cfg = runtime::launch_config_grid(grid, program);
        device.launch(program, &cfg, packed)?;
        Ok(())
    }

    /// `y = act(x . w^T + bias)`, then `y = r + lambda * y` with a residual `r`.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        device: &runtime::Device<'d>,
        x: *mut core::ffi::c_void,
        ldx: usize,
        m: usize,
        (w, n, k): (*mut core::ffi::c_void, usize, usize),
        bias: Option<*mut core::ffi::c_void>,
        gelu: bool,
        residual: Option<(*mut core::ffi::c_void, Option<*mut core::ffi::c_void>)>,
        y: *mut core::ffi::c_void,
        ldy: usize,
    ) -> anyhow::Result<()> {
        let null = std::ptr::null_mut();
        let grid = [(n / 64) as u32, m.div_ceil(64) as u32, 1];
        self.launch(device, &self.gemm, grid, |a| {
            a.visit_ptr(x);
            a.visit_ptr(w);
            a.visit_ptr(bias.unwrap_or(null));
            a.visit_ptr(residual.map_or(null, |(r, _)| r));
            a.visit_ptr(residual.and_then(|(_, l)| l).unwrap_or(null));
            a.visit_ptr(y);
            a.visit_i32(m as i32);
            a.visit_i32(n as i32);
            a.visit_i32(k as i32);
            a.visit_i32(ldx as i32);
            a.visit_i32(ldy as i32);
            a.visit_i32(ldy as i32);
            a.visit_i32(i32::from(gelu));
        })
    }

    fn layernorm(
        &self,
        device: &runtime::Device<'d>,
        x: *mut core::ffi::c_void,
        rows: usize,
        (w, b): (*mut core::ffi::c_void, *mut core::ffi::c_void),
        y: *mut core::ffi::c_void,
    ) -> anyhow::Result<()> {
        let d = self.cfg.hidden;
        let eps = self.cfg.eps;
        self.launch(device, &self.layernorm, [rows as u32, 1, 1], |a| {
            a.visit_ptr(x);
            a.visit_ptr(w);
            a.visit_ptr(b);
            a.visit_ptr(y);
            a.visit_i32(d as i32);
            a.visit_f32(eps);
        })
    }

    /// The tower's input for `p`: each row's position embedding (the class token's own
    /// for row 0), which the patch embedding adds to.
    fn additive(&self, p: &Patches) -> Vec<f32> {
        let (d, side, merge) = (self.cfg.hidden, self.cfg.grid, self.cfg.merge);
        let (gh, gw) = (p.rows * merge, p.cols * merge);
        let positions = patch_positions(p.rows, p.cols, merge);
        let mut out = vec![0.0f32; (1 + positions.len()) * d];
        out[..d].copy_from_slice(&self.cls);
        for (i, &(r, c)) in positions.iter().enumerate() {
            let row = &mut out[(1 + i) * d..(2 + i) * d];
            for (ht, hw) in axis_taps(r, gh, side) {
                for (wt, ww) in axis_taps(c, gw, side) {
                    let wgt = hw * ww;
                    let src = &self.pos_table[(ht * side + wt) * d..(ht * side + wt + 1) * d];
                    for (o, s) in row.iter_mut().zip(src) {
                        *o += s * wgt;
                    }
                }
            }
        }
        out
    }

    /// Each row's rotary angles' cosines and sines, `[T, head_dim / 2]`: positions are
    /// 1-based (row, column) and the class token sits at (0, 0); a row's frequencies
    /// are the column's then the row's, one for each channel pair.
    fn rotary(&self, p: &Patches) -> (Vec<f32>, Vec<f32>) {
        let hd = self.cfg.hidden / self.cfg.heads;
        let quarter = hd / 4;
        let inv: Vec<f32> = (0..quarter)
            .map(|i| 1.0 / self.cfg.rope_theta.powf((2 * i) as f32 / (hd / 2) as f32))
            .collect();
        let mut pos = vec![(0usize, 0usize)];
        pos.extend(patch_positions(p.rows, p.cols, self.cfg.merge).into_iter().map(|(r, c)| (r + 1, c + 1)));
        let (mut cos, mut sin) = (Vec::with_capacity(pos.len() * hd / 2), Vec::with_capacity(pos.len() * hd / 2));
        for (r, c) in pos {
            for axis in [c, r] {
                for f in &inv {
                    let a = axis as f32 * f;
                    cos.push(a.cos());
                    sin.push(a.sin());
                }
            }
        }
        (cos, sin)
    }

    /// The image's embeddings, `[rows * cols, text_hidden]`, one an image token in
    /// raster order. With `stages`, also the hidden states after the pre-LayerNorm and
    /// after each layer, for checking against the reference.
    pub fn encode(
        &self,
        device: &runtime::Device<'d>,
        p: &Patches,
        stages: Option<&mut Vec<Vec<f32>>>,
    ) -> anyhow::Result<Vec<f32>> {
        runtime::make_current(device)?;
        let cfg = self.cfg;
        let (d, heads) = (cfg.hidden, cfg.heads);
        let t = p.values.len() / cfg.patch_width();
        let ws = &self.ws;
        anyhow::ensure!(t <= ws.rows, "an image of {t} rows; the tower was made for {}", ws.rows);
        let at = |b: &F32<'d>, words: usize| -> *mut core::ffi::c_void {
            // Safety: the callers stay inside the workspace's buffers, sized above.
            unsafe { ptr(b).cast::<f32>().add(words) }.cast()
        };
        // Safety: each write is inside its buffer, as the sizes above and at load check.
        unsafe {
            runtime::write_words(ptr(&ws.qkv).cast(), &p.values)?;
            runtime::write_words(ptr(&ws.attn).cast(), &self.additive(p))?;
            let (cos, sin) = self.rotary(p);
            runtime::write_words(ptr(&ws.cos).cast(), &cos)?;
            runtime::write_words(ptr(&ws.sin).cast(), &sin)?;
        }
        let (h, normed, attn, qkv, mlp) = (&ws.h, &ws.normed, &ws.attn, &ws.qkv, &ws.mlp);

        // Patches, plus the position embeddings (and the class token's row).
        let mat = |b: &Bf16<'d>| (ptr(&b.buf), b.rows, b.cols);
        self.linear(device, ptr(qkv), cfg.patch_width(), t, mat(&self.patch_w), None, false, Some((ptr(attn), None)), ptr(h), d)?;
        self.layernorm(device, ptr(h), t, (ptr(&self.pre_ln.0), ptr(&self.pre_ln.1)), ptr(h))?;
        let mut stages = stages;
        if let Some(s) = stages.as_deref_mut() {
            s.push(runtime::read_words(ptr(h).cast_const().cast(), t * d)?);
        }
        let scale = ((d / heads) as f32).powf(-0.5);
        let lo = self.layout;
        for l in 0..cfg.layers {
            let base = match &self.layers {
                LayerWeights::Device(all) => at(all, l * lo.words),
                LayerWeights::Host { layers, slot } => {
                    // This layer's weights into the slot, then the layer.
                    // Safety: `slot` holds `lo.words`, the length of every layer's array.
                    unsafe { runtime::write_words(ptr(slot).cast(), layers.layer(l))? };
                    ptr(slot)
                }
            };
            // Safety: every offset of the layout is inside a layer's array.
            let w = |off: usize| -> *mut core::ffi::c_void { unsafe { base.cast::<f32>().add(off) }.cast() };
            self.layernorm(device, ptr(h), t, (w(lo.ln1_w), w(lo.ln1_b)), ptr(normed))?;
            self.linear(device, ptr(normed), d, t, (w(lo.qkv), 3 * d, d), Some(w(lo.qkv_bias)), false, None, ptr(qkv), 3 * d)?;
            self.launch(device, &self.rope, [t as u32, 1, 1], |a| {
                a.visit_ptr(ptr(qkv));
                a.visit_ptr(ptr(&ws.cos));
                a.visit_ptr(ptr(&ws.sin));
                a.visit_i32(d as i32);
                a.visit_i32((d / heads) as i32);
                a.visit_i32((3 * d) as i32);
            })?;
            self.launch(device, &self.attention, [t.div_ceil(32) as u32, heads as u32, 1], |a| {
                a.visit_ptr(ptr(qkv));
                a.visit_ptr(ptr(attn));
                a.visit_i32(t as i32);
                a.visit_i32(d as i32);
                a.visit_i32((3 * d) as i32);
                a.visit_f32(scale);
            })?;
            self.linear(device, ptr(attn), d, t, (w(lo.out), d, d), Some(w(lo.out_bias)), false, Some((ptr(h), Some(w(lo.ls1)))), ptr(h), d)?;
            self.layernorm(device, ptr(h), t, (w(lo.ln2_w), w(lo.ln2_b)), ptr(normed))?;
            // The MLP a chunk of rows at a time, so its 4096-wide state stays small.
            for r0 in (0..t).step_by(MLP_ROWS) {
                let rows = MLP_ROWS.min(t - r0);
                self.linear(device, at(normed, r0 * d), d, rows, (w(lo.fc1), 4 * d, d), Some(w(lo.fc1_bias)), true, None, ptr(mlp), 4 * d)?;
                let hr = at(h, r0 * d);
                self.linear(device, ptr(mlp), 4 * d, rows, (w(lo.fc2), d, 4 * d), Some(w(lo.fc2_bias)), false, Some((hr, Some(w(lo.ls2)))), hr, d)?;
            }
            if let Some(s) = stages.as_deref_mut() {
                s.push(runtime::read_words(ptr(h).cast_const().cast(), t * d)?);
            }
        }

        // The merger: each token's four patch rows, past the class token, are one row of
        // 4096 in place. Its hidden state goes in `qkv`, its output in `normed`.
        let tokens = p.tokens();
        let merged = cfg.merge * cfg.merge * d;
        self.linear(device, at(h, d), merged, tokens, mat(&self.proj_in), None, true, None, ptr(qkv), cfg.projection)?;
        self.linear(device, ptr(qkv), cfg.projection, tokens, mat(&self.proj_out), None, false, None, ptr(normed), cfg.text_hidden)?;
        runtime::read_words(ptr(normed).cast_const().cast(), tokens * cfg.text_hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_matches_torch_half_pixel_bilinear() {
        // 4 positions over a 32-long table: centres at 3.5, 11.5, 19.5, 27.5.
        let taps = axis_taps(1, 4, 32);
        assert_eq!((taps[0].0, taps[1].0), (11, 12));
        assert!((taps[0].1 - 0.5).abs() < 1e-6 && (taps[1].1 - 0.5).abs() < 1e-6);
        // Upsampling clamps at the edges: position 0 of 64 sits at -0.25.
        let edge = axis_taps(0, 64, 32);
        assert_eq!((edge[0].0, edge[1].0), (0, 0));
        assert!((edge[0].1 + edge[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn patches_come_in_token_raster_then_block_order() {
        let pos = patch_positions(2, 3, 2);
        assert_eq!(&pos[..5], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2)]);
        assert_eq!(pos.len(), 24);
        assert_eq!(pos[12], (2, 0));
    }
}
