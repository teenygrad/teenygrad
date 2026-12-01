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
    let img = image::load_from_memory(bytes).map_err(|e| anyhow::anyhow!("decoding the image: {e}"))?;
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
    layers: Vec<Layer<'d>>,
    proj_in: Bf16<'d>,
    proj_out: Bf16<'d>,
}

type F32<'d> = runtime::Buffer<'d, f32>;

/// bf16 weights, two to an f32 word, as the GEMM reads them.
struct Bf16<'d> {
    buf: F32<'d>,
    rows: usize,
    cols: usize,
}

struct Layer<'d> {
    ln1: (F32<'d>, F32<'d>),
    qkv: Bf16<'d>,
    qkv_bias: F32<'d>,
    out: Bf16<'d>,
    out_bias: F32<'d>,
    ls1: F32<'d>,
    ln2: (F32<'d>, F32<'d>),
    fc1: Bf16<'d>,
    fc1_bias: F32<'d>,
    fc2: Bf16<'d>,
    fc2_bias: F32<'d>,
    ls2: F32<'d>,
}

/// `model.visual.<name>`, widened to f32.
fn read(ck: &mut Checkpoint, name: &str) -> anyhow::Result<Vec<f32>> {
    Ok(ck.tensor(&format!("model.visual.{name}"))?.0)
}

fn ptr(buf: &F32<'_>) -> *mut core::ffi::c_void {
    buf.as_device_ptr().cast()
}

impl<'d> VisionTower<'d> {
    /// Loads the `model.visual.*` tensors of the checkpoint at `dir` onto `device`.
    pub fn load(device: &runtime::Device<'d>, dir: &Path, cfg: VisionConfig) -> anyhow::Result<Self> {
        runtime::make_current(device)?;
        let mut ck = Checkpoint::open(dir)?;
        let upload = |v: &[f32]| -> anyhow::Result<F32<'d>> {
            let mut b = device.buffer::<f32>(v.len().max(1))?;
            b.to_device(v)?;
            Ok(b)
        };
        // bf16 values (exact in f32) back to bf16, two to a word, rows padded to `cols`.
        let bf16 = |v: &[f32], rows: usize, src_cols: usize, cols: usize| -> anyhow::Result<Bf16<'d>> {
            let mut words = vec![0.0f32; rows * cols / 2];
            for r in 0..rows {
                for c in (0..cols).step_by(2) {
                    let at = |c: usize| if c < src_cols { v[r * src_cols + c].to_bits() >> 16 } else { 0 };
                    words[(r * cols + c) / 2] = f32::from_bits(at(c) | (at(c + 1) << 16));
                }
            }
            Ok(Bf16 { buf: upload(&words)?, rows, cols })
        };
        let d = cfg.hidden;
        let pos_table = read(&mut ck, "backbone.embeddings.position_embedding")?;
        let class = read(&mut ck, "backbone.embeddings.class_embedding")?;
        let cls_pos = read(&mut ck, "backbone.embeddings.cls_position_embedding")?;
        let cls: Vec<f32> = class.iter().zip(&cls_pos).map(|(a, b)| a + b).collect();
        let pw = read(&mut ck, "backbone.embeddings.patch_embedding.weight")?;
        let patch_w = bf16(&pw, d, cfg.patch_values(), cfg.patch_width())?;
        let norm = |ck: &mut Checkpoint, name: &str| -> anyhow::Result<(F32<'d>, F32<'d>)> {
            Ok((upload(&read(ck, &format!("{name}.weight"))?)?, upload(&read(ck, &format!("{name}.bias"))?)?))
        };
        let pre_ln = norm(&mut ck, "backbone.ln_pre")?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("backbone.layers.{l}");
            let ln1 = norm(&mut ck, &format!("{p}.ln_1"))?;
            let ln2 = norm(&mut ck, &format!("{p}.ln_2"))?;
            let mut t = |n: &str| read(&mut ck, &format!("{p}.{n}"));
            // q, k and v as one [3D, D] projection, so a layer reads its input once.
            let mut qkv = Vec::with_capacity(3 * d * d);
            let mut qkv_bias = Vec::with_capacity(3 * d);
            for which in ["q", "k", "v"] {
                qkv.extend(t(&format!("self_attn.{which}_proj.weight"))?);
                qkv_bias.extend(t(&format!("self_attn.{which}_proj.bias"))?);
            }
            let inter = 4 * d;
            layers.push(Layer {
                ln1,
                qkv: bf16(&qkv, 3 * d, d, d)?,
                qkv_bias: upload(&qkv_bias)?,
                out: bf16(&t("self_attn.out_proj.weight")?, d, d, d)?,
                out_bias: upload(&t("self_attn.out_proj.bias")?)?,
                ls1: upload(&t("ls_1.gamma")?)?,
                ln2,
                fc1: bf16(&t("mlp.c_fc.weight")?, inter, d, d)?,
                fc1_bias: upload(&t("mlp.c_fc.bias")?)?,
                fc2: bf16(&t("mlp.c_proj.weight")?, d, inter, inter)?,
                fc2_bias: upload(&t("mlp.c_proj.bias")?)?,
                ls2: upload(&t("ls_2.gamma")?)?,
            });
        }
        let merged = cfg.merge * cfg.merge * d;
        let proj_in = bf16(&read(&mut ck, "proj_in.weight")?, cfg.projection, merged, merged)?;
        let proj_out = bf16(&read(&mut ck, "proj_out.weight")?, cfg.text_hidden, cfg.projection, cfg.projection)?;
        let program = |name: &str| -> anyhow::Result<runtime::Program<'static, PackedKernel>> {
            let path = teeny_cuda::native::kernel(name)?;
            runtime::load_program::<PackedKernel>(&path.to_string_lossy())
        };
        Ok(Self {
            cfg,
            gemm: program("vision_gemm")?,
            layernorm: program("vision_layernorm")?,
            rope: program("vision_rope")?,
            attention: program("vision_attention")?,
            pos_table,
            cls,
            patch_w,
            pre_ln,
            layers,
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
        w: &Bf16<'d>,
        bias: Option<&F32<'d>>,
        gelu: bool,
        residual: Option<(&F32<'d>, Option<&F32<'d>>)>,
        y: *mut core::ffi::c_void,
        ldy: usize,
    ) -> anyhow::Result<()> {
        let null = std::ptr::null_mut();
        let grid = [(w.rows / 64) as u32, m.div_ceil(64) as u32, 1];
        self.launch(device, &self.gemm, grid, |a| {
            a.visit_ptr(x);
            a.visit_ptr(ptr(&w.buf));
            a.visit_ptr(bias.map_or(null, ptr));
            a.visit_ptr(residual.map_or(null, |(r, _)| ptr(r)));
            a.visit_ptr(residual.and_then(|(_, l)| l).map_or(null, ptr));
            a.visit_ptr(y);
            a.visit_i32(m as i32);
            a.visit_i32(w.rows as i32);
            a.visit_i32(w.cols as i32);
            a.visit_i32(ldx as i32);
            a.visit_i32(ldy as i32);
            a.visit_i32(ldy as i32);
            a.visit_i32(i32::from(gelu));
        })
    }

    fn layernorm(&self, device: &runtime::Device<'d>, x: &F32<'d>, rows: usize, (w, b): &(F32<'d>, F32<'d>), y: &F32<'d>) -> anyhow::Result<()> {
        let d = self.cfg.hidden;
        let eps = self.cfg.eps;
        self.launch(device, &self.layernorm, [rows as u32, 1, 1], |a| {
            a.visit_ptr(ptr(x));
            a.visit_ptr(ptr(w));
            a.visit_ptr(ptr(b));
            a.visit_ptr(ptr(y));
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
        let alloc = |n: usize| -> anyhow::Result<F32<'d>> { Ok(device.buffer::<f32>(n.max(1))?) };
        let upload = |v: &[f32]| -> anyhow::Result<F32<'d>> {
            let mut b = alloc(v.len())?;
            b.to_device(v)?;
            Ok(b)
        };
        let x = upload(&p.values)?;
        let add = upload(&self.additive(p))?;
        let (cos, sin) = self.rotary(p);
        let (cos, sin) = (upload(&cos)?, upload(&sin)?);
        let h = alloc(t * d)?;
        let normed = alloc(t * d)?;
        let qkv = alloc(t * 3 * d)?;
        let attn = alloc(t * d)?;
        let mlp = alloc(t * 4 * d)?;

        // Patches, plus the position embeddings (and the class token's row).
        self.linear(device, ptr(&x), cfg.patch_width(), t, &self.patch_w, None, false, Some((&add, None)), ptr(&h), d)?;
        self.layernorm(device, &h, t, &self.pre_ln, &h)?;
        let mut stages = stages;
        if let Some(s) = stages.as_deref_mut() {
            s.push(runtime::read_words(ptr(&h).cast_const().cast(), t * d)?);
        }
        let scale = ((d / heads) as f32).powf(-0.5);
        for layer in &self.layers {
            self.layernorm(device, &h, t, &layer.ln1, &normed)?;
            self.linear(device, ptr(&normed), d, t, &layer.qkv, Some(&layer.qkv_bias), false, None, ptr(&qkv), 3 * d)?;
            self.launch(device, &self.rope, [t as u32, 1, 1], |a| {
                a.visit_ptr(ptr(&qkv));
                a.visit_ptr(ptr(&cos));
                a.visit_ptr(ptr(&sin));
                a.visit_i32(d as i32);
                a.visit_i32((d / heads) as i32);
                a.visit_i32((3 * d) as i32);
            })?;
            self.launch(device, &self.attention, [t.div_ceil(32) as u32, heads as u32, 1], |a| {
                a.visit_ptr(ptr(&qkv));
                a.visit_ptr(ptr(&attn));
                a.visit_i32(t as i32);
                a.visit_i32(d as i32);
                a.visit_i32((3 * d) as i32);
                a.visit_f32(scale);
            })?;
            self.linear(device, ptr(&attn), d, t, &layer.out, Some(&layer.out_bias), false, Some((&h, Some(&layer.ls1))), ptr(&h), d)?;
            self.layernorm(device, &h, t, &layer.ln2, &normed)?;
            self.linear(device, ptr(&normed), d, t, &layer.fc1, Some(&layer.fc1_bias), true, None, ptr(&mlp), 4 * d)?;
            self.linear(device, ptr(&mlp), 4 * d, t, &layer.fc2, Some(&layer.fc2_bias), false, Some((&h, Some(&layer.ls2))), ptr(&h), d)?;
            if let Some(s) = stages.as_deref_mut() {
                s.push(runtime::read_words(ptr(&h).cast_const().cast(), t * d)?);
            }
        }

        // The merger: each token's four patch rows, past the class token, are one row of
        // 4096 in place.
        let tokens = p.tokens();
        let merged = cfg.merge * cfg.merge * d;
        // Safety: row 1 of `h`, inside it.
        let patches = unsafe { ptr(&h).cast::<f32>().add(d) }.cast();
        let z = alloc(tokens * cfg.projection)?;
        let out = alloc(tokens * cfg.text_hidden)?;
        self.linear(device, patches, merged, tokens, &self.proj_in, None, true, None, ptr(&z), cfg.projection)?;
        self.linear(device, ptr(&z), cfg.projection, tokens, &self.proj_out, None, false, None, ptr(&out), cfg.text_hidden)?;
        runtime::read_words(ptr(&out).cast_const().cast(), tokens * cfg.text_hidden)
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
