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

//! Vosk's vocoder, Vocos: mel `[F, 80]` to 22,050 Hz audio, 256 samples per frame.
//!
//! ```text
//! x = LN(embed(mel))                                   80 -> 512, width 7
//! for each of 8 ConvNeXt blocks:
//!     x += gamma * pw2(gelu(pw1(LN(dwconv(x)))))       depthwise width 7; 512 -> 1536 -> 512
//! s = out(LN(x))                                       512 -> 1026: log magnitude, phase (513 bins each)
//! spec = min(exp(logmag), 100) * (cos, sin)(phase)
//! audio = overlap_add(spec @ inverse_basis * 4, hop 256)[512 .. -512], clipped to [-1, 1]
//! ```
//!
//! The inverse STFT's basis (window included) is a `[1026, 1024]` matrix: on the device it is one
//! width-1 convolution giving each frame's 1024 samples; the host overlap-adds them. `gamma`
//! scales `pw2`'s output channels in its weights.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, ensure};
use teeny_core::graph::{CustomData, DtypeRepr, SymTensor};
use teeny_runtime as runtime;

use super::decoder::Compiled;
use super::encoder::Checkpoint;
use crate::speech::piper::kernels::{Conv1d, Conv1dOp, DwConvOp, Pre, RowNormOp, SpectrumOp};

const V: &str = "vocoder.backbone";
/// Vocos's LayerNorm epsilon.
const EPS: f32 = 1e-6;
const HOP: usize = 256;
const MAX_MAG: f32 = 100.0;
/// The ONNX graph scales the inverse STFT by this.
const ISTFT_SCALE: f32 = 4.0;

fn record(x: &SymTensor, op: CustomData, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(op, others, None).named(name.to_string())
}

fn conv(x: &SymTensor, c: Conv1d, others: &[&SymTensor], name: &str) -> SymTensor {
    record(x, CustomData::new(Conv1dOp::<f32>::new(c)), others, name)
}

/// The vocoder compiled on a device for up to `max_frames` frames.
pub struct VoskVocoder<'d> {
    model: Compiled<'d>,
    pub mel: usize,
    /// Samples per frame from the inverse STFT (its window).
    window: usize,
    pub max_frames: usize,
}

impl<'d> VoskVocoder<'d> {
    pub fn open(
        device: &runtime::Device<'d>,
        dir: &Path,
        name: &str,
        max_frames: usize,
    ) -> Result<Self> {
        let ck = Checkpoint::open(dir, name)?;
        let emb = ck.shape(&format!("{V}.embed.weight"))?; // [dim, mel, 7]
        let (dim, mel, k_emb) = (emb[0], emb[1], emb[2]);
        let inter = ck.shape(&format!("{V}.convnext.0.pwconv1.weight"))?[1]; // [dim, inter]
        let mut blocks = 0;
        while ck.has(&format!("{V}.convnext.{blocks}.dwconv.weight")) {
            blocks += 1;
        }
        let basis = ck.shape("vocoder.head.inverse_basis")?; // [2 * bins, 1, window]
        let (spec, window) = (basis[0], basis[2]);
        ensure!(
            ck.shape("vocoder.head.out.weight")? == vec![dim, spec],
            "unexpected Vocos head"
        );

        let mut p: HashMap<String, Vec<f32>> = HashMap::new();
        let norm = |p: &mut HashMap<String, Vec<f32>>, name: &str| -> Result<()> {
            p.insert(
                format!("{name}.gamma"),
                ck.tensor(&format!("{name}.weight"))?,
            );
            p.insert(format!("{name}.beta"), ck.tensor(&format!("{name}.bias"))?);
            Ok(())
        };
        let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(mel)]);
        p.insert(
            format!("{V}.embed.weight"),
            ck.conv(&format!("{V}.embed.weight"), None)?,
        );
        let x = conv(
            &input,
            Conv1d::new(mel, dim, k_emb, 1),
            &[],
            &format!("{V}.embed"),
        );
        norm(&mut p, &format!("{V}.norm"))?;
        let mut x = record(
            &x,
            CustomData::new(RowNormOp::<f32>::new(dim, EPS)),
            &[],
            &format!("{V}.norm"),
        );
        for b in 0..blocks {
            let c = format!("{V}.convnext.{b}");
            let dw = ck.tensor(&format!("{c}.dwconv.weight"))?; // [dim, 1, K]
            let k = dw.len() / dim;
            p.insert(
                format!("{c}.dwconv.weight"),
                (0..k * dim).map(|i| dw[(i % dim) * k + i / dim]).collect(),
            );
            let y = record(
                &x,
                CustomData::new(DwConvOp::<f32>::new(dim, k, 1)),
                &[],
                &format!("{c}.dwconv"),
            );
            norm(&mut p, &format!("{c}.norm"))?;
            let y = record(
                &y,
                CustomData::new(RowNormOp::<f32>::new(dim, EPS)),
                &[],
                &format!("{c}.norm"),
            );
            let y = conv(
                &y,
                Conv1d::new(dim, inter, 1, 1),
                &[],
                &format!("{c}.pwconv1"),
            );
            let gamma = ck.tensor(&format!("{c}.gamma"))?;
            let w2 = ck.tensor(&format!("{c}.pwconv2.weight"))?; // [inter, dim]
            p.insert(
                format!("{c}.pwconv2.weight"),
                w2.iter()
                    .enumerate()
                    .map(|(i, w)| w * gamma[i % dim])
                    .collect(),
            );
            let b2 = ck.tensor(&format!("{c}.pwconv2.bias"))?;
            p.insert(
                format!("{c}.pwconv2.bias"),
                b2.iter().zip(&gamma).map(|(b, g)| b * g).collect(),
            );
            x = conv(
                &y,
                Conv1d::new(inter, dim, 1, 1).pre(Pre::Gelu).add(),
                &[&x],
                &format!("{c}.pwconv2"),
            );
        }
        norm(&mut p, &format!("{V}.final_layer_norm"))?;
        let x = record(
            &x,
            CustomData::new(RowNormOp::<f32>::new(dim, EPS)),
            &[],
            &format!("{V}.final_layer_norm"),
        );
        let s = conv(&x, Conv1d::new(dim, spec, 1, 1), &[], "vocoder.head.out");
        let s = record(
            &s,
            CustomData::new(SpectrumOp::<f32>::new(spec / 2, MAX_MAG)),
            &[],
            "vocoder.head.spectrum",
        );
        let basis = ck.tensor("vocoder.head.inverse_basis")?; // [spec, window]: already [C_in, C_out]
        p.insert(
            "vocoder.head.istft.weight".into(),
            basis.iter().map(|v| v * ISTFT_SCALE).collect(),
        );
        let frames_out = conv(
            &s,
            Conv1d::new(spec, window, 1, 1).no_bias(),
            &[],
            "vocoder.head.istft",
        );
        let model = Compiled::new(
            device,
            &graph,
            &frames_out,
            max_frames,
            &[&p],
            &ck,
            "vocoder",
        )?;
        Ok(Self {
            model,
            mel,
            window,
            max_frames,
        })
    }

    /// `mel` `[frames, 80]` to `(frames - 1) * 256` samples, as the ONNX graph gives.
    pub fn run(&mut self, device: &runtime::Device<'d>, mel: &[f32]) -> Result<Vec<f32>> {
        let frames = mel.len() / self.mel;
        ensure!(
            frames > 1 && frames * self.mel == mel.len(),
            "vocoder: {} values is not whole frames",
            mel.len()
        );
        ensure!(
            frames <= self.max_frames,
            "{frames} frames; the vocoder was compiled for at most {}",
            self.max_frames
        );
        let chunks = self.model.run(device, frames, mel)?;
        // Overlap-add, then drop half a window at each end (the STFT's centre padding).
        let w = self.window;
        let mut out = vec![0.0f32; (frames - 1) * HOP + w];
        for (f, chunk) in chunks.chunks_exact(w).enumerate() {
            for (o, v) in out[f * HOP..f * HOP + w].iter_mut().zip(chunk) {
                *o += v;
            }
        }
        Ok(out[w / 2..out.len() - w / 2]
            .iter()
            .map(|v| v.clamp(-1.0, 1.0))
            .collect())
    }
}
