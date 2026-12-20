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

//! VITS's HiFi-GAN decoder (`dec`), as Piper's medium and high voices configure it: latent
//! frames `[F, 192]` to audio `[F * 256, 1]`.
//!
//! ```text
//! x = conv_pre(z)                                       192 -> 256 (high: 512), width 7
//! for each stage (medium: upsample 8, 8, 4; high: 8, 8, 2, 2; channels halve each time):
//!     x = ups(leaky_relu(x, 0.1))                       transposed conv, width 2 * rate
//!     x = mean(resblock_j(x) for j in 0..3)
//! audio = tanh(conv_post(leaky_relu(x, 0.01)))          -> 1 channel, width 7, no bias
//!
//! medium, ResBlock2: widths 3, 5, 7 with dilations [1, 2], [2, 6], [3, 12]:
//!     for d in dilations: x = x + conv_d(leaky_relu(x, 0.1))
//! high, ResBlock1: widths 3, 7, 11, each with dilations [1, 3, 5]:
//!     for d in dilations: x = x + conv2(leaky_relu(conv1_d(leaky_relu(x, 0.1)), 0.1))
//! ```
//!
//! Every leaky ReLU runs inside the convolution that follows it, and every residual add
//! inside the convolution before it: a medium stage is 1 + 6 + 1 launches, a high one 1 + 18 + 1.
//! The receptive field is about 11 frames (medium) or 13.3 (high), inside `DECODER_PAD`.

use anyhow::{Result, ensure};
use teeny_core::graph::{CustomData, SymTensor};

use super::kernels::{Conv1d, Conv1dOp, ConvTranspose1d, ConvTranspose1dOp, Mean3Op, Pre};
use super::weights::{Layout, Voice};

/// The resblocks' widths and dilations (HiFi-GAN's ResBlock2, as Piper trains it).
pub const RESBLOCKS: [(usize, [usize; 2]); 3] = [(3, [1, 2]), (5, [2, 6]), (7, [3, 12])];
/// Leaky ReLU slope inside the decoder.
const SLOPE: f32 = 0.1;
/// Slope of the one before `conv_post` (PyTorch's default).
const SLOPE_POST: f32 = 0.01;

/// The decoder's shape, read from a voice's weights.
#[derive(Clone, Debug)]
pub struct DecoderConfig {
    /// Latent channels in (192).
    pub inter_channels: usize,
    /// Channels after `conv_pre` (256 for medium voices).
    pub initial_channels: usize,
    /// Each upsample's `(width, stride, c_in, c_out)`.
    pub ups: Vec<(usize, usize, usize, usize)>,
    pub resblock: ResBlock,
}

/// Which HiFi-GAN resblock a voice's decoder uses.
#[derive(Clone, Debug, PartialEq)]
pub enum ResBlock {
    /// Medium voices: [`RESBLOCKS`], one convolution per dilation.
    Two,
    /// High voices: each width runs [`RESBLOCK1_DILATIONS`], a dilated convolution
    /// (`convs1`) then an undilated one (`convs2`) per dilation.
    One { widths: Vec<usize> },
}

/// ResBlock1's dilations, the same for every width (HiFi-GAN V1, as Piper trains it).
pub const RESBLOCK1_DILATIONS: [usize; 3] = [1, 3, 5];

impl DecoderConfig {
    /// Reads the shapes from `voice`, refusing a decoder this port does not implement.
    pub fn from_voice(voice: &Voice) -> Result<Self> {
        let pre = voice.shape("dec.conv_pre.weight")?;
        let resblock = if voice.has("dec.resblocks.0.convs1.0.weight") {
            let n = RESBLOCK1_DILATIONS.len();
            ensure!(
                voice.has(&format!("dec.resblocks.0.convs1.{}.weight", n - 1))
                    && !voice.has(&format!("dec.resblocks.0.convs1.{n}.weight")),
                "voice {}: a ResBlock1 without exactly {n} dilations",
                voice.name
            );
            let widths = (0..3)
                .map(|j| {
                    voice
                        .shape(&format!("dec.resblocks.{j}.convs1.0.weight"))
                        .map(|s| s[2])
                })
                .collect::<Result<Vec<_>>>()?;
            ResBlock::One { widths }
        } else {
            ResBlock::Two
        };
        let mut ups = Vec::new();
        while voice.has(&format!("dec.ups.{}.weight", ups.len())) {
            let s = voice.shape(&format!("dec.ups.{}.weight", ups.len()))?;
            // Piper's upsamples are width 2 * rate (16 for 8, 8 for 4).
            ups.push((s[2], s[2] / 2, s[0], s[1]));
        }
        ensure!(
            !ups.is_empty(),
            "voice {}: no decoder upsamples",
            voice.name
        );
        Ok(Self {
            inter_channels: pre[1],
            initial_channels: pre[0],
            ups,
            resblock,
        })
    }

    /// Output samples per latent frame (256).
    pub fn hop(&self) -> usize {
        self.ups.iter().map(|u| u.1).product()
    }
}

/// Records one op on `x` (plus `others`), named so its parameters map to `name.weight` etc.
fn record(x: &SymTensor, op: CustomData, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(op, others, None).named(name.to_string())
}

/// The tensors a test or a caller may want besides the audio.
pub struct DecoderNodes {
    /// Each upsample's output, before its resblocks.
    pub ups: Vec<SymTensor>,
    /// Each stage's output (the resblocks' mean).
    pub stages: Vec<SymTensor>,
    /// `[F * hop, 1]` in `[-1, 1]`.
    pub audio: SymTensor,
}

/// Records the decoder on `z` (`[F, inter_channels]`).
pub fn build_decoder(cfg: &DecoderConfig, z: &SymTensor) -> DecoderNodes {
    let mut x = record(
        z,
        CustomData::new(Conv1dOp::<f32>::new(Conv1d::new(
            cfg.inter_channels,
            cfg.initial_channels,
            7,
            1,
        ))),
        &[],
        "dec.conv_pre",
    );
    let mut ups = Vec::new();
    let mut stages = Vec::new();
    for (i, &(width, stride, c_in, c_out)) in cfg.ups.iter().enumerate() {
        x = record(
            &x,
            CustomData::new(ConvTranspose1dOp::<f32>::new(ConvTranspose1d::new(
                c_in,
                c_out,
                width,
                stride,
                Pre::LeakyRelu(SLOPE),
            ))),
            &[],
            &format!("dec.ups.{i}"),
        );
        ups.push(x.clone());
        let mut outs = Vec::new();
        match &cfg.resblock {
            ResBlock::Two => {
                for (j, &(kernel, dilations)) in RESBLOCKS.iter().enumerate() {
                    let mut h = x.clone();
                    for (n, &d) in dilations.iter().enumerate() {
                        let conv = Conv1d::new(c_out, c_out, kernel, d)
                            .pre(Pre::LeakyRelu(SLOPE))
                            .residual();
                        h = record(
                            &h,
                            CustomData::new(Conv1dOp::<f32>::new(conv)),
                            &[],
                            &format!("dec.resblocks.{}.convs.{n}", i * RESBLOCKS.len() + j),
                        );
                    }
                    outs.push(h);
                }
            }
            ResBlock::One { widths } => {
                for (j, &kernel) in widths.iter().enumerate() {
                    let block = format!("dec.resblocks.{}", i * widths.len() + j);
                    let mut h = x.clone();
                    for (n, &d) in RESBLOCK1_DILATIONS.iter().enumerate() {
                        let c1 = Conv1d::new(c_out, c_out, kernel, d).pre(Pre::LeakyRelu(SLOPE));
                        let t = record(
                            &h,
                            CustomData::new(Conv1dOp::<f32>::new(c1)),
                            &[],
                            &format!("{block}.convs1.{n}"),
                        );
                        // conv2 on t, plus h: the residual is the block's running input.
                        let c2 = Conv1d::new(c_out, c_out, kernel, 1)
                            .pre(Pre::LeakyRelu(SLOPE))
                            .add();
                        h = record(
                            &t,
                            CustomData::new(Conv1dOp::<f32>::new(c2)),
                            &[&h],
                            &format!("{block}.convs2.{n}"),
                        );
                    }
                    outs.push(h);
                }
            }
        }
        x = outs[0].record_custom(
            CustomData::new(Mean3Op::<f32>::default()),
            &[&outs[1], &outs[2]],
            None,
        );
        stages.push(x.clone());
    }
    let c_last = cfg.ups.last().expect("checked in from_voice").3;
    let post = Conv1d::new(c_last, 1, 7, 1)
        .pre(Pre::LeakyRelu(SLOPE_POST))
        .no_bias()
        .tanh();
    let audio = record(
        &x,
        CustomData::new(Conv1dOp::<f32>::new(post)),
        &[],
        "dec.conv_post",
    );
    DecoderNodes { ups, stages, audio }
}

/// How the checkpoint tensor behind a decoder parameter is laid out.
pub fn layout(param: &str) -> Layout {
    if param.ends_with(".bias") {
        Layout::AsIs
    } else if param.starts_with("dec.ups.") {
        Layout::ConvTranspose
    } else {
        Layout::Conv
    }
}
