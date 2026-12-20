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

//! VITS's stochastic duration predictor (`dp`), in reverse: the encoder's hidden states
//! `[T, 192]` and noise `[T, 2]` to each phoneme's log duration `[T, 1]`.
//!
//! ```text
//! g = proj(dds(pre(x)))                         192 -> 192, the flows' condition
//! z = noise                                     [T, 2], noise_w * N(0, 1) (0 for the mean)
//! for fi in 7, 5, 3:                            flows.{fi + 1} are Flips; flows.1 is skipped
//!     z = flip(z)
//!     h = proj(dds(pre(z[:, 0]) + g))           1 -> 192 -> 29
//!     z[:, 1] = spline⁻¹(z[:, 1]; h)            10 bins, linear tails past ±5
//! z = flip(z)
//! logw = (z[:, 0] - m) * exp(-logs)             flows.0, an elementwise affine
//!
//! dds (DDSConv), for i in 0..3, dilation 3^i:
//!     x = x + gelu(norm_2(conv_1x1(gelu(norm_1(depthwise_conv(x))))))
//! ```
//!
//! The flips and the channel picks fold into `pre`'s and `flows.0`'s weights, as in
//! [`super::flow`]; the condition's add runs inside `pre`.

use anyhow::{Result, ensure};
use teeny_core::graph::{CustomData, SymTensor};

use super::kernels::{Conv1d, Conv1dOp, DwConvOp, NormGeluOp, SplineOp};
use super::weights::{Layout, Prepared, Voice, pack_conv};

/// LayerNorm's epsilon in VITS's `modules.LayerNorm`.
const EPS: f32 = 1e-5;
/// Piper's spline range (`tail_bound`).
const TAIL: f32 = 5.0;

/// The duration predictor's shape, read from a voice's weights.
#[derive(Clone, Debug)]
pub struct DurationConfig {
    pub hidden: usize,
    pub filter: usize,
    pub width: usize,
    pub layers: usize,
    pub bins: usize,
    /// The spline couplings' indices in `dp.flows`, checkpoint order (3, 5, 7).
    pub couplings: Vec<usize>,
}

impl DurationConfig {
    pub fn from_voice(voice: &Voice) -> Result<Self> {
        let pre = voice.shape("dp.pre.weight")?; // [filter, hidden, 1]
        let sep = voice.shape("dp.convs.convs_sep.0.weight")?; // [filter, 1, K]
        let mut layers = 0;
        while voice.has(&format!("dp.convs.convs_sep.{layers}.weight")) {
            layers += 1;
        }
        let couplings: Vec<usize> = (1..16)
            .filter(|fi| voice.has(&format!("dp.flows.{fi}.pre.weight")))
            .collect();
        ensure!(
            !couplings.is_empty() && voice.has("dp.flows.0.m"),
            "voice {}: not a stochastic duration predictor",
            voice.name
        );
        let proj = voice.shape(&format!("dp.flows.{}.proj.weight", couplings[0]))?;
        ensure!(
            proj[0] % 3 == 2,
            "voice {}: unexpected spline projection {proj:?}",
            voice.name
        );
        Ok(Self {
            hidden: pre[1],
            filter: pre[0],
            width: sep[2],
            layers,
            bins: (proj[0] + 1) / 3,
            couplings,
        })
    }
}

fn record(x: &SymTensor, op: CustomData, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(op, others, None).named(name.to_string())
}

fn conv(x: &SymTensor, c: Conv1d, others: &[&SymTensor], name: &str) -> SymTensor {
    record(x, CustomData::new(Conv1dOp::<f32>::new(c)), others, name)
}

/// DDSConv on `x` (`[T, filter]`), its weights under `prefix` (`dp.convs`, `dp.flows.3.convs`).
fn dds(
    cfg: &DurationConfig,
    voice: &Voice,
    prepared: &mut Prepared,
    x: SymTensor,
    prefix: &str,
) -> Result<SymTensor> {
    let (c, k) = (cfg.filter, cfg.width);
    let mut x = x;
    for i in 0..cfg.layers {
        let sep = format!("{prefix}.convs_sep.{i}");
        let (w, _) = voice.conv_raw(&format!("{sep}.weight"))?; // [C, 1, K]
        prepared.insert(
            format!("{sep}.weight"),
            (0..k * c).map(|n| w[(n % c) * k + n / c]).collect(),
        );
        let y = record(
            &x,
            CustomData::new(DwConvOp::<f32>::new(c, k, 3usize.pow(i as u32))),
            &[],
            &sep,
        );
        let y = record(
            &y,
            CustomData::new(NormGeluOp::<f32>::new(c, EPS, false)),
            &[],
            &format!("{prefix}.norms_1.{i}"),
        );
        let y = conv(
            &y,
            Conv1d::new(c, c, 1, 1),
            &[],
            &format!("{prefix}.convs_1x1.{i}"),
        );
        x = record(
            &y,
            CustomData::new(NormGeluOp::<f32>::new(c, EPS, true)),
            &[&x],
            &format!("{prefix}.norms_2.{i}"),
        );
    }
    Ok(x)
}

/// Records the duration predictor on the encoder's `x` (`[T, hidden]`) and the noise `z`
/// (`[T, 2]`); returns `logw` (`[T, 1]`) and the weights it rearranged.
pub fn build_duration(
    cfg: &DurationConfig,
    voice: &Voice,
    x: &SymTensor,
    z: &SymTensor,
) -> Result<(SymTensor, Prepared)> {
    let f = cfg.filter;
    let mut prepared = Prepared::new();
    let g = conv(x, Conv1d::new(cfg.hidden, f, 1, 1), &[], "dp.pre");
    let g = dds(cfg, voice, &mut prepared, g, "dp.convs")?;
    let g = conv(&g, Conv1d::new(f, f, 1, 1), &[], "dp.proj");

    // perm[l] = the physical channel of z holding logical channel l.
    let mut perm = [0usize, 1];
    let mut z = z.clone();
    for &fi in cfg.couplings.iter().rev() {
        perm.swap(0, 1);
        let p = format!("dp.flows.{fi}");
        let (w, _) = voice.conv_raw(&format!("{p}.pre.weight"))?; // [filter, 1, 1]
        prepared.insert(
            format!("{p}.pre.weight"),
            pack_conv(1, 2, f, |_, ci, co| if ci == perm[0] { w[co] } else { 0.0 }),
        );
        let h = conv(
            &z,
            Conv1d::new(2, f, 1, 1).add(),
            &[&g],
            &format!("{p}.pre"),
        );
        let h = dds(cfg, voice, &mut prepared, h, &format!("{p}.convs"))?;
        let h = conv(
            &h,
            Conv1d::new(f, 3 * cfg.bins - 1, 1, 1),
            &[],
            &format!("{p}.proj"),
        );
        let spline = SplineOp::<f32>::new(cfg.bins, perm[1], TAIL, 1.0 / (f as f32).sqrt());
        z = z.record_custom(CustomData::new(spline), &[&h], None);
    }
    perm.swap(0, 1); // flows.2

    // flows.0 reversed, on logical channel 0 only: logw = (z - m) * exp(-logs).
    let m = voice.tensor("dp.flows.0.m", Layout::AsIs)?;
    let e = voice.tensor("dp.flows.0.exp", Layout::AsIs)?;
    prepared.insert(
        "dp.flows.0.weight".into(),
        pack_conv(1, 2, 1, |_, ci, _| if ci == perm[0] { e[0] } else { 0.0 }),
    );
    prepared.insert("dp.flows.0.bias".into(), vec![-m[0] * e[0]]);
    let logw = conv(&z, Conv1d::new(2, 1, 1, 1), &[], "dp.flows.0");
    Ok((logw, prepared))
}
