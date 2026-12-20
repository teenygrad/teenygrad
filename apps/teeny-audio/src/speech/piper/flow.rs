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

//! VITS's normalising flow (`flow`), run in reverse at inference: prior samples `z_p`
//! `[F, 192]` to the decoder's latents `[F, 192]`.
//!
//! ```text
//! for fi in 6, 4, 2, 0:                       flows.{fi + 1} is a Flip
//!     z      = flip(z)                        reverse the channel order
//!     x0, x1 = z[:, :96], z[:, 96:]
//!     h      = pre(x0)                        96 -> 192, width 1
//!     out    = 0
//!     for i in 0..4:                          WaveNet, width 5, dilation 1
//!         a   = gate(in_layers[i](h))         192 -> 384 -> tanh(a) * sigmoid(b)
//!         rs  = res_skip_layers[i](a)         192 -> 384 (the last: 192, all skip)
//!         h   = h + rs[:, :192]               (not after the last)
//!         out = out + rs[:, 192:]
//!     x1     = x1 - post(out)                 192 -> 96, width 1 (mean-only coupling)
//!     z      = concat(x0, x1)
//! ```
//!
//! No data moves for the flips or the split: the builder tracks which physical channel holds
//! each logical one and folds that into `pre`'s and `post`'s weights. `post` writes all 192
//! channels, zero on `x0`'s, negated, added to `z`. `res_skip` splits into two convolutions,
//! each adding to its own running sum, so a coupling is 1 + 4 * 4 launches (the gate is one).

use anyhow::{Result, ensure};
use teeny_core::graph::{CustomData, SymTensor};

use super::kernels::{Conv1d, Conv1dOp, GateOp};
use super::weights::{Prepared, Voice, pack_conv};

/// The flow's shape, read from a voice's weights.
#[derive(Clone, Debug)]
pub struct FlowConfig {
    /// Latent channels (192); each coupling transforms half.
    pub channels: usize,
    /// WaveNet width (192).
    pub hidden: usize,
    /// WaveNet's kernel width (5).
    pub width: usize,
    /// WaveNet layers per coupling (4).
    pub layers: usize,
    /// The couplings' indices in `flow.flows`, in checkpoint order (0, 2, 4, 6).
    pub couplings: Vec<usize>,
}

impl FlowConfig {
    pub fn from_voice(voice: &Voice) -> Result<Self> {
        let mut couplings = Vec::new();
        let mut fi = 0;
        while voice.has(&format!("flow.flows.{fi}.pre.weight")) {
            couplings.push(fi);
            fi += 2;
        }
        ensure!(
            !couplings.is_empty(),
            "voice {}: no flow couplings",
            voice.name
        );
        let pre = voice.shape("flow.flows.0.pre.weight")?; // [hidden, half, 1]
        let inl = voice.shape("flow.flows.0.enc.in_layers.0.weight")?; // [2 hidden, hidden, K]
        let mut layers = 0;
        while voice.has(&format!("flow.flows.0.enc.in_layers.{layers}.weight")) {
            layers += 1;
        }
        ensure!(
            !voice.has("flow.flows.0.post.weight")
                || voice.shape("flow.flows.0.post.weight")?[0] == pre[1],
            "voice {}: only mean-only couplings are ported",
            voice.name
        );
        Ok(Self {
            channels: 2 * pre[1],
            hidden: pre[0],
            width: inl[2],
            layers,
            couplings,
        })
    }
}

fn conv(x: &SymTensor, conv: Conv1d, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(CustomData::new(Conv1dOp::<f32>::new(conv)), others, None)
        .named(name.to_string())
}

/// Records the reverse flow on `z_p` (`[F, channels]`), with the weights it rearranged.
pub fn build_flow(
    cfg: &FlowConfig,
    voice: &Voice,
    z_p: &SymTensor,
) -> Result<(SymTensor, Prepared)> {
    let (c, half, hid) = (cfg.channels, cfg.channels / 2, cfg.hidden);
    let mut prepared = Prepared::new();
    // perm[l] = the physical channel holding logical channel l.
    let mut perm: Vec<usize> = (0..c).collect();
    let mut z = z_p.clone();
    for &fi in cfg.couplings.iter().rev() {
        perm = (0..c).map(|l| perm[c - 1 - l]).collect();
        let p = format!("flow.flows.{fi}");

        // pre reads x0's physical channels: w[0, perm[l], co] = pre[co, l, 0].
        let (w, [_, w_in, _]) = voice.conv_raw(&format!("{p}.pre.weight"))?;
        let mut logical = vec![usize::MAX; c];
        for (l, &ph) in perm.iter().enumerate() {
            logical[ph] = l;
        }
        prepared.insert(
            format!("{p}.pre.weight"),
            pack_conv(1, c, hid, |_, ci, co| {
                if logical[ci] < half {
                    w[co * w_in + logical[ci]]
                } else {
                    0.0
                }
            }),
        );
        let mut h = conv(&z, Conv1d::new(c, hid, 1, 1), &[], &format!("{p}.pre"));

        let mut out: Option<SymTensor> = None;
        for i in 0..cfg.layers {
            let e = format!("{p}.enc");
            let x_in = conv(
                &h,
                Conv1d::new(hid, 2 * hid, cfg.width, 1),
                &[],
                &format!("{e}.in_layers.{i}"),
            );
            let acts = x_in.record_custom(CustomData::new(GateOp::<f32>::new(hid)), &[], None);
            let (rs, [rs_out, rs_in, _]) =
                voice.conv_raw(&format!("{e}.res_skip_layers.{i}.weight"))?;
            let rs_b = voice.tensor(
                &format!("{e}.res_skip_layers.{i}.bias"),
                super::weights::Layout::AsIs,
            )?;
            let last = i + 1 == cfg.layers;
            let skip_from = if last { 0 } else { hid };
            ensure!(
                rs_out == skip_from + hid,
                "{e}.res_skip_layers.{i}: {rs_out} outputs"
            );
            if !last {
                let name = format!("{e}.res_skip_layers.{i}.res");
                prepared.insert(
                    format!("{name}.weight"),
                    pack_conv(1, rs_in, hid, |_, ci, co| rs[co * rs_in + ci]),
                );
                prepared.insert(format!("{name}.bias"), rs_b[..hid].to_vec());
                h = conv(&acts, Conv1d::new(hid, hid, 1, 1).add(), &[&h], &name);
            }
            let name = format!("{e}.res_skip_layers.{i}.skip");
            prepared.insert(
                format!("{name}.weight"),
                pack_conv(1, rs_in, hid, |_, ci, co| rs[(skip_from + co) * rs_in + ci]),
            );
            prepared.insert(format!("{name}.bias"), rs_b[skip_from..].to_vec());
            out = Some(match &out {
                None => conv(&acts, Conv1d::new(hid, hid, 1, 1), &[], &name),
                Some(acc) => conv(&acts, Conv1d::new(hid, hid, 1, 1).add(), &[acc], &name),
            });
        }

        // post writes -m into x1's physical channels and 0 elsewhere, added to z.
        let (w, [_, w_in, _]) = voice.conv_raw(&format!("{p}.post.weight"))?;
        let b = voice.tensor(&format!("{p}.post.bias"), super::weights::Layout::AsIs)?;
        prepared.insert(
            format!("{p}.post.weight"),
            pack_conv(1, hid, c, |_, ci, co| {
                if logical[co] >= half {
                    -w[(logical[co] - half) * w_in + ci]
                } else {
                    0.0
                }
            }),
        );
        prepared.insert(
            format!("{p}.post.bias"),
            (0..c)
                .map(|co| {
                    if logical[co] >= half {
                        -b[logical[co] - half]
                    } else {
                        0.0
                    }
                })
                .collect(),
        );
        z = conv(
            out.as_ref().expect("at least one layer"),
            Conv1d::new(hid, c, 1, 1).add(),
            &[&z],
            &format!("{p}.post"),
        );
    }
    ensure!(
        perm.iter().enumerate().all(|(l, &ph)| l == ph),
        "the flow ends with its channels permuted"
    );
    Ok((z, prepared))
}
