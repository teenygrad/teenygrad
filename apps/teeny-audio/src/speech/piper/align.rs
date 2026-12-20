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

//! VITS's alignment, on the host: phoneme durations, and the prior stretched over frames.
//!
//! ```text
//! w_ceil[t] = ceil(exp(logw[t]) * length_scale)          frames per phoneme
//! F         = max(1, sum(w_ceil))
//! z_p[f]    = m_p[t] + noise[f] * exp(logs_p[t]) * noise_scale, for the phoneme t covering f
//! ```
//!
//! It sits between the two compiled graphs (phonemes to durations, frames to audio) because
//! `F` is only known once the durations are: it is `T` floats in and `F * 192` out, small next
//! to either graph.

/// Frames per phoneme: `ceil(exp(logw) * length_scale)`.
pub fn durations(logw: &[f32], length_scale: f32) -> Vec<usize> {
    logw.iter()
        .map(|&l| (l.exp() * length_scale).ceil().max(0.0) as usize)
        .collect()
}

/// `z_p` (`[F, hidden]`, time-major) from the encoder's statistics (`[T, 2 * hidden]`, mean
/// then log std per row) and the durations; `noise` gives one N(0, 1) sample per value.
pub fn expand_prior(
    stats: &[f32],
    hidden: usize,
    durations: &[usize],
    noise_scale: f32,
    mut noise: impl FnMut() -> f32,
) -> Vec<f32> {
    assert_eq!(
        stats.len(),
        durations.len() * 2 * hidden,
        "stats are [T, 2 * hidden]"
    );
    let frames = durations.iter().sum::<usize>().max(1);
    let mut z = Vec::with_capacity(frames * hidden);
    for (t, &n) in durations.iter().enumerate() {
        let row = &stats[t * 2 * hidden..(t + 1) * 2 * hidden];
        for _ in 0..n {
            for c in 0..hidden {
                let v = row[c];
                z.push(if noise_scale == 0.0 {
                    v
                } else {
                    v + noise() * row[hidden + c].exp() * noise_scale
                });
            }
        }
    }
    z.resize(frames * hidden, 0.0); // the empty sentence: one silent frame
    z
}
