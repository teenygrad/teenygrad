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

//! Picking each token from the logits: greedily, or by sampling with a temperature,
//! top-k, top-p and min-p, after penalties and biases.
//!
//! Thinking models decoded greedily fall into loops (Qwen's model cards warn against
//! it): with nothing random, the most likely continuation of a repeated step is the same
//! step again. So a model whose GGUF names sampling settings is sampled by default.

use std::collections::HashMap;

use crate::chat::Sampling;
use crate::gguf::Gguf;

/// Tokens whose logit is this far (in temperature-scaled units) below the best have a
/// probability under e^-25 of the best's, so they are left out before sorting: with a
/// 250k vocabulary, at most 4e-6 of the probability goes, and the sort stays small.
const TAIL: f32 = 25.0;

/// The sampling a model's GGUF recommends (llama.cpp's `general.sampling.*` keys),
/// used where a request sets nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Defaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    /// Not a GGUF key: the model's dialect sets it.
    pub presence_penalty: Option<f32>,
}

impl Defaults {
    pub fn read(g: &Gguf) -> Self {
        let f = |k: &str| {
            g.float(&format!("general.sampling.{k}"))
                .ok()
                .map(|v| v as f32)
        };
        Self {
            temperature: f("temp"),
            top_p: f("top_p"),
            top_k: g
                .usize("general.sampling.top_k")
                .ok()
                .and_then(|k| u32::try_from(k).ok()),
            min_p: f("min_p"),
            presence_penalty: None,
        }
    }

    /// Whether these sample rather than decode greedily.
    pub fn samples(&self) -> bool {
        self.temperature.is_some_and(|t| t > 0.0)
    }
}

/// How one request picks its tokens.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Params {
    /// 0 is greedy.
    pub temperature: f32,
    pub top_p: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    pub min_p: f32,
    pub presence: f32,
    pub frequency: f32,
    pub bias: Vec<(u32, f32)>,
    pub seed: Option<u64>,
}

impl Params {
    /// A request's settings, the model's defaults where it sets none.
    pub fn new(s: &Sampling, d: &Defaults) -> Self {
        let temperature = s.temperature.or(d.temperature).unwrap_or(0.0);
        // Only a sampled reply gets the model's penalty: temperature 0 stays plain greedy,
        // reproducing what it gave before.
        let presence = s
            .presence_penalty
            .or(d.presence_penalty.filter(|_| temperature > 0.0))
            .unwrap_or(0.0);
        Self {
            temperature,
            top_p: s.top_p.or(d.top_p).unwrap_or(1.0),
            top_k: s.top_k.or(d.top_k).unwrap_or(0) as usize,
            min_p: d.min_p.unwrap_or(0.0),
            presence,
            frequency: s.frequency_penalty.unwrap_or(0.0),
            bias: s.logit_bias.clone(),
            seed: s.seed,
        }
    }

    #[cfg(test)]
    pub fn greedy() -> Self {
        Self::new(&Sampling::default(), &Defaults::default())
    }
}

pub(crate) struct Sampler {
    p: Params,
    rng: u64,
}

impl Sampler {
    pub fn new(p: Params) -> Self {
        let rng = p.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0x9e37_79b9, |d| d.as_nanos() as u64)
        });
        Self { p, rng }
    }

    /// Whether every pick is the most likely token, so a draft is right exactly when
    /// the model's greedy pick matches it.
    pub fn is_greedy(&self) -> bool {
        self.p.temperature <= 0.0 && !self.adjusts()
    }

    fn adjusts(&self) -> bool {
        !self.p.bias.is_empty() || self.p.presence != 0.0 || self.p.frequency != 0.0
    }

    /// The next token after `logits`, `history` being the reply's tokens so far (what
    /// the penalties count).
    pub fn pick(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let mut adjusted;
        let logits = if self.adjusts() {
            adjusted = logits.to_vec();
            for &(t, b) in &self.p.bias {
                if let Some(x) = adjusted.get_mut(t as usize) {
                    *x += b;
                }
            }
            let mut seen: HashMap<u32, u32> = HashMap::new();
            for &t in history {
                *seen.entry(t).or_default() += 1;
            }
            for (t, n) in seen {
                if let Some(x) = adjusted.get_mut(t as usize) {
                    *x -= self.p.presence + self.p.frequency * n as f32;
                }
            }
            &adjusted[..]
        } else {
            logits
        };
        if self.p.temperature <= 0.0 {
            return argmax(logits);
        }
        let t = self.p.temperature;
        let best = logits
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let floor = best - TAIL * t;
        let mut c: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x.is_finite() && x >= floor)
            .map(|(i, &x)| (x, i as u32))
            .collect();
        if c.is_empty() {
            return argmax(logits);
        }
        let desc = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0);
        if self.p.top_k > 0 && self.p.top_k < c.len() {
            c.select_nth_unstable_by(self.p.top_k - 1, desc);
            c.truncate(self.p.top_k);
        }
        c.sort_unstable_by(desc);
        let w: Vec<f64> = c
            .iter()
            .map(|&(x, _)| f64::from((x - best) / t).exp())
            .collect();
        // min-p: tokens less likely than this share of the best's.
        let min = f64::from(self.p.min_p) * w[0];
        let total: f64 = w.iter().sum();
        // top-p: the fewest most likely tokens whose probability reaches top_p.
        let mut keep = 0;
        let mut mass = 0.0;
        for &x in &w {
            if keep > 0 && (x < min || mass >= f64::from(self.p.top_p) * total) {
                break;
            }
            mass += x;
            keep += 1;
        }
        let mut r = self.uniform() * mass;
        for (i, &x) in w[..keep].iter().enumerate() {
            r -= x;
            if r < 0.0 {
                return c[i].1;
            }
        }
        c[keep - 1].1
    }

    /// Uniform in [0, 1), from splitmix64.
    fn uniform(&mut self) -> f64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub(crate) fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature: f32) -> Params {
        Params {
            temperature,
            ..Params::greedy()
        }
    }

    #[test]
    fn temperature_zero_is_argmax() {
        let mut s = Sampler::new(params(0.0));
        assert!(s.is_greedy());
        assert_eq!(s.pick(&[0.1, 3.0, 2.0], &[]), 1);
    }

    #[test]
    fn samples_follow_the_softmax() {
        let mut s = Sampler::new(Params {
            seed: Some(7),
            ..params(1.0)
        });
        // ln 3 apart: token 1 three times as likely as token 0.
        let logits = [0.0, 3f32.ln()];
        let n = 40_000;
        let ones = (0..n).filter(|_| s.pick(&logits, &[]) == 1).count();
        let share = ones as f64 / n as f64;
        assert!((share - 0.75).abs() < 0.01, "{share}");
    }

    #[test]
    fn top_k_and_top_p_cut_the_tail() {
        let logits = [5.0, 4.9, 0.0, -1.0];
        let mut k = Sampler::new(Params {
            top_k: 1,
            seed: Some(1),
            ..params(1.0)
        });
        assert!((0..200).all(|_| k.pick(&logits, &[]) == 0));
        let mut p = Sampler::new(Params {
            top_p: 0.5,
            seed: Some(2),
            ..params(1.0)
        });
        assert!((0..200).all(|_| p.pick(&logits, &[]) <= 1));
    }

    #[test]
    fn presence_penalty_moves_off_a_repeated_token() {
        let mut s = Sampler::new(Params {
            presence: 2.0,
            ..params(0.0)
        });
        assert!(!s.is_greedy());
        assert_eq!(s.pick(&[1.0, 2.0], &[]), 1);
        assert_eq!(s.pick(&[1.0, 2.0], &[1]), 0);
    }

    #[test]
    fn the_same_seed_repeats() {
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
        let run = || {
            let mut s = Sampler::new(Params {
                seed: Some(42),
                ..params(0.8)
            });
            (0..20).map(|_| s.pick(&logits, &[])).collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn request_settings_override_the_models() {
        let d = Defaults {
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: None,
            presence_penalty: Some(1.0),
        };
        let p = Params::new(
            &Sampling {
                temperature: Some(0.0),
                ..Sampling::default()
            },
            &d,
        );
        assert_eq!((p.temperature, p.top_p, p.top_k), (0.0, 0.95, 20));
        assert_eq!(p.presence, 0.0, "greedy stays plain greedy");
        assert_eq!(Params::new(&Sampling::default(), &d).presence, 1.0);
        let off = Params::new(
            &Sampling {
                presence_penalty: Some(0.0),
                ..Sampling::default()
            },
            &d,
        );
        assert_eq!(off.presence, 0.0);
        assert_eq!(Params::new(&Sampling::default(), &d).temperature, 1.0);
    }
}
