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

//! GGML's block quantisations, decoded to f32.
//!
//! Each decoder follows ggml's reference `dequantize_row_*` (`ggml-quants.c`) exactly,
//! so the values match what llama.cpp computes with. Mixed-precision GGUFs typically use
//! the K-quants for dense matrices and the IQ codebooks for MoE experts.

use half::f16;

use super::iq_tables::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};

/// The super-block every K-quant and IQ type is cut into.
const QK_K: usize = 256;

/// A GGML tensor type this reader decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// 32-bit floats.
    F32,
    /// IEEE half floats.
    F16,
    /// bfloat16.
    BF16,
    /// Blocks of 32: five-bit values with an f16 scale and minimum.
    Q5_1,
    /// Blocks of 32: int8 values with an f16 scale.
    Q8_0,
    /// Super-blocks of 256: four-bit values, six-bit sub-block scales and minimums.
    Q4K,
    /// Super-blocks of 256: Q4_K with a fifth bit per value.
    Q5K,
    /// Super-blocks of 256: six-bit values, int8 scales per 16.
    Q6K,
    /// Super-blocks of 256: a 1024-entry codebook of eight magnitudes, with signs.
    IQ2S,
    /// Super-blocks of 256: a 256-entry codebook of four magnitudes, with signs.
    IQ3XXS,
    /// Super-blocks of 256: a 512-entry codebook of four magnitudes, with signs.
    IQ3S,
    /// Super-blocks of 256: IQ4's non-linear values, six-bit sub-block scales.
    IQ4XS,
    /// Blocks of 32: IQ4's non-linear values with an f16 scale.
    IQ4NL,
}

impl Kind {
    /// The kind of GGML type number `id`.
    ///
    /// # Errors
    /// If this reader does not decode the type.
    pub fn from_ggml(id: u32) -> anyhow::Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            18 => Self::IQ3XXS,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            other => anyhow::bail!("GGML type {other} is not supported"),
        })
    }

    /// Elements per block and bytes per block.
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (QK_K, 144),
            Self::Q5K => (QK_K, 176),
            Self::Q6K => (QK_K, 210),
            Self::IQ2S => (QK_K, 82),
            Self::IQ3XXS => (QK_K, 98),
            Self::IQ3S => (QK_K, 110),
            Self::IQ4XS => (QK_K, 136),
            Self::IQ4NL => (32, 18),
        }
    }

    /// The bytes holding `n` elements, which must fill whole blocks.
    pub fn bytes(self, n: usize) -> anyhow::Result<usize> {
        let (elems, bytes) = self.block();
        anyhow::ensure!(
            n.is_multiple_of(elems),
            "{n} elements do not fill {self:?} blocks of {elems}"
        );
        Ok(n / elems * bytes)
    }
}

/// IQ3_S's codebook: 512 entries of four magnitudes, one a byte.
pub fn iq3s_grid() -> &'static [u32; 512] {
    &IQ3S_GRID
}

/// IQ3_XXS's codebook: 256 entries of four magnitudes, one a byte.
pub fn iq3xxs_grid() -> &'static [u32; 256] {
    &IQ3XXS_GRID
}

/// IQ4_NL's and IQ4_XS's sixteen non-linear values.
pub fn iq4nl_values() -> &'static [i8; 16] {
    &KVALUES_IQ4NL
}

fn half(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Decodes `raw`, whole blocks of `kind`, appending the values to `out`.
pub fn decode(kind: Kind, raw: &[u8], out: &mut Vec<f32>) {
    let (elems, bytes) = kind.block();
    out.reserve(raw.len() / bytes * elems);
    match kind {
        Kind::F32 => out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        ),
        Kind::F16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32()),
        ),
        Kind::BF16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32()),
        ),
        _ => {
            let block = match kind {
                Kind::Q5_1 => q5_1,
                Kind::Q8_0 => q8_0,
                Kind::Q4K => q4_k,
                Kind::Q5K => q5_k,
                Kind::Q6K => q6_k,
                Kind::IQ2S => iq2_s,
                Kind::IQ3XXS => iq3_xxs,
                Kind::IQ3S => iq3_s,
                Kind::IQ4XS => iq4_xs,
                Kind::IQ4NL => iq4_nl,
                Kind::F32 | Kind::F16 | Kind::BF16 => unreachable!(),
            };
            let start = out.len();
            out.resize(start + raw.len() / bytes * elems, 0.0);
            for (x, y) in raw
                .chunks_exact(bytes)
                .zip(out[start..].chunks_exact_mut(elems))
            {
                block(x, y);
            }
        }
    }
}

/// `x`: d, m (f16), qh (u32), qs[16].
fn q5_1(x: &[u8], y: &mut [f32]) {
    let (d, m) = (half(x, 0), half(x, 2));
    let qh = u32::from_le_bytes(x[4..8].try_into().unwrap());
    let qs = &x[8..24];
    for j in 0..16 {
        let h0 = (((qh >> j) << 4) & 0x10) as u8;
        let h1 = ((qh >> (j + 12)) & 0x10) as u8;
        y[j] = f32::from((qs[j] & 0x0f) | h0) * d + m;
        y[j + 16] = f32::from((qs[j] >> 4) | h1) * d + m;
    }
}

/// `x`: d (f16), qs[32] (i8).
fn q8_0(x: &[u8], y: &mut [f32]) {
    let d = half(x, 0);
    for (v, &q) in y.iter_mut().zip(&x[2..34]) {
        *v = f32::from(q as i8) * d;
    }
}

/// The six-bit scale and min of sub-block `j` in a Q4_K or Q5_K's packed twelve bytes.
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    let (d, m) = if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    };
    (f32::from(d), f32::from(m))
}

/// `x`: d, dmin (f16), scales[12], qs[128].
fn q4_k(x: &[u8], y: &mut [f32]) {
    let (d, min) = (half(x, 0), half(x, 2));
    let scales = &x[4..16];
    for (n, (q, y)) in x[16..144]
        .as_chunks::<32>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<64>().0)
        .enumerate()
    {
        let (s1, m1) = scale_min_k4(2 * n, scales);
        let (s2, m2) = scale_min_k4(2 * n + 1, scales);
        for l in 0..32 {
            y[l] = d * s1 * f32::from(q[l] & 0x0f) - min * m1;
            y[l + 32] = d * s2 * f32::from(q[l] >> 4) - min * m2;
        }
    }
}

/// `x`: d, dmin (f16), scales[12], qh[32], qs[128].
fn q5_k(x: &[u8], y: &mut [f32]) {
    let (d, min) = (half(x, 0), half(x, 2));
    let scales = &x[4..16];
    let qh = &x[16..48];
    for (n, (q, y)) in x[48..176]
        .as_chunks::<32>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<64>().0)
        .enumerate()
    {
        let (s1, m1) = scale_min_k4(2 * n, scales);
        let (s2, m2) = scale_min_k4(2 * n + 1, scales);
        let (u1, u2) = (1u8 << (2 * n), 2u8 << (2 * n));
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            let h2 = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            y[l] = d * s1 * (f32::from(q[l] & 0x0f) + h1) - min * m1;
            y[l + 32] = d * s2 * (f32::from(q[l] >> 4) + h2) - min * m2;
        }
    }
}

/// `x`: ql[128], qh[64], scales[16] (i8), d (f16).
fn q6_k(x: &[u8], y: &mut [f32]) {
    let d = half(x, 208);
    for n in 0..2 {
        let ql = &x[64 * n..];
        let qh = &x[128 + 32 * n..];
        let sc = &x[192 + 8 * n..];
        let y = &mut y[128 * n..];
        for l in 0..32 {
            let is = l / 16;
            let q = |lo: u8, shift: u32| f32::from((lo | (((qh[l] >> shift) & 3) << 4)) as i8 - 32);
            let s = |k: usize| d * f32::from(sc[is + k] as i8);
            y[l] = s(0) * q(ql[l] & 0x0f, 0);
            y[l + 32] = s(2) * q(ql[l + 32] & 0x0f, 2);
            y[l + 64] = s(4) * q(ql[l] >> 4, 4);
            y[l + 96] = s(6) * q(ql[l + 32] >> 4, 6);
        }
    }
}

/// The `j`th byte of a codebook entry, as ggml reads it through a `uint8_t *`.
fn grid_byte(entry: u64, j: usize) -> f32 {
    f32::from((entry >> (8 * j)) as u8)
}

fn sign(bits: u8, j: usize) -> f32 {
    if bits & (1 << j) != 0 { -1.0 } else { 1.0 }
}

/// `x`: d (f16), qs[64], qh[8], scales[8]; the signs are the second half of `qs`'s
/// 64 bytes as ggml lays it out (`qs + QK_K/8`), within the same 64.
fn iq2_s(x: &[u8], y: &mut [f32]) {
    let d = half(x, 0);
    let qs = &x[2..66];
    let qh = &x[66..74];
    let scales = &x[74..82];
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + f32::from(scales[ib32] & 0x0f)) * 0.25,
            d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let index =
                usize::from(qs[4 * ib32 + l]) | ((usize::from(qh[ib32]) << (8 - 2 * l)) & 0x300);
            let signs = qs[32 + 4 * ib32 + l];
            let grid = IQ2S_GRID[index];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = db[l / 2] * grid_byte(grid, j) * sign(signs, j);
            }
        }
    }
}

/// `x`: d (f16), qs[64] grid indices, then 8 u32 of seven-bit sign indices and a scale.
fn iq3_xxs(x: &[u8], y: &mut [f32]) {
    let d = half(x, 0);
    let qs = &x[2..66];
    let aux = &x[66..98];
    for ib32 in 0..8 {
        let a = u32::from_le_bytes(aux[4 * ib32..4 * ib32 + 4].try_into().unwrap());
        let db = d * (0.5 + (a >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
            let g1 = u64::from(IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l])]);
            let g2 = u64::from(IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l + 1])]);
            let y = &mut y[32 * ib32 + 8 * l..];
            for j in 0..4 {
                y[j] = db * grid_byte(g1, j) * sign(signs, j);
                y[j + 4] = db * grid_byte(g2, j) * sign(signs, j + 4);
            }
        }
    }
}

/// `x`: d (f16), qs[64], qh[8], signs[32], scales[4].
fn iq3_s(x: &[u8], y: &mut [f32]) {
    let d = half(x, 0);
    let qs = &x[2..66];
    let qh = &x[66..74];
    let signs = &x[74..106];
    let scales = &x[106..110];
    for ib32 in 0..8 {
        let s = scales[ib32 / 2] >> (4 * (ib32 % 2)) & 0x0f;
        let db = d * f32::from(1 + 2 * s);
        let h = usize::from(qh[ib32]);
        for l in 0..4 {
            let q = &qs[8 * ib32 + 2 * l..];
            let g1 = u64::from(IQ3S_GRID[usize::from(q[0]) | ((h << (8 - 2 * l)) & 256)]);
            let g2 = u64::from(IQ3S_GRID[usize::from(q[1]) | ((h << (7 - 2 * l)) & 256)]);
            let bits = signs[4 * ib32 + l];
            let y = &mut y[32 * ib32 + 8 * l..];
            for j in 0..4 {
                y[j] = db * grid_byte(g1, j) * sign(bits, j);
                y[j + 4] = db * grid_byte(g2, j) * sign(bits, j + 4);
            }
        }
    }
}

/// `x`: d (f16), scales_h (u16), scales_l[4], qs[128].
/// A block of 32: an f16 scale and 16 bytes of 4-bit indices into the IQ4 non-linear grid.
fn iq4_nl(x: &[u8], y: &mut [f32]) {
    let d = half(x, 0);
    let qs = &x[2..18];
    for j in 0..16 {
        y[j] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] & 0x0f)]);
        y[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
    }
}

fn iq4_xs(x: &[u8], y: &mut [f32]) {
    let d = half(x, 0);
    let scales_h = u16::from_le_bytes([x[2], x[3]]);
    let scales_l = &x[4..8];
    for ib in 0..8 {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
            | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * (ls - 32) as f32;
        let qs = &x[8 + 16 * ib..];
        let y = &mut y[32 * ib..];
        for j in 0..16 {
            y[j] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[j] & 0x0f)]);
            y[j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_sizes_match_ggml() {
        // The static_asserts in ggml-common.h, restated.
        assert_eq!(Kind::Q5_1.block().1, 2 * 2 + 4 + 16);
        assert_eq!(Kind::Q4K.block().1, 2 * 2 + 12 + QK_K / 2);
        assert_eq!(Kind::Q5K.block().1, 2 * 2 + 12 + QK_K / 2 + QK_K / 8);
        assert_eq!(Kind::Q6K.block().1, 2 + QK_K / 16 + 3 * QK_K / 4);
        assert_eq!(Kind::IQ2S.block().1, 2 + QK_K / 4 + QK_K / 16);
        assert_eq!(Kind::IQ3XXS.block().1, 2 + 3 * (QK_K / 8));
        assert_eq!(Kind::IQ3S.block().1, 2 + 13 * (QK_K / 32) + QK_K / 64);
        assert_eq!(Kind::IQ4XS.block().1, 2 + 2 + QK_K / 64 + QK_K / 2);
    }

    #[test]
    fn test_q8_0_scales_signed_bytes() {
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        b[2] = 4;
        b[3] = (-6i8) as u8;
        let mut out = Vec::new();
        decode(Kind::Q8_0, &b, &mut out);
        assert_eq!(&out[..3], &[2.0, -3.0, 0.0]);
    }

    #[test]
    fn test_iq4_xs_uses_the_nonlinear_codebook() {
        // Scale 33 - 32 = 1 in sub-block 0 (low nibble 1, high bits 2 => 0x21 = 33).
        let mut b = vec![0u8; 136];
        b[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        b[2] = 0b10; // scales_h: sub-block 0's high bits = 2
        b[4] = 0x01; // scales_l: sub-block 0's low nibble = 1
        b[8] = 0xf0; // element 0 -> code 0, element 16 -> code 15
        let mut out = Vec::new();
        decode(Kind::IQ4XS, &b, &mut out);
        assert_eq!(out[0], f32::from(KVALUES_IQ4NL[0]));
        assert_eq!(out[16], f32::from(KVALUES_IQ4NL[15]));
    }

    #[test]
    fn test_iq3_xxs_reads_grid_bytes_and_signs() {
        let mut b = vec![0u8; 98];
        b[..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        b[2] = 1; // first grid index of the first group
        // aux32 for sub-block 0: scale nibble 1 (db = 2 * 1.5 * 0.5 = 1.5), sign index 1.
        let aux: u32 = (1 << 28) | 1;
        b[66..70].copy_from_slice(&aux.to_le_bytes());
        let mut out = Vec::new();
        decode(Kind::IQ3XXS, &b, &mut out);
        let g = IQ3XXS_GRID[1];
        let s = KSIGNS_IQ2XS[1];
        for (j, &got) in out.iter().take(4).enumerate() {
            let want =
                1.5 * f32::from((g >> (8 * j)) as u8) * if s & (1 << j) != 0 { -1.0 } else { 1.0 };
            assert_eq!(got, want, "element {j}");
        }
    }
}
