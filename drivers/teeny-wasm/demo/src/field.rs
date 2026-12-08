//! The SiL site's SDF1 neural field format, and its forward pass in plain Rust.

/// The kernel's layer widths: inputs padded to `D_IN`, a single distance padded to `D_OUT`.
pub const D_IN: usize = 64;
pub const D_HID: usize = 64;
pub const D_OUT: usize = 16;

pub struct Layer {
    pub inputs: usize,
    pub outputs: usize,
    /// `outputs` × `inputs`, row-major.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

pub struct Field {
    pub bands: usize,
    pub layers: Vec<Layer>,
}

fn f16(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m != 0.0 { f32::NAN } else { s * f32::INFINITY },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

impl Field {
    /// Header `SDF1`, u32 bands, u32 layer count, (inputs, outputs) per layer, then each layer's
    /// weights and biases as f16, all little-endian.
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if b.get(..4) != Some(b"SDF1") {
            return Err("not an SDF1 file".into());
        }
        let u32_at = |at: usize| -> Result<usize, String> {
            b.get(at..at + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize)
                .ok_or_else(|| format!("SDF1 truncated at byte {at}"))
        };
        let bands = u32_at(4)?;
        let n = u32_at(8)?;
        let mut at = 12 + 8 * n;
        let mut take = |k: usize| -> Result<Vec<f32>, String> {
            let s = b.get(at..at + 2 * k).ok_or_else(|| format!("SDF1 truncated at byte {at}"))?;
            at += 2 * k;
            Ok(s.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect())
        };
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            let (inputs, outputs) = (u32_at(12 + 8 * i)?, u32_at(16 + 8 * i)?);
            let w = take(inputs * outputs)?;
            let bias = take(outputs)?;
            layers.push(Layer { inputs, outputs, w, b: bias });
        }
        Ok(Self { bands, layers })
    }

    /// The position and its sin/cos features at `bands` octaves.
    pub fn encode(&self, p: &[f32; 3]) -> Vec<f32> {
        let mut out = p.to_vec();
        let mut f = std::f32::consts::PI;
        for _ in 0..self.bands {
            for &x in p {
                out.push((x * f).sin());
                out.push((x * f).cos());
            }
            f *= 2.0;
        }
        out
    }

    /// The forward pass: tanh between layers, the distance is the last layer's first output.
    pub fn eval(&self, x: &[f32]) -> f32 {
        let mut a = x.to_vec();
        let last = self.layers.len() - 1;
        for (li, l) in self.layers.iter().enumerate() {
            a = (0..l.outputs)
                .map(|o| {
                    let s = l.b[o] + l.w[o * l.inputs..][..l.inputs].iter().zip(&a).map(|(w, x)| w * x).sum::<f32>();
                    if li == last { s } else { s.tanh() }
                })
                .collect();
        }
        a[0]
    }

    /// Each layer's weights transposed to `[K, N]` and zero-padded to the kernel's widths, then
    /// its padded bias: w0, b0, w1, b1, ...
    #[allow(dead_code)]
    pub fn padded_layers(&self) -> Vec<Vec<f32>> {
        let dims = [(D_IN, D_HID), (D_HID, D_HID), (D_HID, D_HID), (D_HID, D_OUT)];
        self.layers
            .iter()
            .zip(dims)
            .flat_map(|(l, (kp, np))| {
                let mut w = vec![0.0; kp * np];
                for o in 0..l.outputs {
                    for k in 0..l.inputs {
                        w[k * np + o] = l.w[o * l.inputs + k];
                    }
                }
                let mut b = vec![0.0; np];
                b[..l.outputs].copy_from_slice(&l.b);
                [w, b]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_parse_and_fit_the_kernel() {
        for b in [&include_bytes!("../fields/model.sdf")[..], include_bytes!("../fields/chip.sdf"), include_bytes!("../fields/terrain.sdf")] {
            let f = Field::parse(b).unwrap();
            assert_eq!(f.layers.len(), 4);
            assert!(f.encode(&[0.0; 3]).len() <= D_IN);
            assert!(f.eval(&f.encode(&[0.1, 0.2, 0.3])).is_finite());
        }
    }
}
