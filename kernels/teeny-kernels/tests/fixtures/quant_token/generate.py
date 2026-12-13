"""Fixture for test_quant_token.rs: per-token absmax int8 quantisation.

Writes x.bin (11 rows of 112 f32), q.bin (the int8 values, as f32) and s.bin (a scale a row).
Row 2 is all zeros; row 3's largest value is its last, past the kernel's last whole block;
row 4 is tiny. The 11 rows are a whole tile of 8 and a part of one.
"""

import pathlib

import torch

M, K = 11, 112
here = pathlib.Path(__file__).parent

torch.manual_seed(383)
x = torch.randn(M, K)
x[1] *= 1e3
x[2] = 0
x[3, K - 1] = -9.5
x[4] *= 1e-20

s = x.abs().amax(dim=1) / 127
v = x / torch.where(s > 0, s, torch.ones_like(s))[:, None]
# No value sits on a half, where rounding modes differ.
assert ((v - v.trunc()).abs() - 0.5).abs().min() > 1e-4
q = v.round()
assert q.abs().amax(dim=1).tolist() == [127, 127, 0] + [127] * 8

for name, t in [("x", x), ("q", q), ("s", s)]:
    t.numpy().astype("<f4").tofile(here / f"{name}.bin")
