"""Fixture for test_linear_w8a8.rs: an f32 linear, which its int8 form must approximate.

Writes x.bin (11 rows of 112), w.bin (24 rows of 112), b.bin (24) and y.bin (x w + b).
Row 5 of x is all zeros. 11 rows and 24 outputs are whole tiles of 8 and, for x, a part of one.
"""

import pathlib

import torch

M, N, K = 11, 24, 112
here = pathlib.Path(__file__).parent

torch.manual_seed(384)
x = torch.randn(M, K)
x[5] = 0
w = torch.randn(N, K) * torch.logspace(-2, 1, N)[:, None]
b = torch.randn(N)
y = torch.nn.functional.linear(x.double(), w.double(), b.double()).float()

for name, t in [("x", x), ("w", w), ("b", b), ("y", y)]:
    t.numpy().astype("<f4").tofile(here / f"{name}.bin")
