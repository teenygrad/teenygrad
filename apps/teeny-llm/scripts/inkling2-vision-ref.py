"""Ground truth for Inkling-2's vision tower, from transformers' own modules driven with
the real checkpoint weights, in f32 on the CPU.

Usage: inkling2-vision-ref.py <image> <out.bin> [checkpoint dir]

Preprocessing follows `Inkling2ImageProcessor` (written out here, since it needs
torchvision): an RGBA image is composited onto an 8-pixel checkerboard of 204 and
153, the image is padded with -1 (on the 0-255 scale) to a multiple of 40 pixels,
rescaled by 1/255, normalised by mean 0.5 and std 0.5, and cut into one 40x40 patch
per image token, in raster order.

The output file is a sequence of records, each `name\\0`, then u32 ndim, the dims as
u32, then the f32 values: `grid` (t, rows, cols), `pixels` (the patches), `embed`
(after the embeddings and the pre-layernorm), `layer0`, `layer22` (the encoder's
outputs) and `features` (the merger's, one row per image token).
"""
import glob
import json
import struct
import sys

import numpy as np
import torch
from PIL import Image
from transformers.models.inkling2 import modeling_inkling2 as M
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig

IMAGE, OUT = sys.argv[1], sys.argv[2]
DIR = sys.argv[3] if len(sys.argv) > 3 else "/home/petr/models/Inkling-2-Mini"

# ---- checkpoint access ----------------------------------------------------
HDR = {}
for f in glob.glob(f"{DIR}/*.safetensors"):
    if f.endswith("mtp.safetensors"):
        continue
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
        base = 8 + n
    for k, v in h.items():
        if k != "__metadata__":
            HDR[k] = (f, base + v["data_offsets"][0], base + v["data_offsets"][1], v["shape"], v["dtype"])


def tensor(name):
    f, a, b, shape, dt = HDR[name]
    buf = np.fromfile(f, dtype=np.uint8, count=b - a, offset=a)
    if dt == "BF16":
        arr = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F32":
        arr = buf.view(np.float32)
    else:
        raise ValueError(f"{name}: {dt}")
    return torch.from_numpy(np.ascontiguousarray(arr.reshape(shape))).float()


# Checkpoint names to the reference's, as transformers' conversion mapping renames them.
def module_name(ck):
    n = ck.replace("model.visual.", "")
    n = n.replace("backbone.embeddings.", "embeddings.")
    n = n.replace("embeddings.position_embedding", "embeddings.position_embedding.weight")
    n = n.replace("backbone.ln_pre.", "pre_layernorm.")
    n = n.replace("backbone.layers.", "layers.")
    n = n.replace("proj_in.", "merger.linear_1.").replace("proj_out.", "merger.linear_2.")
    for a, b in [(".ln_1.", ".layernorm_before."), (".ln_2.", ".layernorm_after."), (".mlp.c_fc.", ".mlp.fc1."),
                 (".mlp.c_proj.", ".mlp.fc2."), (".ls_1.gamma", ".lambda_1"), (".ls_2.gamma", ".lambda_2")]:
        n = n.replace(a, b)
    return n


cfg_json = json.load(open(f"{DIR}/config.json"))
cfg = Inkling2VisionConfig(**cfg_json["vision_config"])
cfg._attn_implementation = "eager"
model = M.Inkling2VisionModel(cfg).float().eval()
state = {module_name(k): tensor(k) for k in HDR if k.startswith("model.visual.")}
missing, unexpected = model.load_state_dict(state, strict=False)
missing = [m for m in missing if "inv_freq" not in m]
assert not missing and not unexpected, (missing, unexpected)

# ---- preprocessing, as Inkling2ImageProcessor ------------------------------
img = Image.open(IMAGE)
rgba = img.convert("RGBA") if img.has_transparency_data else None
if rgba is not None:
    a = np.asarray(rgba, dtype=np.int32)
    h, w = a.shape[:2]
    rows = np.arange(h)[:, None] // 8
    cols = np.arange(w)[None, :] // 8
    bg = np.where((rows + cols) % 2 == 0, 204, 153)[..., None]
    alpha = a[..., 3:4]
    rgb = ((a[..., :3] * alpha + bg * (255 - alpha) + 127) // 255).astype(np.float32)
else:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
H, W = rgb.shape[:2]
rows, cols = -(-H // 40), -(-W // 40)
padded = np.full((rows * 40, cols * 40, 3), -1.0, dtype=np.float32)
padded[:H, :W] = rgb
x = (padded / 255.0 - 0.5) / 0.5
# [rows, 40, cols, 40, 3] -> [rows, cols, 40, 40, 3] -> one patch a token
pixels = x.reshape(rows, 40, cols, 40, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, 40, 40, 3)
grid = torch.tensor([[1, rows, cols]])

# ---- the tower, with the intermediate states kept -------------------------
stages = {}
model.pre_layernorm.register_forward_hook(lambda m, i, o: stages.__setitem__("embed", o.detach().clone()))
model.layers[0].register_forward_hook(lambda m, i, o: stages.__setitem__("layer0", o.detach().clone()))
model.layers[-1].register_forward_hook(lambda m, i, o: stages.__setitem__("layer22", o.detach().clone()))
with torch.no_grad():
    out = model(pixel_values=torch.from_numpy(np.ascontiguousarray(pixels)), image_grid_thw=grid)
features = out.pooler_output

with open(OUT, "wb") as fh:
    def record(name, arr):
        arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        fh.write(name.encode() + b"\0")
        fh.write(struct.pack("<I", arr.ndim))
        fh.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
        fh.write(arr.tobytes())

    record("grid", np.array([1, rows, cols], dtype=np.float32))
    record("pixels", pixels)
    for k in ("embed", "layer0", "layer22"):
        record(k, stages[k].numpy())
    record("features", features.numpy())
print(f"{IMAGE}: {W}x{H} -> {rows}x{cols} tokens; features {tuple(features.shape)} -> {OUT}")
