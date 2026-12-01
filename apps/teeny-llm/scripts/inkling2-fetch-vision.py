"""Fetches only Inkling-2's vision tower from the Hugging Face checkpoint, by byte range.

The checkpoint is one 19.5 GB safetensors file, of which the vision tower
(`model.visual.*`) is about 0.6 GB. This reads the file's header, fetches the
vision tensors' byte ranges, and writes them as a safetensors file of their own,
with the checkpoint's config, so `VisionTower::load` can read the folder.

Usage: inkling2-fetch-vision.py <out dir> [repo]
"""
import json
import os
import struct
import sys
import urllib.request

OUT = sys.argv[1]
REPO = sys.argv[2] if len(sys.argv) > 2 else "thinkingmachines/Inkling-2-Mini"
FILE = "model-00001-of-00001.safetensors"
URL = f"https://huggingface.co/{REPO}/resolve/main/{FILE}"

token_path = os.path.expanduser("~/.cache/huggingface/token")
headers = {}
if os.path.exists(token_path):
    headers["Authorization"] = "Bearer " + open(token_path).read().strip()


def fetch(start, end):
    """Bytes start .. end (exclusive) of the checkpoint file."""
    req = urllib.request.Request(URL, headers={**headers, "Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
    assert len(data) == end - start, (len(data), end - start)
    return data


n = struct.unpack("<Q", fetch(0, 8))[0]
header = json.loads(fetch(8, 8 + n))
base = 8 + n
visual = {k: v for k, v in header.items() if k.startswith("model.visual.")}
lo = min(v["data_offsets"][0] for v in visual.values())
hi = max(v["data_offsets"][1] for v in visual.values())
print(f"{len(visual)} vision tensors, {(hi - lo) / 1e9:.2f} GB in [{lo}, {hi}) of the data")

# The vision tensors sit together in the file, so one range holds them, with any
# others between them skipped below. Fetched in 64 MB pieces to a temporary file.
os.makedirs(OUT, exist_ok=True)
blob_path = os.path.join(OUT, ".vision.part")
with open(blob_path, "wb") as fh:
    step = 64 << 20
    for s in range(lo, hi, step):
        e = min(hi, s + step)
        fh.write(fetch(base + s, base + e))
        print(f"  {(e - lo) / 1e9:.2f} / {(hi - lo) / 1e9:.2f} GB", end="\r", flush=True)
print()

new_header, offset, order = {}, 0, sorted(visual, key=lambda k: visual[k]["data_offsets"][0])
for k in order:
    a, b = visual[k]["data_offsets"]
    new_header[k] = {"dtype": visual[k]["dtype"], "shape": visual[k]["shape"], "data_offsets": [offset, offset + b - a]}
    offset += b - a
hdr = json.dumps(new_header).encode()
hdr += b" " * ((8 - len(hdr) % 8) % 8)
with open(os.path.join(OUT, "model.safetensors"), "wb") as out, open(blob_path, "rb") as blob:
    out.write(struct.pack("<Q", len(hdr)))
    out.write(hdr)
    for k in order:
        a, b = visual[k]["data_offsets"]
        blob.seek(a - lo)
        out.write(blob.read(b - a))
os.remove(blob_path)
cfg = urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/main/config.json", headers=headers)).read()
open(os.path.join(OUT, "config.json"), "wb").write(cfg)
print(f"wrote {OUT}/model.safetensors ({offset / 1e9:.2f} GB) and config.json")
