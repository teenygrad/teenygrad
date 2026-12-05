#!/usr/bin/env python3
"""Convert a Vosk TTS model (vosk-model-tts-ru-0.9-multi) from ONNX to safetensors for teenygrad.

    pip install onnx safetensors numpy
    python vosk-convert.py MODEL_DIR [OUT_DIR]

Writes OUT_DIR/<model>.safetensors (the speech graph: Matcha encoder, duration predictor,
flow-matching decoder and Vocos vocoder) and OUT_DIR/<model>.bert.safetensors (ruBert-base),
float32 under their PyTorch module names, and copies config.json, the pronunciation dictionary and
BERT's vocab.txt next to them. OUT_DIR defaults to ~/models/vosk.

Most initializers keep their module names. The exporter renames some to `onnx::MatMul_42309`;
those are named after the node that uses them (`/backbone/convnext.0/pwconv1/MatMul` input 1 ->
`vocoder.backbone.convnext.0.pwconv1.weight`, stored as ONNX lays it out, [in, out]). The two
constants that denormalize the mel (`/matcha/Mul_5`, `/matcha/Add`) become `matcha.mel.std` and
`matcha.mel.mean`. Shape constants are dropped.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

# Module paths the exporter gives nodes, to the parameter prefix the checkpoint uses.
NODE_PREFIX = {"backbone": "vocoder.backbone", "head": "vocoder.head"}
SLOT = {1: "weight", 2: "bias"}
# Constants applied to the decoder's output before the vocoder: mel * std + mean.
NAMED_BY_NODE = {"/matcha/Mul_5": "matcha.mel.std", "/matcha/Add": "matcha.mel.mean"}


def module_name(node_name: str) -> str:
    """'/backbone/convnext.0/pwconv1/MatMul' -> 'vocoder.backbone.convnext.0.pwconv1'"""
    parts = node_name.strip("/").split("/")[:-1]
    if parts and parts[0] in NODE_PREFIX:
        parts[0] = NODE_PREFIX[parts[0]]
    # Unrolled copies of a module are numbered (`cond_proj.4_19`, `estimator_3`): one set of weights.
    parts = [re.sub(r"_\d+$", "", p) for p in parts]
    return ".".join(parts)


def convert(graph: onnx.GraphProto) -> tuple[dict[str, np.ndarray], int]:
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for tensor in node.input:
            consumers.setdefault(tensor, []).append(node)
    tensors: dict[str, np.ndarray] = {}
    skipped = 0
    for init in graph.initializer:
        value = numpy_helper.to_array(init)
        if init.name.startswith("/") or init.name.isdigit() or (value.dtype.kind != "f" and value.ndim == 0):
            skipped += 1
            continue
        if not init.name.startswith("onnx::"):
            key = init.name
        else:
            uses = consumers.get(init.name, [])
            named = [NAMED_BY_NODE[n.name] for n in uses if n.name in NAMED_BY_NODE]
            weighted = [
                (n, list(n.input).index(init.name))
                for n in uses
                if n.op_type in ("MatMul", "Gemm", "Conv", "ConvTranspose") and list(n.input).index(init.name) in SLOT
            ]
            if named:
                key = named[0]
            elif weighted:
                node, slot = weighted[0]
                key = f"{module_name(node.name)}.{SLOT[slot]}"
            elif value.dtype.kind == "f" and value.size > 1:
                raise SystemExit(f"cannot name {init.name} {list(value.shape)}: used by {[n.name for n in uses]}")
            else:
                skipped += 1  # a scalar or shape constant
                continue
        if key in tensors:
            if np.array_equal(tensors[key], value):
                continue  # the same weight shared by unrolled copies
            raise SystemExit(f"two different initializers map to {key}")
        if value.dtype.kind == "f":
            value = value.astype(np.float32)
        tensors[key] = np.ascontiguousarray(value)
    return tensors, skipped


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    model_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "~/models/vosk").expanduser()
    name = model_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, src, dst in [
        ("speech", model_dir / "model.onnx", out_dir / f"{name}.safetensors"),
        ("bert", model_dir / "bert" / "model.onnx", out_dir / f"{name}.bert.safetensors"),
    ]:
        tensors, skipped = convert(onnx.load(str(src)).graph)
        save_file(tensors, str(dst), metadata={"source": f"{name}/{src.relative_to(model_dir).as_posix()}", "format": f"vosk-{part}"})
        params = sum(v.size for v in tensors.values() if v.dtype == np.float32)
        print(f"{part}: {len(tensors)} tensors, {params / 1e6:.1f}M float params, {skipped} constants dropped -> {dst}")
    shutil.copyfile(model_dir / "config.json", out_dir / f"{name}.json")
    shutil.copyfile(model_dir / "dictionary", out_dir / f"{name}.dictionary")
    shutil.copyfile(model_dir / "bert" / "vocab.txt", out_dir / f"{name}.bert-vocab.txt")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    print("  sample rate", config["audio"]["sample_rate"], "| phonemes", len(config["phoneme_id_map"]), "| model_type", config.get("model_type"))


if __name__ == "__main__":
    main()
