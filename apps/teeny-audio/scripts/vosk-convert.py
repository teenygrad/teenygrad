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

The decoder's schedule is unrolled in the graph as constants; it is saved as tensors too:
`matcha.decoder.time_emb` [steps, 256] (each Euler step's sinusoidal time embedding, the input of
`time_mlp`), `matcha.decoder.dt` [steps] and `matcha.decoder.cfg` [1] (the classifier-free guidance
weight: v = v_cond + cfg * (v_cond - v_uncond), the unconditional pass using `matcha.fake_speaker`
and `matcha.fake_content`).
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


def decoder_schedule(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    """The decoder's unrolled Euler steps: time embeddings, step sizes, guidance weight."""
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in graph.node if n.op_type == "Constant"}
    consts.update({i.name: numpy_helper.to_array(i) for i in graph.initializer})
    nodes = {n.name: n for n in graph.node}
    times = [
        consts[n.input[0]].reshape(-1)
        for n in graph.node
        if n.op_type == "Gemm" and n.name.startswith("/matcha/decoder/estimator/time_mlp/layer/layer.0")
    ]
    # Each step runs the estimator twice (conditional, unconditional) at the same time.
    cond, uncond = times[0::2], times[1::2]
    if len(cond) != len(uncond) or any(not np.array_equal(a, b) for a, b in zip(cond, uncond)):
        raise SystemExit("decoder: the two passes of a step have different time embeddings")
    dts, cfgs = [], []
    for k in range(len(cond)):
        sub = nodes["/matcha/decoder/Sub" if k == 0 else f"/matcha/decoder/Sub_{k}"]
        users = [n for n in graph.node if sub.output[0] in n.input]
        cfgs.append(float(next(consts[i] for i in users[0].input if i in consts)))
        add = next(n for n in graph.node if users[0].output[0] in n.input)
        mul = next(n for n in graph.node if add.output[0] in n.input and n.op_type == "Mul")
        dts.append(float(next(consts[i] for i in mul.input if i in consts)))
    if len(set(cfgs)) != 1:
        raise SystemExit(f"decoder: guidance weights differ by step: {cfgs}")
    return {
        "matcha.decoder.time_emb": np.stack(cond).astype(np.float32),
        "matcha.decoder.dt": np.array(dts, dtype=np.float32),
        "matcha.decoder.cfg": np.array(cfgs[:1], dtype=np.float32),
    }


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
        graph = onnx.load(str(src)).graph
        tensors, skipped = convert(graph)
        if part == "speech":
            tensors.update(decoder_schedule(graph))
            print(f"  decoder: {len(tensors['matcha.decoder.dt'])} Euler steps, guidance {tensors['matcha.decoder.cfg'][0]}")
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
