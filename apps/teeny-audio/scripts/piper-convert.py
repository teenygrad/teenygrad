#!/usr/bin/env python3
"""Convert a Piper (VITS) voice from ONNX to safetensors for teenygrad.

    pip install onnx safetensors numpy
    python piper-convert.py VOICE.onnx [OUT_DIR]

Writes OUT_DIR/<voice>.safetensors (float32 weights under their PyTorch module names) and copies
<voice>.onnx.json next to it as <voice>.json. OUT_DIR defaults to ~/models/piper.

Piper's exports already fold weight norm, so the weights are plain. Most initializers keep their
module names (`dec.ups.0.weight`); the exporter renames some to `onnx::Conv_8168`, and those are
named after the layer that uses them (`/flow/flows.6/enc/in_layers.0/Conv` input 1 ->
`flow.flows.6.enc.in_layers.0.weight`). Folded values named after a node keep that node's
module and op (`/dp/flows.0/Exp_output_0` -> `dp.flows.0.exp`, the duration flow's exp(logs)).
Shape constants, scalar hyperparameters and the unused `sid` table are dropped.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

SLOT = {1: "weight", 2: "bias"}


def module_name(node_name: str) -> str:
    """'/flow/flows.6/enc/in_layers.0/Conv' -> 'flow.flows.6.enc.in_layers.0'"""
    parts = node_name.strip("/").split("/")
    return ".".join(parts[:-1])


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "~/models/piper").expanduser()
    name = src.name.removesuffix(".onnx")
    graph = onnx.load(str(src)).graph

    consumers: dict[str, list[tuple[str, str, int]]] = {}
    for node in graph.node:
        for slot, tensor in enumerate(node.input):
            consumers.setdefault(tensor, []).append((node.name, node.op_type, slot))

    # Older exports name nodes `Conv_5288`; a weight left `onnx::Conv_8864` is then named after the
    # bias its node also takes (`flow.flows.6.enc.in_layers.0.bias` -> `...in_layers.0`).
    named_inputs = {node.name: list(node.input) for node in graph.node}

    def sibling_module(node_name: str) -> str:
        for tensor in named_inputs.get(node_name, []):
            if tensor.endswith(".bias") and not tensor.startswith("onnx::"):
                return tensor.removesuffix(".bias")
        return ""

    producer = {out: node for node in graph.node for out in node.output}
    node_outputs = {node.name: list(node.output) for node in graph.node}

    def affine_scale(name: str) -> str:
        """`X.exp` when `name` multiplies the output of a node that subtracts `X.m`."""
        for node in graph.node:
            if node.op_type != "Mul" or name not in node.input:
                continue
            for other in node.input:
                src = producer.get(other)
                if src is not None and src.op_type == "Sub":
                    for t in src.input:
                        if t.endswith(".m") and not t.startswith("onnx::"):
                            return f"{t.removesuffix('.m')}.exp"
        return ""

    tensors: dict[str, np.ndarray] = {}
    skipped = 0
    for init in graph.initializer:
        value = numpy_helper.to_array(init)
        gathers = [n for n, op, s in consumers.get(init.name, []) if op == "Gather" and s == 0]
        if gathers and value.ndim == 2:
            # An embedding table, whatever the exporter named it (Piper's phoneme table is
            # `sid`): `/enc_p/emb/Gather` -> `enc_p.emb.weight`.
            # Older exports name nodes `Gather_6`, with no module path: the table is the encoder's.
            key = f"{module_name(gathers[0]) or 'enc_p.emb'}.weight"
            if key in tensors:
                raise SystemExit(f"two initializers map to {key}")
            tensors[key] = np.ascontiguousarray(value.astype(np.float32))
            continue
        if init.name == "sid" or init.name.isdigit():
            skipped += 1  # a shape constant
            continue
        if init.name.startswith("/"):
            # A value the exporter folded and named after its node. Only float tensors with
            # more than one value are parameters (e.g. `/dp/flows.0/Exp_output_0`, the duration
            # flow's exp(logs)); the rest are shapes and hyperparameters the code knows.
            if value.dtype.kind != "f" or value.size < 2:
                skipped += 1
                continue
            op = init.name.rsplit("/", 1)[1].removesuffix("_output_0").lower()
            key = f"{module_name(init.name)}.{op}"
        elif not init.name.startswith("onnx::"):
            key = init.name
        else:
            uses = consumers.get(init.name, [])
            weighted = [(n, op, s) for n, op, s in uses if op in ("Conv", "ConvTranspose", "MatMul", "Gemm") and s in SLOT]
            # Older exports leave the duration flow's exp(logs) unnamed: `(x - flows.0.m) * it`.
            affine = affine_scale(init.name)
            # Some exports (en_GB-cori-high, en_US-ljspeech-high) keep `logs` and take its exp at
            # run time: `(x - flows.0.m) * Exp(it)`. Fold the exp here, as other exports do.
            exps = [producer_out for n, op, s in uses if op == "Exp" for producer_out in node_outputs[n]]
            if not affine and exps:
                affine = next((a for a in map(affine_scale, exps) if a), "")
                if affine:
                    value = np.exp(value.astype(np.float32))
            if affine:
                key = affine
            elif not weighted:
                skipped += 1  # a shape constant or scalar, not a parameter
                continue
            else:
                node, op, slot = weighted[0]
                module = module_name(node) or sibling_module(node)
                if not module:
                    raise SystemExit(f"cannot name {init.name}: node {node} has no module path and no named bias")
                key = f"{module}.{SLOT[slot]}" if op != "MatMul" else f"{module}.weight"
        if key in tensors:
            raise SystemExit(f"two initializers map to {key}")
        if value.dtype != np.float32 and value.dtype.kind == "f":
            value = value.astype(np.float32)
        tensors[key] = np.ascontiguousarray(value)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / f"{name}.safetensors"), metadata={"source": src.name, "format": "piper-vits"})
    config = Path(f"{src}.json")
    shutil.copyfile(config, out_dir / f"{name}.json")
    params = sum(v.size for v in tensors.values() if v.dtype == np.float32)
    print(f"{name}: {len(tensors)} tensors, {params / 1e6:.1f}M float params, {skipped} shape constants dropped")
    print(f"wrote {out_dir / (name + '.safetensors')}")
    hp = json.loads(config.read_text(encoding="utf-8"))
    print("  sample rate", hp["audio"]["sample_rate"], "| phonemes", len(hp["phoneme_id_map"]), "| speakers", hp.get("num_speakers", 1))


if __name__ == "__main__":
    main()
