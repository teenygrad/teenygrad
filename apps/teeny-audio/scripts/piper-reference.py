#!/usr/bin/env python3
"""Reference tensors for porting Piper (VITS) voices to teenygrad.

Runs a Piper voice's ONNX graph through ONNX Runtime on a few fixed sentences, with both noise
scales at 0 so the result is deterministic, and saves the input, every stage boundary and the
audio to one safetensors file per sentence, plus a manifest. teenygrad's Piper tests compare
each of their stages against these.

    pip install piper-tts onnx onnxruntime safetensors numpy
    python piper-reference.py VOICE.onnx [OUT_DIR]

OUT_DIR defaults to $PIPER_REFERENCE, else ~/models/piper/reference. Files land in
OUT_DIR/<voice name>/. The voice's .onnx.json must sit next to the .onnx.

Stages saved (tensor names in the safetensors files):
  phoneme_ids      int64 [1, T]   the input
  enc.x            float [1, 192, T]  text encoder output (before the projection)
  enc.m_p          float [1, 192, T]  prior mean
  enc.logs_p       float [1, 192, T]  prior log std
  enc.x_mask       float [1, 1, T]
  dp.logw          float [1, 1, T]    log durations from the stochastic duration predictor
  align.w_ceil     float [1, 1, T]    frames per phoneme after length scale and ceil
  align.z_p        float [1, 192, F]  prior expanded to frames (equals m_p here: no noise)
  align.y_mask     float [1, 1, F]
  flow.z           float [1, 192, F]  after the reverse flow
  dec.in           float [1, 192, F]  z * y_mask
  dec.up0..up2     float              each upsample's output (before its resblocks)
  dec.stage0..2    float              each stage's output (after its resblocks)
  audio            float [1, 1, 1, S]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import save_file

SENTENCES = {
    "ru": [
        "Привет! Я прочитаю этот ответ вслух.",
        "Проект использует локальную модель, поэтому данные не покидают ваш компьютер.",
        "Раз, два, три.",
    ],
    "en": [
        "Hello! I will read this reply out loud.",
        "The project runs a local model, so your data never leaves this computer.",
        "One, two, three.",
    ],
}


def find_stages(graph: onnx.GraphProto) -> dict[str, str]:
    """Map stage names to tensor names, found by module and op rather than by the export's
    numbering, so other voices of the same architecture resolve too."""
    nodes = list(graph.node)

    def last(prefix: str, op: str) -> str:
        hits = [n for n in nodes if n.name.startswith(prefix) and n.op_type == op]
        if not hits:
            raise SystemExit(f"no {op} node under {prefix}: is this a Piper (VITS) voice?")
        return hits[-1].output[0]

    def only(pred, what: str) -> str:
        hits = [n for n in nodes if pred(n)]
        if len(hits) != 1:
            raise SystemExit(f"expected one {what}, found {len(hits)}")
        return hits[0].output[0]

    split = [n for n in nodes if n.name == "/enc_p/Split"]
    if not split:
        # Older exports name nodes `Split_2380`, not by module: only the audio can be found,
        # which is what the end-to-end test needs.
        print("no module-named nodes (an older export): saving the ids and audio only")
        return {"audio": graph.output[0].name}
    stages = {
        "enc.x": last("/enc_p/encoder/", "Mul"),
        "enc.m_p": split[0].output[0],
        "enc.logs_p": split[0].output[1],
        "enc.x_mask": last("/enc_p/", "Cast"),
        "dp.logw": [n for n in nodes if n.name == "/dp/Split"][0].output[0],
        "align.w_ceil": only(lambda n: n.op_type == "Ceil", "Ceil"),
        "flow.z": last("/flow/flows.0/", "Concat"),
        "dec.in": [n for n in nodes if n.name == "/dec/conv_pre/Conv"][0].input[0],
        "audio": graph.output[0].name,
    }
    # z_p and y_mask feed the flow from the top level.
    flow_inputs = [i for n in nodes if n.name.startswith("/flow/") for i in n.input]
    top = {o: n for n in nodes if n.name.count("/") == 1 for o in n.output}
    stages["align.z_p"] = next(i for i in flow_inputs if i in top and top[i].op_type == "Add")
    stages["align.y_mask"] = next(i for i in flow_inputs if i in top and top[i].op_type == "Cast")
    ups = [n for n in nodes if n.name.startswith("/dec/ups.") and n.op_type == "ConvTranspose"]
    for k, n in enumerate(ups):
        stages[f"dec.up{k}"] = n.output[0]
    # A stage's output is the Div that averages its resblocks (xs / num_kernels).
    divs = [n for n in nodes if n.name.startswith("/dec/") and n.op_type == "Div"]
    for k, n in enumerate(divs[: len(ups)]):
        stages[f"dec.stage{k}"] = n.output[0]
    return stages


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    voice_path = Path(sys.argv[1])
    out_root = Path(
        sys.argv[2] if len(sys.argv) > 2 else os.environ.get("PIPER_REFERENCE", "~/models/piper/reference")
    ).expanduser()
    config = json.loads(Path(f"{voice_path}.json").read_text(encoding="utf-8"))
    name = voice_path.name.removesuffix(".onnx")
    lang = config["espeak"]["voice"].split("-")[0]
    if lang not in SENTENCES:
        raise SystemExit(f"no test sentences for language {lang!r}")

    model = onnx.load(str(voice_path))
    stages = find_stages(model.graph)
    known = {o.name for o in model.graph.output}
    for tensor in stages.values():
        if tensor not in known:
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
            known.add(tensor)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])

    from piper_tts import PiperVoice

    voice = PiperVoice.load(voice_path)
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    length_scale = float(config["inference"].get("length_scale", 1.0))
    manifest = {
        "voice": name,
        "sample_rate": config["audio"]["sample_rate"],
        "scales": {"noise_scale": 0.0, "length_scale": length_scale, "noise_w": 0.0},
        "stages": stages,
        "sentences": [],
    }
    for k, text in enumerate(SENTENCES[lang]):
        phonemes = [p for sentence in voice.phonemize(text) for p in sentence]
        ids = voice.phonemes_to_ids(phonemes)
        feeds = {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": np.array([0.0, length_scale, 0.0], dtype=np.float32),
        }
        names = list(stages)
        results = sess.run([stages[s] for s in names], feeds)
        again = sess.run([stages["audio"]], feeds)[0]
        if not np.array_equal(again, results[names.index("audio")]):
            raise SystemExit("two runs differ: the noise scales did not make the graph deterministic")
        tensors = {"phoneme_ids": feeds["input"]}
        tensors.update({s: np.ascontiguousarray(v) for s, v in zip(names, results)})
        file = f"sentence{k}.safetensors"
        save_file(tensors, str(out_dir / file))
        audio = tensors["audio"]
        manifest["sentences"].append(
            {
                "file": file,
                "text": text,
                "phonemes": "".join(phonemes),
                "phoneme_count": len(ids),
                "frames": int(tensors["align.y_mask"].shape[-1]) if "align.y_mask" in tensors else None,
                "audio_samples": int(audio.size),
                "shapes": {s: list(v.shape) for s, v in tensors.items()},
            }
        )
        print(f"{name} sentence {k}: {len(ids)} phonemes -> {audio.size / manifest['sample_rate']:.2f}s audio")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
