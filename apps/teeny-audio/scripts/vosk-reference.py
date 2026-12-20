#!/usr/bin/env python3
"""Reference tensors for porting Vosk TTS (vosk-model-tts-ru-0.9-multi) to teenygrad.

Runs the model's ONNX graphs through ONNX Runtime on fixed Russian sentences, with both noise
levels at 0 so the result is deterministic, and saves the inputs, every stage boundary and the
audio to one safetensors file per sentence and speaker, plus a manifest. teenygrad's Vosk tests
compare each of their stages against these.

    pip install vosk-tts onnx onnxruntime safetensors numpy
    python vosk-reference.py MODEL_DIR [OUT_DIR]

MODEL_DIR is the unpacked vosk-model-tts-ru-0.9-multi. OUT_DIR defaults to $VOSK_REFERENCE, else
~/models/vosk/reference. Files land in OUT_DIR/<model name>/.

Stages saved (tensor names in the safetensors files):
  text.ids          int64 [1, 5, T]   phoneme, its punctuation, in-quote, last punctuation,
                                      last sentence punctuation (vosk-tts `g2p_multistream`)
  bert.input_ids    int64 [1, W']     WordPiece ids, attention mask all ones
  bert.out          float [W', 768]   ruBert's output (`logits`: the last layer's hidden state), every token
  bert.emb, bert.layer0..9  float [W', 768]  after the embeddings' LayerNorm and after each layer
  bert.words        float [1, 768, T] the vector of each phoneme's word (the model's `bert` input)
  enc.out           float             text encoder output, before expansion to frames
  dp.raw            float [1, 1, T]   frames per phoneme before rounding (sum of sigmoids / speech rate)
  dp.durations      float [1, 1, T]   frames per phoneme (rounded and clipped)
  align.mu          float             encoder output expanded to frames
  dec.x0            float             the flow's starting point: unseeded noise times noise_level (0 here)
  dec.v0            float             the first step's guided velocity
  dec.step0, dec.step4, dec.step9     the Euler states after steps 1, 5 and 10 (of 10; each step
                                      runs the estimator twice, for classifier-free guidance)
  mel               float             the decoder's output after denormalizing (the vocoder's input)
  audio             float [S]         the waveform
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import save_file

SENTENCES = [
    "Привет! Я прочитаю этот ответ вслух.",
    "Проект использует локальную модель, поэтому данные не покидают ваш компьютер.",
    "Раз, два, три.",
    # Straight quotes exercise the in-quote stream (vosk-tts has no « » and fails on them).
    'Нашёл кое-что интересное: альбом Канье Уэста и новую пластинку "Ариран".',
]
# Front end only (ids and tokens, no audio): punctuation, quotes, dashes, stress marks, words the
# dictionary lacks. Saved to front_end.json.
FRONT_END_SENTENCES = [
    "Ну... что ж, посмотрим.",
    "Это - не то, что ты думаешь!",
    "Это — тоже тире, длинное.",
    "Кто там? Никого нет.",
    "Он сказал: \"Пойдём домой\", и ушёл.",
    "\"Да\", - ответила она. \"Конечно\".",
    "Скобки (вот такие) тоже бывают.",
    "Точка с запятой; двоеточие: и всё.",
    "Зам+ок и з+амок пишутся одинаково.",
    "Кое-где, кое-как, во-первых, во-вторых.",
    "Сверхъестественный подъезд объявил съезд.",
    "Щёлкнуть, жёлудь, чёрный, шёпот.",
    "Йогурт, ёлка, юла, яма, эхо.",
    "Флюоресцентный хрущобный бутербродище.",
    "Нашёл кое-что интересное. По свежим подборкам этого года выделяют альбомы Канье Уэста, новую пластинку Би-Ти-Эс, Мицки, а ещё много хорошего в инди-сцене - Джошуа Бернсайд, Бордс оф Канада, Пол Маккартни, Лана Дель Рей.",
    "Если хочешь, могу покопаться в твоей папке - там лежат файлы из приложения, и я посмотрю, что это за треки, прежде чем что-то советовать.",
    "А?",
    "Да!",
    "   Пробелы   по   краям   ",
    "Многоточие в конце...",
    "Вопрос и восклицание?!",
    "Тире-в-слове и тире - между словами.",
    "Тест конца строки -",
    "ПРОПИСНЫЕ БУКВЫ И Смешанные.",
    "Абракадабрыч бздынь шмяк.",
]
SPEAKERS = range(5)
STEPS_SAVED = (0, 4, 9)


def find_stages(graph: onnx.GraphProto) -> dict[str, str]:
    """Stage names to tensor names, found by module and op so a re-export resolves too."""
    nodes = {n.name: n for n in graph.node}

    def out(name: str) -> str:
        if name not in nodes:
            raise SystemExit(f"no node {name}: is this vosk-model-tts-ru-0.9-multi?")
        return nodes[name].output[0]

    stages = {
        "enc.out": out("/matcha/encoder/Add"),
        "dp.raw": out("/matcha/Mul"),
        "dp.durations": out("/matcha/Clip"),
        "align.mu": out("/matcha/Transpose_3"),
        "dec.x0": out("/matcha/decoder/Mul"),
        "mel": out("/matcha/Add"),
        "audio": graph.output[0].name,
    }
    # Per step k: Add_{2k} is the guided velocity, Add_{2k+1} the Euler update.
    stages["dec.v0"] = out("/matcha/decoder/Add")
    for k in STEPS_SAVED:
        stages[f"dec.step{k}"] = out(f"/matcha/decoder/Add_{2 * k + 1}")
    return stages


def session(model: onnx.ModelProto) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    model_dir = Path(sys.argv[1])
    out_root = Path(
        sys.argv[2] if len(sys.argv) > 2 else os.environ.get("VOSK_REFERENCE", "~/models/vosk/reference")
    ).expanduser()
    name = model_dir.name
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "multistream_v1":
        raise SystemExit(f"model_type {config.get('model_type')!r}: this script knows multistream_v1")

    from vosk_tts import Model, Synth

    vosk = Model(model_path=str(model_dir))
    synth = Synth(vosk)

    graph = onnx.load(str(model_dir / "model.onnx"))
    stages = find_stages(graph.graph)
    known = {o.name for o in graph.graph.output}
    for tensor in stages.values():
        if tensor not in known:
            graph.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
            known.add(tensor)
    tts = session(graph)
    # ruBert with each layer's output too (this export keeps 10 of its 12 layers).
    bert_graph = onnx.load(str(model_dir / "bert" / "model.onnx"))
    bert_stages = {"bert.emb": "/embeddings/LayerNorm/LayerNormalization_output_0"}
    layer = 0
    while any(n.name == f"/encoder/layer.{layer}/output/LayerNorm/LayerNormalization" for n in bert_graph.graph.node):
        bert_stages[f"bert.layer{layer}"] = f"/encoder/layer.{layer}/output/LayerNorm/LayerNormalization_output_0"
        layer += 1
    for tensor in bert_stages.values():
        bert_graph.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
    bert_sess = session(bert_graph)

    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rate = int(config["audio"]["sample_rate"])
    manifest = {
        "model": name,
        "sample_rate": rate,
        "scales": {"noise_level": 0.0, "speech_rate": 1.0, "duration_noise_level": 0.0},
        "stages": stages,
        "bert_stages": bert_stages,
        "entries": [],
    }
    for k, text in enumerate(SENTENCES):
        # The front end exactly as vosk-tts runs it (synth_audio, multistream_v1).
        text = text.strip().replace("—", "-")
        tokens = vosk.tokenizer.encode(text.replace("+", ""))
        bert_feeds = {
            "input_ids": np.array([tokens.ids], dtype=np.int64),
            "attention_mask": np.array([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([tokens.type_ids], dtype=np.int64),
        }
        bert_names = list(bert_stages)
        bert_all = bert_sess.run(["logits"] + [bert_stages[s] for s in bert_names], bert_feeds)
        bert_out = bert_all[0]
        bert_layers = {s: np.ascontiguousarray(np.asarray(v, dtype=np.float32).reshape(-1, 768)) for s, v in zip(bert_names, bert_all[1:])}
        words = synth.get_word_bert(text, nopunc=True)
        phoneme_ids, word_vectors = synth.g2p_multistream(text, words)
        # Contiguous: safetensors writes an array's memory, and a transpose is only a view.
        ids = np.ascontiguousarray(np.expand_dims(np.transpose(np.array(phoneme_ids, dtype=np.int64)), 0))
        bert_words = np.ascontiguousarray(np.expand_dims(np.transpose(np.array(word_vectors, dtype=np.float32)), 0))
        for sid in SPEAKERS:
            feeds = {
                "input": ids,
                "input_lengths": np.array([ids.shape[2]], dtype=np.int64),
                "scales": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                "sid": np.array([sid], dtype=np.int64),
                "bert": bert_words,
            }
            names = list(stages)
            results = tts.run([stages[s] for s in names], feeds)
            again = tts.run([stages["audio"]], feeds)[0]
            if not np.array_equal(again, results[names.index("audio")]):
                raise SystemExit("two runs differ: noise level 0 did not make the graph deterministic")
            tensors = {
                "text.ids": ids,
                "bert.input_ids": np.array([tokens.ids], dtype=np.int64),
                "bert.out": np.ascontiguousarray(np.asarray(bert_out, dtype=np.float32).reshape(-1, 768)),
                "bert.words": bert_words,
                **bert_layers,
            }
            tensors.update({s: np.ascontiguousarray(v) for s, v in zip(names, results)})
            file = f"sentence{k}_speaker{sid}.safetensors"
            save_file(tensors, str(out_dir / file))
            audio = tensors["audio"]
            manifest["entries"].append(
                {
                    "file": file,
                    "sentence": k,
                    "speaker": sid,
                    "text": text,
                    "phoneme_count": int(ids.shape[2]),
                    "frames": int(tensors["mel"].shape[-1]),
                    "audio_samples": int(audio.size),
                    "shapes": {s: list(v.shape) for s, v in tensors.items()},
                }
            )
            print(f"{name} sentence {k} speaker {sid}: {ids.shape[2]} phonemes -> {audio.size / rate:.2f}s audio")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # The front end alone on more text: what vosk-tts gives, or the error it raises.
    front = []
    for text in FRONT_END_SENTENCES:
        cleaned = text.strip().replace("—", "-")
        try:
            tokens = vosk.tokenizer.encode(cleaned.replace("+", "")).ids
            words = synth.get_word_bert(cleaned, nopunc=True)
            phoneme_ids, _ = synth.g2p_multistream(cleaned, words)
            front.append({"text": text, "ids": [list(map(int, p)) for p in phoneme_ids], "bert_tokens": tokens})
        except (KeyError, IndexError) as e:
            front.append({"text": text, "error": f"{type(e).__name__}: {e}"})
    (out_dir / "front_end.json").write_text(json.dumps(front, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"front end: {sum('ids' in f for f in front)} of {len(front)} texts encode")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
