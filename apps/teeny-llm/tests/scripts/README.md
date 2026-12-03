# Inkling-2 reference scripts

These scripts produce the data the Inkling-2 tests compare the engine against. They run the
model's `transformers` modules (`models/inkling2_loop`, in the Inkling-2 build of
`transformers`), so the kernels are checked against code we did not write. If the port and
its test were written from the same reading of the model, a mistake in that reading would
pass unnoticed.

Every script reads the checkpoint folder from `INKLING2_MODEL_DIR`.

| Script | Writes | Read by |
|---|---|---|
| `inkling2-gen-reference.py <out dir>` | `tests/fixtures/reference/inkling2-reference.{json,bin}`: small random weights, inputs and expected outputs. Only `config.json` is read from the checkpoint. | `test_inkling2_reference.rs`, in a normal `cargo test` |
| `inkling2-ref-layer.py [layer] [token]` | `/tmp/inkling2-ref-layer<N>.bin` and its intermediates (`.attn_norm`, `.q`, `.bias`, ...), from the real weights | the ignored per-layer tests in `test_inkling2_model.rs` |
| `inkling2-ref-model.py [layer] [tokens]` | `/tmp/inkling2-ref-full.bin`: the logits from `transformers`' own `TextModel.forward` | the ignored whole-model test |
| `inkling2-ref-full.py [layer] [tokens]` | the same logits from a hand-written loop, plus `.trace.bin` (every layer execution's output) and the cross-pass message dumps | the same test, which uses the trace to name the first layer that diverges |

The two whole-model scripts work as a pair. `ref-model` is the ground truth for the logits.
`ref-full` can trace where a mismatch starts, because it runs the layers itself.

Only `gen-reference`'s output is committed. The other three need the 20 GB checkpoint, and
are for debugging the port by hand: run the script, then run the test with `--ignored`. Set
`INKLING2_TRACE=<file>` on the test to compare traces layer by layer.
