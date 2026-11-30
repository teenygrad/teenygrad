# Running teeny-llm models

How to run a `teeny-llm` model with the `chat` example, on CUDA or on a RISC-V RVV board. Each
model lives in `teeny_llm::models::<family>` behind a cargo feature with the family's name, and
needs a backend feature with it: `cuda` (the default) or `riscv` (`qemu` runs RISC-V under QEMU).
A model's own kernels are in its module; the ones models share (attention, linear, RoPE, last
row) are in `teeny_llm::kernels`. [Supported models](#supported-models) lists the models, with
what each needs and how fast it runs.

The commands below take the model from two shell variables. Set them for the model you want, as
its section under [Supported models](#supported-models) shows:

```bash
MODEL=functiongemma3     # the cargo feature, and the `--model` tag
MODEL_DIR=...            # the folder with the model's weights, tokenizer and config
MODEL_FILES=(...)        # the files in MODEL_DIR a board needs
```

## On a CUDA machine

```bash
cargo run --release -p teeny-llm --example chat -- --model $MODEL
```

The weights come from the model's snapshot in the local Hugging Face cache; `--model-dir
<folder>` points at another copy. That is an interactive chat (`--mode chat`, the default).
`--mode tool --prompt "..."` answers a single tool-calling request instead and prints the function
calls the model chooses.

## On a RISC-V board (SpacemiT K3)

The board needs nothing installed beyond glibc: no Rust, no `teenyc`. Everything is built on an
x86-64 Linux host, including every kernel, and copied over. To check the measurements in
[Supported models](#supported-models), see [reproducing-results.md](reproducing-results.md).

### 1. Host prerequisites (once)

Packaging and deploying go through [cargo-teeny](https://github.com/teenygrad/cargo-teeny) 0.1.5
or later (earlier versions cannot find teenygrad's members, which the workspace lists as globs).
It cross-compiles with `cross`, so it needs Docker; see its README for the rest.

```bash
cargo install cargo-teeny
cargo teeny install-toolchain      # teenyc, the kernel compiler
```

Then download the model's weights and set `MODEL`, `MODEL_DIR` and `MODEL_FILES`, as its
section under [Supported models](#supported-models) describes.

### 2. SSH access to the board

`cargo teeny deploy` copies over rsync and ssh, so `ssh <board> true` should work without a
password prompt (a key without a passphrase, or one loaded with `ssh-add`). Below, `board` is
your ssh alias for it.

### 3. Package, deploy and start the chat

From the workspace root, package the `chat` example for the K3. This cross-compiles it for
`riscv64gc-unknown-linux-gnu` and compiles every kernel for the board's capability on the host,
into `dist/$MODEL-k3` (`bin/`, `cache/`, `conf/`, `data/`):

```bash
cargo teeny package --target spacemit-k3 -p teeny-llm --example chat \
  --no-default-features --features $MODEL,riscv --dest dist/$MODEL-k3
```

`package` builds the kernels by running the example on the host with `--device riscv --options
capability=spacemit-k3 --cache-dir <dest>/cache`, which compiles the model's step graphs without
loading the weights. The kernels take the token count and context length at launch, so the
package serves any `--context` and `--chunk`. The `riscv-rvv` profile targets other RVV 1.0
boards.

Copy the model's files (`MODEL_FILES`) into `data/model`, deploy, and start the chat with
`teenyc` disabled, so a missing kernel fails loudly instead of trying to compile:

```bash
mkdir -p dist/$MODEL-k3/data/model
for f in "${MODEL_FILES[@]}"; do cp -L "$MODEL_DIR/$f" dist/$MODEL-k3/data/model/; done
cargo teeny deploy --package dist/$MODEL-k3 --host board --dest teeny-llm-chat
ssh -t board "cd teeny-llm-chat && TEENYC_PATH=/nonexistent/teenyc TEENYC_CACHE_DIR=\$PWD/cache TEENYC_CAPABILITY=spacemit-k3 bin/chat --model $MODEL --model-dir data/model"
```

`deploy` only copies files the board does not have yet; pass `--overwrite` after a rebuild. Chat
flags go after `--model-dir`, for example `--context 2048 --max-tokens 256`.

### 4. Using the chat

Type a request. When the model calls a tool, the chat prints the call. A model may come with demo
tools the chat runs for real (its section says which); for your own tools (`--tools <file.json>`,
OpenAI style), or with `--manual-tools`, you play the tool: type its result at the `<tool>
result>` prompt and the model answers from it. `/reset` starts a new conversation and `/quit`
exits.

After each reply the chat prints its speed:

```text
[18 new prompt tokens in 1.48 s (12.1 tokens/s); first token after 1.48 s; 12 tokens out at 4.8 tokens/s (4.4 decode); context 251/1024]
```

- **prompt tokens/s**: how fast the new part of the prompt is processed;
- **first token after**: the wait before the reply starts appearing;
- **decode**: the streaming speed, one token per step after the first.

### Threads and cores

Each kernel launch spreads its program ids over a pool of threads, one per available core;
`TEENY_RISCV_THREADS=<n>` overrides the count. By default a chat runs on the K3's 8 X100 cores.

#### The A100 AI cores

The K3's other 8 cores (CPUs 8–15) are A100 "AI" cores: in-order, 1.8 GHz, 1024-bit vectors.
Processes start on the X100 cores, and `taskset -c 8-15` fails with "Invalid argument". To move
a process there, write its pid to SpacemiT's `/proc/set_ai_thread`; its children inherit it:

```bash
ssh -t board "cd teeny-llm-chat && bash -c 'echo \$\$ > /proc/set_ai_thread; TEENYC_PATH=/nonexistent/teenyc TEENYC_CACHE_DIR=\$PWD/cache TEENYC_CAPABILITY=spacemit-k3 exec bin/chat --model $MODEL --model-dir data/model'"
```

The answers are the same, but slower. Kernels are compiled for 128-bit vectors and f32, which
uses a quarter of the A100's 1024-bit registers and none of its IME matrix unit; that is where the
A100 would have to gain. So the X100 cores stay the default.

#### All 16 cores in one chat

`TEENY_RISCV_AI_THREADS=<n>` moves the launcher pool's last `n` threads to the A100 cores at
startup, so one chat uses both clusters; slower A100 threads simply take fewer chunks of work:

```bash
ssh -t board "cd teeny-llm-chat && TEENY_RISCV_THREADS=16 TEENY_RISCV_AI_THREADS=8 TEENYC_PATH=/nonexistent/teenyc TEENYC_CACHE_DIR=\$PWD/cache TEENYC_CAPABILITY=spacemit-k3 bin/chat --model $MODEL --model-dir data/model"
```

Both clusters share one memory bus (about 21 GB/s for either alone, 24 GB/s together), and decode
reads every weight for every token, so extra cores help decode only a little.

## teenyc issues found along the way

Five teenyc bugs shaped the RISC-V kernels (found while bringing up `functiongemma3`). Each has a
workaround in place, or is fixed upstream (the toolchain installed by `cargo teeny
install-toolchain`) as noted.

| # | Bug | Where it bit | Workaround |
|---|---|---|---|
| 1 | Two loops in a row in one kernel crash the RISC-V codegen (`codegen_goto: target bbN not in basic_blocks`, a rustc ICE) | attention with separate cache and new-key loops | one loop with masked cache and new-key loads |
| 2 | No `>>` or `&` on `i32` in kernels (`no implementation for i32 >> {integer}`) | branch-free `max(x, 0)` | the host computes the window start (`LO`) |
| 3 | `T::cast(.., bitcast = true)` emitted `arith.sitofp`, a numeric conversion, not a bit cast | expanding BF16 weights to f32 | **fixed** in teenyc 1.100.0 (`b59c418f8b4`, 2026-11-24): a bitcast emits `tt.bitcast`, and `<<`, `>>` and `^` work on tensors. BF16 weights are still dropped until teenygrad can monomorphise kernels for f16/bf16 (teenygrad-35vc.16); 16-bit integer weights with row scales work but are lossy and gained little |
| 4 | A loop nested in another is silently dropped (the MLIR keeps only the outer loop, so results are zero) | a linear kernel looping over rows | program ids numbered down the rows (`linear4_rows_forward`) |
| 5 | `for j in a..b` runs `b` iterations starting at `a` (the trip count ignores the start) | attention past the 512-token window: NaN logits, `<pad>` output | loop from 0 and add the start |

Bugs 1, 4 and 5 were seen with `TEENYC_CAPABILITY=spacemit-k3`; the CUDA build of the same
kernels compiled (and, for 5, ran) correctly. Kernels are also compiled for the minimum RVV width
(`zvl128b`) whatever the capability, which is why 16-lane linear blocks beat 128.

## Supported models

| Model | Feature and `--model` tag | Module | Backends |
|---|---|---|---|
| [FunctionGemma](#functiongemma3) (Gemma 3 270M) | `functiongemma3` (`functiongemma3:270m`) | `models::functiongemma` | CUDA, RISC-V RVV |

### functiongemma3

[`google/functiongemma-270m-it`](https://huggingface.co/google/functiongemma-270m-it): Gemma 3
270M fine-tuned for function calling. Its own kernels (scaled embedding, RMSNorm, gated
tanh-GELU) are in `teeny_llm::models::functiongemma`. It is the default model, and on by default
with CUDA.

**Weights.** The model is gated on Hugging Face: accept its licence on the model page, then
download it. It lands in `~/.cache/huggingface/hub`:

```bash
pip install -U huggingface_hub
huggingface-cli login
huggingface-cli download google/functiongemma-270m-it
MODEL=functiongemma3
MODEL_DIR=$(ls -d ~/.cache/huggingface/hub/models--google--functiongemma-270m-it/snapshots/* | head -1)
MODEL_FILES=(config.json model.safetensors tokenizer.json chat_template.jinja special_tokens_map.json)
```

The files for a board come to about 540 MB.

**Demo tools.** Without `--tools`, the chat declares three tools and runs them for real:
`get_weather` fetches current conditions from [Open-Meteo](https://open-meteo.com) (needs `curl`
and internet on the board; the city names you ask about go to open-meteo.com), `set_timer` counts
down and prints when it is done, and `send_message` appends the message to
`~/functiongemma-outbox.txt` (there is no messaging service to send through). Each call and its
result are printed.

**Tracing.** `TEENY_GEMMA_TRACE=1` prints every kernel's time and each step's total.

#### Speed on a SpacemiT K3

With all 8 X100 cores (the default):

| | First turn (209-token prompt with tool declarations) | Follow-up turn |
|---|---|---|
| Prompt | 66.7 tokens/s | 36.1 tokens/s |
| First token after | 3.1 s | 0.53 s |
| Decode | 11.3 tokens/s | 11.3 tokens/s |

How it got there (first-turn prompt / first token / decode):

| Change | Prompt | First token after | Decode |
|---|---|---|---|
| Start: 128-lane linear blocks, 256-lane softmax state | 18.9 tokens/s | 11.0 s | 4.5 tokens/s |
| 16-lane linear blocks on RISC-V (no register spills) | 25.4 tokens/s | 8.2 s | 5.1 tokens/s |
| Attention: one-element softmax state, window bounds | 34.9 tokens/s | 6.0 s | 6.5 tokens/s |
| Linear weights reused from cache across a chunk's rows | 43.5 tokens/s | 4.8 s | 6.5 tokens/s |
| Persistent launcher thread pool (no thread start per kernel) | 66.7 tokens/s | 3.1 s | 11.3 tokens/s |

A decode step now takes about 90 ms. Before the thread pool, `TEENY_GEMMA_TRACE=1` showed lm_head
at 42 ms, attention at 14 ms and host-side copies at 22 ms of a 170 ms step; a step launches about
390 kernels, and starting threads for each was most of the rest.

**Thread count.** Measured with 128-lane blocks and no pool (board load average about 2, so
rough):

| Threads | First-turn prompt | Decode | Follow-up first token after |
|---|---|---|---|
| 1 | 3.1 tokens/s | 1.3 tokens/s | 9.2 s |
| 2 | 5.8 tokens/s | 2.3 tokens/s | 4.9 s |
| 4 | 11.2 tokens/s | 3.8 tokens/s | 2.6 s |
| 8 | 18.7 tokens/s | 4.4 tokens/s | 1.75 s |

Prompt processing scales almost linearly; decode levels off past 4 threads.

**A100 cores** (8 threads each, before the thread pool):

| | X100 | A100 |
|---|---|---|
| First-turn prompt | 43.5 tokens/s | 13.9 tokens/s |
| First token after | 4.8 s | 14.9 s |
| Decode | 6.5 tokens/s | 3.1 tokens/s |
| Decode step with `TEENY_GEMMA_TRACE=1`: total / attention / lm_head | 169 / 14 / 42 ms | 345 / 44 / 87 ms |

Before the attention change the A100 decoded at 0.6 tokens/s: attention took 1.5 s of its 1.8 s
step, mostly 256-lane `exp` calls, which an in-order core cannot hide.

**All 16 cores:**

| | 8 X100 cores | 16 cores (8 X100 + 8 A100) |
|---|---|---|
| First-turn prompt | 66.7 tokens/s | 61.4 tokens/s |
| First token after | 3.1 s | 3.4 s |
| Decode | 11.3 tokens/s | 12.6 tokens/s |

Decode gains about 11%; prompt processing loses a little.

[reproducing-results.md](reproducing-results.md#functiongemma3) gives the commands behind every
number above.

## License

Apache-2.0. See [LICENSE](https://github.com/teenygrad/teenygrad/blob/main/LICENSE).
