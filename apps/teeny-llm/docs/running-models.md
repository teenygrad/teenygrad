# Running teeny-llm models

How to run a `teeny-llm` model with the `chat` example, on CUDA or on a RISC-V RVV board. Each
model lives in `teeny_llm::models::<family>` behind a cargo feature with the family's name, and
needs a backend feature with it: `cuda` (the default) or `riscv` (`qemu` runs RISC-V under QEMU).
A model's own kernels are in its module; the ones models share (attention, linear, RoPE, last
row) are in `teeny_llm::kernels`. [Supported models](#supported-models) lists the models, with
what each needs and how fast it runs, and [Reproducing the results](#reproducing-the-results) has
a section per piece of hardware on how those numbers were measured.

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
[Supported models](#supported-models), see [Reproducing the results](#spacemit-k3).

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

## Supported models

| Model | Feature and `--model` tag | Module | Backends |
|---|---|---|---|
| [FunctionGemma](#functiongemma3) (Gemma 3 270M) | `functiongemma3` (`functiongemma3:270m`) | `models::functiongemma` | CUDA, RISC-V RVV |
| [Inkling-2-Mini](#inkling2) (looped MoE, 22B) | `inkling2` (`inkling2:mini`) | `models::inkling2` | RISC-V RVV |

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

#### Tool calling

Outside the terminal chat, FunctionGemma's function calling is served through teeny-llm's chat
API (`ChatModel`), and so by `teeny-api` as OpenAI-style function calling on
`/v1/chat/completions`. The request's `tools` go into the model's chat template, and so do earlier
assistant `tool_calls` and `tool` results, so a conversation can run over several turns. Each call
the model makes comes back as a `tool_calls` entry with `finish_reason: "tool_calls"`, streamed as
one delta per complete call.

| Request feature | Supported |
|---|---|
| Function tools | yes |
| Several calls in one turn | yes; `parallel_tool_calls: false` stops after the first |
| `tool_choice: "auto"` (the default) and `"none"` | yes |
| `tool_choice` with `allowed_tools` | yes; the model is shown only the allowed tools |
| `tool_choice: "required"` or a named function | no: refused, the model decides for itself |
| `strict: true` | no: arguments are not checked against the schema |
| Custom (non-function) tools | no |

`tool_choice: "none"` and `allowed_tools` work by changing which tools the model sees, not by
constraining what it generates. When only one function is offered, a call that leaves out its
name is taken to be that function.

For example, with `teeny-api` serving the model:

```bash
cargo run --release -p teeny-api --features functiongemma3,cuda -- --model functiongemma3 --port 8000

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "functiongemma3",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{"type": "function", "function": {
      "name": "get_weather",
      "description": "Get the current weather in a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }}]
  }'
```

The reply's message has a `tool_calls` entry for `get_weather` with arguments `{"city": "Paris"}`
(`id` and timing fields vary). To let the model answer, send the conversation back with the
assistant's message as it came and the tool's result after it, keeping the same `tools`:

```json
"messages": [
  {"role": "user", "content": "What is the weather in Paris?"},
  {"role": "assistant", "tool_calls": [{"id": "<the call's id>", "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
  {"role": "tool", "tool_call_id": "<the call's id>", "content": "sunny, 21C"}
]
```

The model's KV cache keeps the earlier turn, so the second request only processes what is new.
`"stream": true` streams both replies as server-sent events.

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

[Reproducing the results](#reproducing-the-results) gives the commands behind every number above.

### inkling2

[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a
looped mixture-of-experts model. Its 24 decoder layers include twelve that run three times over the
same weights, so a token costs 48 layer executions. Each layer's feed-forward picks 8 of 128 experts.
The experts are quantised, NVFP4 in layers 0-19 and MXFP8 in 20-23, and the kernels decode them
inside the matmul. Only the text path runs. The module docs of `teeny_llm::models::inkling2`
describe the model and how the engine walks it.

It targets RISC-V only, and differs from FunctionGemma in three ways:

- **Build flags.** `functiongemma3` and `cuda` are default features, so every build and test takes
  `--no-default-features --features inkling2,riscv` (or `inkling2,qemu`).
- **Its own chat example.** That's `inkling2`, not `chat`, and it doesn't take cargo-teeny's
  ahead-of-time flags yet, so `cargo teeny package` can't package it for a board.
- **A teenyc with `tt.gather`.** Its NVFP4 expert kernels need the lowering from
  [teenygrad/teeny#62](https://github.com/teenygrad/teeny/pull/62). Until a teenyc release includes
  it, build teenyc from that branch and point `TEENYC_PATH` at it.

**Weights.** Download the checkpoint, then convert it once. Loading the shipped checkpoint expands
bf16 and repacks and folds the quantised tensors at every start. The converter does that ahead of
time, keeping only the tensors the text model reads; two more passes add compact int8 and byte-scale
tensors, which take a K3's load from about 60 s to 12 s:

```bash
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir ~/models/Inkling-2-Mini
F="--no-default-features --features inkling2,riscv"
cargo run --release -p teeny-llm $F --example inkling2_convert -- \
  --model ~/models/Inkling-2-Mini --out ~/models/Inkling-2-Mini-converted
cargo run --release -p teeny-llm $F --example inkling2_convert -- \
  --model ~/models/Inkling-2-Mini-converted --add-int8
cargo run --release -p teeny-llm $F --example inkling2_convert -- \
  --model ~/models/Inkling-2-Mini --add-compact ~/models/Inkling-2-Mini-converted
MODEL=inkling2
MODEL_DIR=~/models/Inkling-2-Mini-converted
```

About 22 GB of parameters stay resident, so a board needs 32 GB.

**The chat.** On the board, run the `inkling2` example with `--model $MODEL_DIR`, or set
`INKLING2_MODEL_DIR`:

- `--prompt "..."` answers one prompt and exits; without it the chat is interactive.
- `--effort none` asks for the least thinking. The checkpoint's template opens every reply with a
  thinking block (none, minimal, low, medium, high, xhigh, max).
- `--max-tokens` caps a reply, which otherwise runs until the model ends it.
- `--context` sets the room for the whole conversation, 1024 tokens by default (the sliding window).
- `--prompt-chunk` sets how many prompt tokens go through each step, up to 16.

`Model::Inkling2Mini` also loads through `Model::load` and serves as a `ChatModel`. That is how
teeny-api serves it over the OpenAI-compatible API, and how teeny-bench benchmarks it. Build either
with `--no-default-features --features inkling2,riscv`, and pass `--model inkling2 --model-dir
$MODEL_DIR`. Without `--model-dir` it loads the unconverted checkpoint from the Hugging Face cache,
which works but is much slower to load.

**Tracing.** `TEENY_RUNTIME_PROFILE=<file>` writes every node's accumulated time as a TSV when the
model is dropped, and `INKLING2_LOAD_TIMING=1` breaks a load down per graph. [The performance
log](inkling2-k3-performance.md#tools-added-along-the-way) lists the rest.

#### Speed on a SpacemiT K3

On the 8 X100 cores, greedy, `--effort none`:

| | |
|---|---|
| Prompt | 5.7-6.0 tokens/s |
| Decode | 3.2-3.3 tokens/s |
| Load (converted checkpoint) | 11-13 s |
| llama.cpp, same board and model | 0.42 tokens/s decode |

A token streams about 3.6 GB of weights. At the X100 cluster's 17.8 GB/s, that sets a floor near
5 tokens/s. [Inkling-2-Mini on the SpacemiT K3](inkling2-k3-performance.md) records how it got
from 0.33 tokens/s: every step, what each one bought, and what was tried and dropped.

## Reproducing the results

How the numbers in [Supported models](#supported-models) were measured, one section per piece of
hardware. Within a section the method is the same for every model, and a subsection per model
gives its commands, expected values and measurement setup. Commands run from the workspace root,
with `MODEL`, `MODEL_DIR` and `MODEL_FILES` set as at the [top](#running-teeny-llm-models).

### NVIDIA GPUs (CUDA)

Each model is checked against PyTorch in FP64: its ignored integration test compares greedy tokens
and logits with fixtures generated by a PyTorch script.

#### functiongemma3 on CUDA

Measured on x86-64 Linux with an RTX 5070 Ti. Fixtures need torch and transformers once:

```bash
python apps/teeny-llm/tests/fixtures/functiongemma/gen_reference.py --out ~/.cache/teeny-llm/fixtures/functiongemma
GEMMA_MODEL_DIR=$MODEL_DIR GEMMA_FIXTURES=~/.cache/teeny-llm/fixtures/functiongemma \
  cargo test --release -p teeny-llm --test test_functiongemma -- --ignored --nocapture
```

Expect all 24 greedy tokens to match and `worst logit difference over 24 steps: 9.3e-5`.

Tool calling over HTTP, through `teeny-api`'s router: a call, the follow-up with the tool's result
(which must reuse the KV cache), the call streamed, and `tool_choice: "required"` refused:

```bash
GEMMA_MODEL_DIR=$MODEL_DIR \
  cargo test --release -p teeny-api --features functiongemma3,cuda --test api_functiongemma -- --ignored --nocapture
```

Expect it to pass, printing the answer "The current weather in Paris is sunny, with a temperature of
21°C."

### SpacemiT K3

Below, `board` is your ssh alias for the K3.

#### Setup

Follow steps 1 and 2 of [On a RISC-V board](#on-a-risc-v-board-spacemit-k3) (host prerequisites,
the model download, passwordless ssh). Then package, deploy and try the chat once, as in step 3.
All board commands below run from `~/teeny-llm-chat` on the board. After a rebuild, deploy again
with `--overwrite`:

```bash
cargo teeny deploy --package dist/$MODEL-k3 --host board --dest teeny-llm-chat --overwrite
```

Every run on the board needs these variables. Set this on the host; the single quotes keep
`$PWD` for the board's shell to expand, and the commands below splice it in as `'"$E"'`:

```bash
E='TEENYC_PATH=/nonexistent/teenyc TEENYC_CACHE_DIR=$PWD/cache TEENYC_CAPABILITY=spacemit-k3'
```

Measure on an otherwise idle board (check `uptime`); the clusters share one memory bus, so
anything else running changes the numbers.

#### Correctness

- **The RISC-V kernels against PyTorch, under qemu:** the model's CUDA test, built with
  `--no-default-features --features $MODEL,qemu`. It looks for `qemu-riscv64` unless
  `TEENYC_QEMU_RISCV64` says otherwise.
- **Long chats on the board:** past any sliding window, against the CUDA build of the same chat.

#### Chat speed

The benchmark conversation is two turns: a question that triggers a tool call, then a fixed tool
result. `--manual-tools` keeps the tool result fixed (a live tool would change the text):

```bash
ssh board 'cd teeny-llm-chat && printf "What is the weather in Paris?\nsunny, 21C\n/quit\n" | env '"$E"' bin/chat --model '"$MODEL"' --model-dir data/model --manual-tools'
```

Each turn prints `[N new prompt tokens in … (… tokens/s); first token after … s; M tokens out at
… (… decode) …]`. The first line is the first-turn row of a model's speed table, the second the
follow-up row.

The three core setups (same command, different environment):

| Setup | Add to the environment |
|---|---|
| 8 X100 cores (default) | nothing |
| 16 cores | `TEENY_RISCV_THREADS=16 TEENY_RISCV_AI_THREADS=8` |
| 8 A100 cores only | run under `bash -c 'echo $$ > /proc/set_ai_thread; exec …'` |

To confirm where threads run, while a chat is waiting for input after its first message:

```bash
ssh board 'p=$(pgrep -n -x chat); for t in /proc/$p/task/*; do grep -h Cpus_allowed_list $t/status; done | sort | uniq -c'
```

With 16 cores expect 9 threads on `0-7` (the main thread and 8 pool threads) and 8 on `8-15`.

#### Where a decode step's time goes

A model's trace variable (`TRACE` below; its subsection names it) prints every kernel's time
(`[i/N] node … name [shape]: time`) and each step's total (`[step 1 tokens] total …`); it slows a
step somewhat. To average the one-token steps:

```bash
TRACE=TEENY_GEMMA_TRACE   # the model's trace variable
ssh board 'cd teeny-llm-chat && printf "What is the weather in Paris?\nsunny, 21C\n/quit\n" | env '"$E"' '"$TRACE"'=1 bin/chat --model '"$MODEL"' --model-dir data/model --manual-tools 2> trace.log >/dev/null; grep -c "^\[step 1 tokens\]" trace.log'
scp board:teeny-llm-chat/trace.log .
python3 - trace.log <<'PY'
import re, sys, collections
unit = {"s": 1e3, "ms": 1, "µs": 1e-3, "ns": 1e-6}
def ms(v):
    m = re.match(r"([\d.]+)(\D+)", v)
    return float(m[1]) * unit[m[2]]
steps, per_op, buf = [], collections.Counter(), []
for line in open(sys.argv[1]):
    if m := re.match(r"\[\d+/\d+\] node \d+ (\S+) .*: (\S+)$", line.strip()):
        buf.append((re.sub(r"model\.layers\.\d+\.", "layer.", m[1]), ms(m[2])))
    elif m := re.match(r"\[step (\d+) tokens\] total (\S+)", line.strip()):
        if m[1] == "1":
            steps.append(ms(m[2]))
            for k, t in buf:
                per_op[k] += t
        buf = []
n = len(steps)
print(f"{n} decode steps, {sum(steps) / n:.1f} ms each")
for k, t in per_op.most_common(8):
    print(f"  {k:40s} {t / n:7.2f} ms")
PY
```

#### Memory bandwidth

The "shared memory bus" numbers (about 21 GB/s for either cluster alone, 24 GB/s together) come
from this stand-alone program, not part of the workspace:

```rust
// bw.rs: read bandwidth with u64 loads. Usage: bw <threads> <seconds>
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (t, secs): (usize, f64) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let n = 128 << 20; // 1 GiB of u64
    let v: Vec<u64> = (0..n as u64).collect();
    let (start, mut bytes) = (Instant::now(), 0usize);
    while start.elapsed().as_secs_f64() < secs {
        std::thread::scope(|sc| {
            let hs: Vec<_> = v.chunks(n / t).map(|c| sc.spawn(move || {
                let mut x = [0u64; 8];
                for b in c.chunks_exact(8) { for i in 0..8 { x[i] ^= b[i]; } }
                x.iter().fold(0, |p, q| p ^ q)
            })).collect();
            for h in hs { std::hint::black_box(h.join().unwrap()); }
        });
        bytes += n * 8;
    }
    println!("{t} threads: {:.1} GB/s", bytes as f64 / start.elapsed().as_secs_f64() / 1e9);
}
```

```bash
rustc -O --edition 2021 --target riscv64gc-unknown-linux-gnu -C linker=riscv64-linux-gnu-gcc bw.rs -o bw && scp bw board:
ssh board './bw 8 8; bash -c "echo \$\$ > /proc/set_ai_thread; exec ./bw 8 8"'
ssh board './bw 8 12 > x.out & bash -c "echo \$\$ > /proc/set_ai_thread; exec ./bw 8 12" > a.out; wait; cat x.out a.out'
```

The first line gives the X100 and A100 clusters alone, the second both at once (add the two).

#### Temperature

To check for throttling during a run:

```bash
ssh board 'for z in 3 4 5 6; do echo "$(cat /sys/class/thermal/thermal_zone$z/type) $(( $(cat /sys/class/thermal/thermal_zone$z/temp) / 1000 )) C"; done
  echo "MHz: $(( $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) / 1000 )) / $(( $(cat /sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq) / 1000 ))"
  echo "throttle states: $(cat /sys/class/thermal/cooling_device2/cur_state) / $(cat /sys/class/thermal/cooling_device3/cur_state)"'
```

Expect 2200 / 1800 MHz and throttle states 0 / 0 (X100 / A100).

#### functiongemma3 on the K3

**Setup.** Measured on a SpacemiT K3 Pico ITX (Bianbu 4.0.4, kernel 6.18.3, 16 cores, 31 GB) from
branch `feature/functiongemma`. None of the runs throttled (72–80 °C, full clocks). The trace
variable is `TEENY_GEMMA_TRACE`.

**The RISC-V kernels against PyTorch, under qemu** (about 3 minutes for 6 steps):

```bash
TEENYC_QEMU_RISCV64=$(command -v qemu-riscv64-static) TEENYC_CAPABILITY=spacemit-k3 GEMMA_STEPS=6 \
GEMMA_MODEL_DIR=$MODEL_DIR GEMMA_FIXTURES=~/.cache/teeny-llm/fixtures/functiongemma \
CARGO_TARGET_DIR=target/qemu-test \
  cargo test --release -p teeny-llm --no-default-features --features functiongemma3,qemu \
    --test test_functiongemma -- --ignored --nocapture test_functiongemma_matches_pytorch
```

Expect 6 matching tokens and a worst difference of about 9e-5.

**Past the 512-token sliding window.** The PyTorch prompt is short, so this checks long chats: 12
turns with a fixed tool result, ending at 1007 tokens.

```bash
R='{"city":"Smolensk, Russia","conditions":"rain","humidity_percent":94,"temperature_c":2.0,"wind_kmh":14.7}'
{ for c in Smolensk Vyazma Moscow Tula Kursk Orel; do echo "What is the weather in $c?"; echo "$R"; done; echo /quit; } > long.txt
scp long.txt board:
ssh board 'cd teeny-llm-chat && env '"$E"' bin/chat --model functiongemma3 --model-dir data/model --manual-tools < ~/long.txt 2>&1 | grep -o "[0-9]* tokens out\|context [0-9]*"'
```

Expect replies of 17, 55, 17, 56, 15, 54, 16, 55, 15, 55, 16, 56 tokens and a final context of
1007, the same as the CUDA build (`target/release/examples/chat --model-dir <model folder>
--manual-tools < long.txt`). Before a teenyc fix to loop trip counts (`for j in a..b` ran `b`
iterations) the RISC-V build produced `<pad>` from the turn after 498 tokens.

**Chat speed.** Both turns of the benchmark conversation end with the same answer, "The current
weather in Paris is sunny, with a temperature of 21°C (74°F)." Expected first turn (prompt / first
token / decode):

| Setup | Expected |
|---|---|
| 8 X100 cores (default) | 66.7 tokens/s / 3.1 s / 11.3 tokens/s |
| 16 cores | 61.4 tokens/s / 3.4 s / 12.6 tokens/s |
| 8 A100 cores only | slower; see the A100 table under [functiongemma3](#functiongemma3) (measured before the thread pool) |

**The "how it got there" table.** Each row is a commit on `feature/functiongemma`; check it out,
rebuild and deploy it (as in [Setup](#setup)), and run the benchmark conversation. Those commits predate
`--model` and the `teeny-llm-chat` names: drop `--model`, and package and deploy as that commit's own
docs say.

| Row | Commit |
|---|---|
| 16-lane linear blocks on RISC-V | `39d0ab7db` |
| Attention: one-element softmax state | `46c6b2431` |
| Linear weights reused across a chunk's rows | `82f962a15` |
| Persistent launcher thread pool | `8ea096432` |

(The first row, 128-lane blocks, is the commit before `39d0ab7db`.) Commits before `03ce26907`
have no `--manual-tools` flag and always ask you for the tool result, so drop the flag there.

**Decode step breakdown.** The [trace script](#where-a-decode-steps-time-goes) with `TRACE=TEENY_GEMMA_TRACE` gives the per-kernel
figures quoted under [functiongemma3](#functiongemma3) (a step launches about
390 kernels).

#### inkling2 on the K3

**Setup.** Measured on a SpacemiT K3 (`jupiter2`: 8 X100 cores at VLEN 256, 8 A100 cores at VLEN
1024, 32 GB), confined to the X100 cores. The [performance
log](inkling2-k3-performance.md#how-the-numbers-were-taken) gives the method: prompts, token counts,
and back-to-back runs against the build before each change. Everything below needs a teenyc with
[teenygrad/teeny#62](https://github.com/teenygrad/teeny/pull/62).

**The kernels and model graphs, under qemu.** No weights needed:

```bash
F="--no-default-features --features inkling2,qemu"
cargo test -p teeny-llm $F --test test_inkling2_kernels -- --test-threads=1
TEENYC_CAPABILITY=spacemit-k3 cargo test -p teeny-llm $F --test test_inkling2_kernels -- --test-threads=1
cargo test -p teeny-llm $F --test test_inkling2_model -- --test-threads=1
```

Expect 63 kernel tests to pass with either capability, and 8 model tests (the rest need the
checkpoint and are ignored).

**Against the reference, with the checkpoint.** The ignored tests in `test_inkling2_model` compare
layers and a whole token with `transformers`' own modules, from dumps made by
`scripts/inkling2-ref-layer.py` and `scripts/inkling2-ref-model.py`. Set `INKLING2_MODEL_DIR` and run
them with `--ignored`.

**Speed.** On the board, with teeny-bench built with
`--no-default-features --features inkling2,riscv`:

```bash
teeny-bench --model inkling2:mini --model-dir $MODEL_DIR -p 64 -n 32 -r 2
```

Expect about 5.5 tokens/s for pp64, and 3.2 tokens/s for tg32 (a p50 of 314 ms a token).

## License

Apache-2.0. See [LICENSE](https://github.com/teenygrad/teenygrad/blob/main/LICENSE).
