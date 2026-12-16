# Running teeny-llm models

How to run a `teeny-llm` model with the `chat` example, on CUDA, on an x86_64 CPU, or on a RISC-V
RVV board. Each model lives in `teeny_llm::models::<family>` behind a cargo feature with the
family's name, and needs a backend feature with it: `cuda` (the default), `x86`, or `riscv`
(`qemu` runs RISC-V under QEMU), or `host` for whichever CPU the binary is built for.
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

## On an x86_64 CPU

```bash
cargo run --release -p teeny-llm --example chat --no-default-features \
  --features $MODEL,x86 -- --model $MODEL
```

The weights come from the local Hugging Face cache, as on CUDA. The kernels run on the machine
itself, on every core. They are compiled on first use for this CPU's own vector instructions
(AVX2, AVX-512, and AMX for matrix multiplies where the CPU has them) and cached in
`TEENYC_CACHE_DIR`, so the first start takes a while and later ones don't. The machine needs
`teenyc` (`cargo teeny install-toolchain`) to compile them. Linux only.

`--features $MODEL,host` builds the same thing without naming the architecture: it is the x86
backend in an x86_64 build and the RISC-V one in a riscv64 build. It refuses a CPU that lacks
AVX2 and FMA (or, on RISC-V, the V extension) with an error naming what is missing, where `x86`
would run there with whatever vectors the CPU has. `TEENYC_CAPABILITY=host`, and `cargo teeny
aot --device host`, mean the same detection.

`TEENYC_CAPABILITY` picks a CPU level other than this machine's: `x86-64-v3` (AVX2), `x86-64-v4`
(AVX-512), or an LLVM cpu name such as `znver4` or `sapphirerapids`. To build kernels for
another machine, use `cargo teeny aot --device x86 --options capability=x86-64-v3`. `TEENY_X86_THREADS=<n>` sets the number of threads (default: one per
core), and `TEENY_X86_SPIN_US` how long an idle thread spins before it sleeps (default 200 µs).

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
  --no-default-features --features $MODEL,riscv --model $MODEL --dest dist/$MODEL-k3
```

`package` builds the kernels by running the example on the host with `--device riscv --options
capability=spacemit-k3 --cache-dir <dest>/cache`, which compiles the model's step graphs without
loading the weights. The kernels take the token count and context length at launch, so the
package serves any `--context`. The `riscv-rvv` profile targets other RVV 1.0
boards.

`--model $MODEL` (cargo-teeny 0.1.6 and later) also runs the example on the host with
`--model $MODEL --prepare-only`, which finds the weights (or downloads them, with teeny-llm's
`download` feature), converts them if the model needs it, and puts the files loading reads in
`data/models/$MODEL/<folder>`. The folder is named by the snapshot's commit or the converter's
version; `package` prints the `--model-dir` to use. With an older cargo-teeny, copy the
`MODEL_FILES` into `data/` by hand.

Deploy, and start the chat with `teenyc` disabled, so a missing kernel fails loudly instead of
trying to compile:

```bash
cargo teeny deploy --package dist/$MODEL-k3 --host board --dest teeny-llm-chat
MODEL_DIR_ON_BOARD=$(cd dist/$MODEL-k3 && echo data/models/$MODEL/*)
ssh -t board "cd teeny-llm-chat && TEENYC_PATH=/nonexistent/teenyc TEENYC_CACHE_DIR=\$PWD/cache TEENYC_CAPABILITY=spacemit-k3 bin/chat --model $MODEL --model-dir $MODEL_DIR_ON_BOARD"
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

The answers are the same, but slower. `spacemit-k3` kernels are compiled for the X100's 256-bit
vectors and f32, which use a quarter of the A100's 1024-bit registers and none of its IME matrix
unit. So the X100 cores stay the default.

The `spacemit-k3-a100` capability compiles for the A100 alone: 1024-bit vectors, with its IME2
matrix extension available to the compiler. Its kernels give wrong results on an X100, so use it
only for a process moved to the A100 cores as above, with a cache packaged for it, or through the
`a100` core group below.

int8 kernels use the matrix unit: one int8 linear (3072x2304, 8 threads) takes 540 us for 16
tokens on the A100s, against 1,440 us with the X100s' own matrix instructions and 2,460 us for the
default linear on the X100s. Little of that reaches a whole model. Inkling-2 reads prompts 7%
faster with these linears on the A100s, but decodes 26% slower, and running all of it on the
A100s is slower still. So they are off by default; the numbers are under
[Round 2](#round-2-step-by-step).

#### Core groups

The runtime sees the K3 as units. Unit 0 is the launcher's own pool, which runs the portable
`spacemit-k3` kernels. After it come two core groups:

- `x100`, on CPUs 0–7, with kernels compiled for `spacemit-k3-x100`;
- `a100`, on CPUs 8–15, with kernels compiled for `spacemit-k3-a100`.

Each group has its own worker threads and a lead thread, and only runs kernels compiled for its
own capability. `TEENY_RISCV_GROUPS=x100:6,a100:7` sets each group's worker count, in the form
`name:workers[:capability]`.

The K3 profile packages every group's kernels next to unit 0's. `cargo teeny package` passes
`units=spacemit-k3-x100,spacemit-k3-a100`, the groups' capabilities, to the AOT step, so a
package can run any node on any unit without compiling. The group names below (`x100`, `a100`)
are the board's own, from the K3's chip table.

`TEENY_PLACE` pins nodes to a group by name pattern. For example, `TEENY_PLACE='*=a100'` runs
everything on the A100s. Each line below gave the same answer, for FunctionGemma 270M:

| `TEENY_PLACE` | Prompt | Decode |
|---|---|---|
| unset (unit 0) | 111 tok/s | 14.0 tok/s |
| `*=x100` | 66 tok/s | 6.2 tok/s |
| `*=a100` | 37 tok/s | 4.8 tok/s |

Pinning everything costs speed. Each launch hands its work to the group's lead and waits for it.
Pins exist to try a placement by hand. `TEENY_PLACEMENT=auto`, below, chooses one.

`TEENY_RISCV_AI_THREADS` mixes X100 and A100 threads in one pool. It is deprecated: use the
groups instead.

#### Placement: `off`, `sequential` and `auto`

`TEENY_PLACEMENT` says how a forward run issues its launches:

- **`off`** (the default) plans each run as it comes, on unit 0 unless a node is pinned.
- **`sequential`** lays a run out once as a schedule and replays it. A schedule holding pinned
  nodes runs each unit's nodes on that unit's own thread, at the same time as the others'.
- **`auto`** looks up a plan for the graph and its row count under the kernel cache
  (`cache/plans/`).
  - On a hit, it runs the plan.
  - On a miss, it times each kernel on each group on random inputs, within `TEENY_TUNE_BUDGET`
    seconds (60 by default). The times go into the Tune DB, `cache/tune/<fingerprint>/kernels.jsonl`.
  - It then places the nodes with HEFT and corrects for contention over two or three measured
    rounds.
  - It writes a plan only if the placed step doesn't lose to `sequential` by more than the
    noise. If it loses, it writes a plan that says `sequential`.
  - When there's no plan (the budget ran out, or a group's kernels are missing), it runs `off`
    and says why once.

Each kernel variant is checked against the reference unit's output before it can be placed.
Wider vectors sum in a different order, so a placed run can differ from `off` in the last bits.
Token-exact comparisons belong under `off`.

#### A GPU and the CPU together

A build with both `cuda` and `x86` can split one model across the GPU and the CPU, with
`teeny_runtime::split::SplitModel`. Pins name a device as well as a unit: a GPU by its number
(`cuda:0`, `cuda:1`), with `cuda` short for `cuda:0`, and a CPU by its backend (`x86`). Each
run of ops on one device compiles as an ordinary model on that device. Values pass between the
runs through host memory. FunctionGemma's `CompiledStep::new_split` runs a step this way, and
`new_split_if_faster` keeps the split only if it beats the GPU alone. The split is chosen by the
pins; `TEENY_PLACEMENT=auto` doesn't choose one yet.

`SplitDevices::open("cuda:0,cuda:1,x86")` opens the devices a list names, in order; the first is
where an op no pin matches runs. Each CUDA device has its own context, and every call for a device
makes its context current first, so a machine's GPUs can share one split. A value one GPU segment
computes and only GPU segments read stays in device memory: copied device to device on one GPU,
and between GPUs as a peer copy, direct where the GPUs allow it (NVLink or PCIe peer to peer).
`SplitModel::device_crossings` counts those. Values to and from the CPU go through host memory.

#### A memory limit per device

`TEENY_MEMORY` caps what the runtime may hold in each memory domain, such as
`TEENY_MEMORY=host:12GiB,cuda:0:8GiB` (sizes in bytes, `KiB`, `MiB`, `GiB` or `TiB`; `cuda`
alone covers every GPU). Units that share memory share the limit, as the K3's groups do. Every
model in the process counts against it.

- Loading fails before allocating anything when the weights don't fit, naming the domain, the
  limit and what is needed, by weights, inputs and padded outputs.
- A run's activations, a schedule's arena and a capture's buffers grow against the same limit,
  and fail with the same kind of error rather than an opaque one from the driver.
- Placement doesn't put weights in a domain past its limit, and plans are filed under the limits
  they were made with.
- Each GPU counts 256 MiB for its driver and runtime.

Unset, nothing is limited. For an ahead-of-time build, give the target's limit as
`memory=host:12GiB` in `--options`, once per domain; the build's models compile under it.

#### Two package passes

Tuning runs on the board, because only the board can time its cores. `cargo teeny tune` runs a
deployed package there with `TEENY_PLACEMENT=auto`. It then copies the Tune DB and the plans back
into the local package. A second package, built with `--plan`, keeps every kernel of unit 0 but
only the placed kernels of each group, and carries the plans:

```bash
# 1. Every group's kernels, deployed.
cargo teeny package --target spacemit-k3 -p teeny-llm --example chat \
  --no-default-features --features $MODEL,riscv --model $MODEL --dest dist/$MODEL-k3
cargo teeny deploy --package dist/$MODEL-k3 --host board --dest teeny-llm-chat

# 2. Tune on the board: one prompt runs the prompt and the one-token step.
MODEL_DIR_ON_BOARD=$(cd dist/$MODEL-k3 && echo data/models/$MODEL/*)
cargo teeny tune --package dist/$MODEL-k3 --host board --dest teeny-llm-chat -- \
  --model $MODEL --model-dir $MODEL_DIR_ON_BOARD --prompt "Hello" --max-tokens 4

# 3. The placed package, into a new --dest, deployed and run.
cargo teeny package --target spacemit-k3 -p teeny-llm --example chat \
  --no-default-features --features $MODEL,riscv --model $MODEL \
  --plan dist/$MODEL-k3 --dest dist/$MODEL-k3-placed
cargo teeny deploy --package dist/$MODEL-k3-placed --host board --dest teeny-llm-placed
ssh -t board "cd teeny-llm-placed && TEENY_PLACEMENT=auto TEENYC_PATH=/nonexistent/teenyc TEENYC_CACHE_DIR=\$PWD/cache bin/chat --model $MODEL --model-dir $MODEL_DIR_ON_BOARD"
```

The third step loads the plans it carries and doesn't tune. `teeny-bench` prints which plans a
run used, on its `placement:` line.

**Baseline.** Every test binary passes natively on the K3 for both capabilities, 817 tests each:
`spacemit-k3` on CPUs 0–7 and `spacemit-k3-a100` on CPUs 8–15. This is teenygrad#350.

**Measured with the IME kernels (teenygrad#385).** The goal was `pp` faster than an X100-only run
by more than the noise, with `tg` no slower. Inkling-2 with its int8 linears pinned to the A100s
meets the first half only: 5.7 against 5.3 tokens/s for prompts, 2.3 against 3.1 for decode.
`TEENY_PLACEMENT=auto` hasn't been measured with these kernels.

## Supported models

| Model | Feature and `--model` tag | Module | Backends |
|---|---|---|---|
| [FunctionGemma](#functiongemma3) (Gemma 3 270M) | `functiongemma3` (`functiongemma3:270m`) | `models::functiongemma` | CUDA, x86_64, RISC-V RVV |
| [Inkling-2-Mini](#inkling2) (looped MoE, 22B) | `inkling2` (`inkling2:mini`) | `models::inkling2` | x86_64, RISC-V RVV |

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

It targets RISC-V first, and differs from FunctionGemma in two ways:

- **Build flags.** `functiongemma3` and `cuda` are default features, so every build and test takes
  `--no-default-features --features inkling2,riscv` (or `inkling2,qemu`).
- **A teenyc with `tt.gather`.** Its NVFP4 expert kernels need the lowering from
  [teenygrad/teeny#62](https://github.com/teenygrad/teeny/pull/62), in the teenyc published on
  2026-12-01 (`1.100.0 (d92804779 2026-12-01)`) and later. `cargo teeny install-toolchain` installs
  it.

**Weights.** The shipped checkpoint needs bf16 widened and its quantised tensors repacked and
folded, and loading it does that at every start. So teeny-llm converts it once, the first time it
loads, and caches the converted copy in `~/.cache/teeny` (`$TEENY_CACHE`); every later load reads
that, which takes a K3's load from about 60 s to 12 s. The copy keeps only the text model's
tensors, plus int8 linears, E4M3 scale bytes and a bf16 embedding precomputed for the loader. It
is about 25 GB, and is converted again, into a new folder, when the converter's format changes.

Get the checkpoint into the Hugging Face cache, or anywhere with `--model-dir`:

```bash
hf download thinkingmachines/Inkling-2-Mini
MODEL=inkling2
```

Or build with the `download` feature, and the first load streams the checkpoint from the hub and
converts it as it arrives, so only the converted copy reaches the disk. The feature's TLS stack
builds C code, so boards leave it off: prepare the model on the host and copy the converted folder
across, then pass it with `--model-dir`, which loads a converted folder as it is.
`chat --model inkling2 --prepare-only` prepares it without a device (a host build for `riscv` works)
and prints the folder, then the files in it that loading reads. `cargo teeny package --model inkling2`
(cargo-teeny 0.1.6 and later) runs that and puts those files in the package's `data/models/`. Converting on the
board works too, but takes a K3 over six minutes and needs room for both copies.

About 22 GB of parameters stay resident, so a board needs 32 GB.

**The chat.** Run the `chat` example with `--model inkling2`, adding `--model-dir <folder>` for a
checkpoint outside the Hugging Face cache, original or converted. `--offline` stops a `download`
build from fetching anything.

- `--prompt "..."` answers one prompt and exits; without it the chat is interactive.
- `--effort none` asks for the least thinking: none, minimal, low, medium or high. The checkpoint's
  template opens every reply with a thinking block.
- `--max-tokens` caps a reply, which otherwise runs until the model ends it.
- `--context` sets the room for the whole conversation, 1024 tokens by default (the sliding window).
- It doesn't call tools, so `--tools`, `--manual-tools` and `--mode tool` are refused.

`chat` loads it with `Model::load` and drives it through `ChatModel`, as teeny-api serves it over the
OpenAI-compatible API and teeny-bench benchmarks it. Build any of them with
`--no-default-features --features inkling2,riscv`.

**Tracing and tools.**

- `TEENY_RUNTIME_PROFILE=<file>`: per-node-name time across all models, written as a TSV
  when a model is dropped. `TEENY_RUNTIME_TRACE` prints every node.
- `INKLING2_DUMP_SHAPES=<file>`: every compiled node's concrete shape.
- `INKLING2_LOAD_TIMING=1`: per-graph compile, read and copy time at load.
- `INKLING2_TRACE=<file>`: every layer execution's output, plus the step's token ids
  and block states, for replaying the drafter.
- `test_rolling_back_junk_tokens_matches_plain_decoding` (ignored; needs the checkpoint): generation
  through step, rollback and per-row logits matches plain decoding.
- On the board, `perf record` attributes samples to the kernel `.so` files in the kernel
  cache, which is how the MXFP8 layers and llama.cpp's hotspots were found.

#### Speed on a SpacemiT K3

How `teeny_llm::models::inkling2` went from 0.33 to 3.3 tokens/s generating, from
0.31 to 6.0 tokens/s reading a prompt, and from a 66 s to a 12 s load, on a SpacemiT K3
board (`jupiter2`: 8 X100 cores at VLEN=256 and 8 A100 "AI" cores at VLEN=1024, 32 GB).
Every step was measured on the board, and every step kept greedy output identical to
the build before it, except where a step changed the arithmetic on purpose; those
cases are called out below.

The work came in two rounds. [Round 1](#round-1-step-by-step) took generation from 0.33 to 2.3
tokens/s. [Round 2](#round-2-step-by-step) took it to 3.3,
cut loading to 12 s, and measured what the K3's second cluster and speculative decoding
can and cannot add.

On the 8 X100 cores:

| | Start (`ddd273cf5`) | Round 1 (`51bc1e695`) | Now (`ac809effa`) |
|---|---|---|---|
| Generation | 0.33 tokens/s | 2.30 tokens/s | **3.2-3.3 tokens/s** (10x) |
| Prompt | 0.31 tokens/s | 5.1 tokens/s | **5.7-6.0 tokens/s** (19x) |
| Load (converted checkpoint) | 66 s | 67 s | **11-13 s** |
| llama.cpp, same board, same model | 0.42 tokens/s | | |

How it got there, round 1 (tokens/s):

| Step | Commit | Generation | Prompt |
|---|---|---|---|
| start | `ddd273cf5` | 0.33 | 0.31 |
| softcap tile back to 1024 lanes (a correctness fix, below) | `5aa03bb29` | 0.50 | 0.43 |
| NVFP4 decode through an in-register gather | `a52510850` | 0.55 | 0.51 |
| integer NVFP4 experts | `82e2ff39c` | 1.03 | 1.00 |
| 16-row tiles | `d730c4366` | 1.11 | 1.08 |
| bf16 linear weights, two to a word | `88ad5c488` | 1.39 | 1.35 |
| spinning launch pool | `6d6b56020` | 1.53 | 1.50 |
| byte lanes for the NVFP4 experts | `997a2f422` | 1.80 | 1.74 |
| widening multiply-accumulate | `9f6ca2090` | 1.80 | 1.75 |
| rows-as-lanes MXFP8 experts | `7e672ef44` | 2.19 | 2.13 |
| experts converted to their final layout (format 2) | `99d034819` | 2.18 | 2.12 |
| KV caches passed in place | `b560f1353` | 2.34 | 2.26 |
| batched prompts, 16 tokens a step | `c15b05b86` | 2.32 | 3.61 |
| bf16 weights reused across a batch's rows | `b87d09b18` | 2.31 | 4.25 |
| one pass over each NVFP4 expert per batch | `51bc1e695` | 2.30 | 5.10 |

Round 2 (tokens/s):

| Step | Commit | Generation | Prompt | Load |
|---|---|---|---|---|
| round 1 | `51bc1e695` | 2.30 | 5.10 | 67 s |
| activation buffer pool kept across runs | `ca0977598` | 2.37 | | |
| loop controllers fused into two kernels each | `653510f32` | 2.40-2.45 | | |
| bf16 linears with output features as lanes | `fbc678667` | 2.35-2.40 | 5.7-5.8 | |
| int8 attention linears and unembedding | `2735197e8` | 2.73-2.79 | 5.8-5.9 | 77-81 s |
| int8 stored in the converted checkpoint | `4a2e30787` | 2.80 | | 60 s |
| parallel, zero-copy parameter loading | `9bf88b2b7` | 2.73-2.75 | | 26 s |
| kernel programs loaded once per thread | `799210e30` | | | 27 s (disk-bound) |
| NVFP4 scales as E4M3 bytes; bf16 embedding | `e0d05d302` | 2.98-3.01 | | 11-13 s |
| 32-lane int8 linears; 1024-token context | `655ae9ada` | 3.21-3.32 | 5.7-6.0 | |
| A100 matrix-engine linears, opt-in (`INKLING2_IME=1`) | `a4edee2ff` | 3.20 | 6.5-6.9 | |
| key/value norms and relative bias fused | `ac809effa` | 3.18-3.29 | | |

Each commit message carries its own before-and-after measurement; prompt speed is with 16-token
steps. [inkling2 on the K3](#inkling2-on-the-k3) explains each step, how the numbers were taken, and
what was tried and dropped.

**Where the time goes now.** A generated token is about 310 ms of kernel time, about 2,900 launches:

| | ms | |
|---|---|---|
| experts (NVFP4 and MXFP8) | ~140 | bandwidth, about 13.5 GB/s |
| int8 attention linears | ~65 | bandwidth, about 15-17 GB/s |
| unembedding (int8) | ~21 | |
| ~2,200 small ops | ~80 | launch- and latency-bound |

Each token streams about 3.6 GB of weights. On the X100 cluster's 17.8 GB/s that is a
floor of about 200 ms, or about 5 tokens/s with no other cost at all. The loop drives
the byte count: layers 6-17 run three times a token, so 36 of the 48 layer executions
re-read weights the same token already read. Only three things move that floor:
- fewer bytes per weight;
- more tokens per weight read (speculative decoding, which MoE routing weakens here);
- more bandwidth (the A100 cluster, which only matrix-engine kernels can use).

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
turns with a fixed tool result, ending at 1008 tokens.

```bash
R='{"city":"Smolensk, Russia","conditions":"rain","humidity_percent":94,"temperature_c":2.0,"wind_kmh":14.7}'
{ for c in Smolensk Vyazma Moscow Tula Kursk Orel; do echo "What is the weather in $c?"; echo "$R"; done; echo /quit; } > long.txt
scp long.txt board:
ssh board 'cd teeny-llm-chat && env '"$E"' bin/chat --model functiongemma3 --model-dir data/model --manual-tools < ~/long.txt 2>&1 | grep -o "[0-9]* tokens out\|context [0-9]*"'
```

Expect replies of 17, 55, 17, 56, 15, 54, 16, 55, 15, 55, 16, 56 tokens and a final context of
1008 (1007 before `chat` reported the conversation's tokens rather than the KV cache's, which
doesn't hold the reply's last token), the same as the CUDA build (`target/release/examples/chat --model-dir <model folder>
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
1024, 32 GB), confined to the X100 cores, with a teenyc that has
[teenygrad/teeny#62](https://github.com/teenygrad/teeny/pull/62).

- Greedy, `--effort none`, 32 generated tokens, prompts "What is the capital of France?
  Answer in one word." and "Write a haiku about rain."; the prompt-speed figures also
  use a 50-token prompt. Each change was run back to back with the build before it on
  the otherwise idle board.
- "Identical" means the generated text matches token for token. Generation speed is the
  chat's own `tokens in .. s` line.
- Per-op times come from `TEENY_RUNTIME_PROFILE=<file>` (below), which accumulates
  per-node time without the per-launch printing that distorted the older
  `TEENY_RUNTIME_TRACE` numbers; whole-process hotspots from `perf record` on the board.

**The kernels and model graphs, under qemu.** No weights needed:

```bash
F="--no-default-features --features inkling2,qemu"
cargo test -p teeny-llm $F --test test_inkling2_kernels -- --test-threads=1
TEENYC_CAPABILITY=spacemit-k3 cargo test -p teeny-llm $F --test test_inkling2_kernels -- --test-threads=1
cargo test -p teeny-llm $F --test test_inkling2_model -- --test-threads=1
```

Expect 63 kernel tests to pass with either capability, and 8 model tests (the rest need the
checkpoint and are ignored). [Tests](#tests) lists what they cover.

**Against the reference, with the checkpoint.** The ignored tests in `test_inkling2_model` compare
layers and a whole token with `transformers`' own modules, from dumps made by
`tests/scripts/inkling2-ref-layer.py` and `tests/scripts/inkling2-ref-model.py`. Both scripts and the tests read
the checkpoint from `INKLING2_MODEL_DIR`. The scripts write `/tmp/inkling2-ref-layer<N>.bin` and
`/tmp/inkling2-ref-full.bin`, where the tests look; run the tests with `--ignored`.

**Speed, with teeny-bench.** Inkling-2 is `Model::Inkling2Mini` (`inkling2:mini`). `models::inkling2::serve` serves it
as a `ChatModel` from a worker thread that owns the engine, as FunctionGemma's does. A
request that extends the cached conversation runs only its new tokens; any other empties
the cache first (`Engine::reset`). Build `teeny-bench` with
`--no-default-features --features inkling2,riscv` and point it at a converted checkpoint,
on the board:

```bash
teeny-bench --model inkling2:mini --model-dir $MODEL_DIR -p 64 -n 32 -r 2
```

On the K3, with the kernel cache staged as for the chat:

| test | prompt | generated | tokens/s | first token | p50 | p90 |
| ---- | -----: | --------: | -------: | ----------: | --: | --: |
| pp64 | 64 | 1 | 5.5 | 11.5 s | | |
| tg32 | 29 | 32 | 3.2 | 4.8 s | 314 ms | 316 ms |

**The step tables.** Each row of the tables under [Speed on a SpacemiT K3](#speed-on-a-spacemit-k3-1)
is a commit: check it out, rebuild, and run the chat on the two prompts above. Before `99d034819`,
the checkpoint is converted format 1, and before `4a2e30787` and `e0d05d302`, it has no int8 or
compact shards.

##### llama.cpp, for comparison

Built natively on the board from `teenygrad/llama.cpp`'s `spacemit-repeat-dim1-broadcast`
branch with the SpacemiT backend (IME1 and IME2), run with `llama-bench -t 8`:

| GGUF | prompt (pp32) | generation (tg32) |
|---|---|---|
| `ggml-org` NVFP4 | 0.45 tokens/s | 0.42 tokens/s |
| `unsloth` UD-Q4_K_M | 0.45 tokens/s | 0.42 tokens/s |

Both are the same speed on the X100 and on the A100 cores. Both GGUFs keep the experts
in NVFP4 (the "Q4_K_M" names only the other tensors), and llama.cpp has no RISC-V NVFP4
kernel: `perf` put 52% of its time in the generic C `ggml_vec_dot_nvfp4_q8_0` and 21%
in `scalbnf`, decoding E4M3 scales with a libm call per 16 weights. IME, which needs the
Q4/Q8 integer formats, does not reach the experts at all. The 4 tokens/s quoted for
llama.cpp earlier in this PR does not reproduce on this board with either GGUF.

##### Round 1, step by step

**1. A correctness bug first: softcap at 128 lanes.**

`6aa2758ad` cut softcap's tile from 1024 to 128 lanes along with replacing its
`expf` call, and on the board the model then answered with no visible text. The kernel
tests passed under qemu. Bisecting the four perf commits on the board, then splitting
`6aa2758ad`, put it on the tile size alone: the in-lane exponential is correct at 1024
lanes. Why 128 fails is not known; it points at teenyc's RVV lowering. **qemu does not
model this; only a board run settles it.**

**2. The NVFP4 experts: from f32 to bytes.**

Where the expert time went, and what each change removed:

- **In-register gather** (`a52510850`). The gather loaded each lane's weight word and
  block scale through a per-lane address (`offs >> 3`, `offs >> 4`), which RVV can only
  do as indexed loads (`vluxei64`). It now loads the chunk's words and scales
  contiguously and spreads them with `T::gather`, and looks the E2M1 nibble up in a
  16-entry table, also with `T::gather`. Reading the expert id as a scalar made every
  load offset `arange + scalar`, which the compiler can prove contiguous.
- **Integer arithmetic** (`82e2ff39c`). E2M1 times two is an integer (0, ±1, ±2, ±3,
  ±4, ±6, ±8, ±12), so the weights are exact int8. Activations are quantised to int8 per
  16-element block (`QuantRowsQ8Op`, `round(x * 127 / amax)`); a block's products sum
  exactly in 16 bits (at most 16 × 12 × 127 = 24384) and its two scales apply once. Lanes
  are 32 **output rows**, the reduction runs down `k` with a scalar activation broadcast,
  and there is no horizontal reduction. That needs each row block's weights interleaved
  (`interleave_row_bytes`). **This is the one step that changes the arithmetic**: the
  int8 activations are an approximation, at most half a step of 1/127 of each block's
  largest value. One test prompt stayed identical for all 32 tokens; the other diverged
  after eight words onto another coherent continuation, and a later change in sum order
  flipped it back. A logit-level comparison against the f32 build has not been done.
- **16-row tiles** (`d730c4366`) cut the loop's spills from 22 to 8.
- **Byte lanes** (`997a2f422`). The weight pointer is a byte pointer, so each step loads
  a byte of 32 rows (two weights each) and works in 8-bit lanes: a mask and a shift split
  the nibbles, two `vrgather.vv` look them up in an int8 table, and both
  multiply-accumulate into 16-bit sums. No spills.
- **`vwmacc`** (`9f6ca2090`). Casting each activation through `i8` lets LLVM use
  `vwmacc.vx` on the int8 weights directly: about 56 instructions per 256 weights instead
  of 120. It did not move tokens/s, which is how `perf` came to find the next item.

**3. The MXFP8 experts (layers 20 to 23).**

A whole-process `perf` record found `expert_gather_mxfp8_forward` costing more than all
the NVFP4 experts together: 8 calls a token at ~16.6 ms against 40 at ~2.85 ms. The
profile's shared `mlp.experts` name had hidden it. `ExpertGemvMxfp8Op` (`7e672ef44`)
gives MXFP8 the same rows-as-lanes layout: one contiguous byte load for 32 rows per `k`,
an exact E4M3 decode by bit construction (`((b & 0x7F) + 960) << 20`, subnormals
`m * 2^-9`), the E8M0 row scales (`s << 23`) once per 32-element block. Activations stay
f32 here: E4M3 values are not integers at any useful scale.

**4. Bytes everywhere else: bf16 linears.**

Every linear weight in the checkpoint is bf16, and the loader widened them to f32, so the
attention projections and the unembedding, already at memory bandwidth (~20 GB/s), read
twice the bytes they needed. `Linear4Bf16Op` (`88ad5c488`) keeps them as bf16, two to a
32-bit word, and widens each exactly with a shift or a mask and a bitcast. The loader
refuses any value whose low 16 bits are not zero, so a weight that is really f32 is never
rounded.

**5. Launch overhead.**

A token is ~3,450 kernel launches, most of them microseconds of work on a tensor in
cache. rayon's `broadcast` woke sleeping threads for each one, and the launcher looked up
the entry point with `dlsym` every time. `SpinPool` (`6d6b56020`,
`drivers/teeny-riscv/src/spin_pool.rs`) keeps workers spinning on an epoch counter for
`TEENY_RISCV_SPIN_US` (default 200 µs) between jobs, then sleeping on a condvar; entry
points are cached. Small launches went from 66 to 41 µs.

Using the A100 cores as well (`TEENY_RISCV_THREADS=16 TEENY_RISCV_AI_THREADS=8`, and
8+4, 8+2) was **slower** every time (best 1.34 tokens/s against 1.54 on the eight
X100s): every launch waits for its slowest thread, and the clusters share one memory bus.

**6. Loading and copying.**

- **Format 2** (`99d034819`). The expert repacking ran at every start (about 70 s on
  the board). `inkling2_convert` now writes the expert tensors in their final layout and
  the loader reads them as stored; `CONVERTED_FORMAT` is 2, so a format-1 checkpoint is
  refused with an instruction to reconvert. Load went from 136 s back to 67 s.
  Reconverting on the board takes 377 s.
- **KV caches in place** (`b560f1353`). Each of the 48 layer executions copied its two
  2 MB KV caches into the graph's input buffers: 200 MB a token. `RuntimeModel::run_feeds`
  takes `Feed::Borrow` inputs that the kernels read where they are, when
  `teeny_runtime::HOST_MEMORY` says they can (the native riscv64 launcher; not CUDA, not
  the QEMU launcher). Input uploads went from 34 ms to 1.5 ms a token.

**7. Batched prompts.**

A prompt read every weight once per token. `Engine::step_many(tokens)` (`c15b05b86`)
runs up to 16 tokens through all 48 layer executions at once, and prompts go through it in chunks of
that size. (The measurements used the former `inkling2` example's `--prompt-chunk`; 1 gave the old
path.)

The layer graphs were already written for T tokens; they were only built for one. What
it took:

- **`RuntimeModel::set_rows`** (`c932c8728`): compile once for 16 rows and run at any
  count up to that with one copy of the weights. A second, 16-row set of graphs would
  have needed a second 25 GB of weights.
- **Shape propagation**. The first board run answered "!!!!": ops downstream of one whose
  row count is not its input's (a linear after a regroup to `T * heads`, the experts'
  `T * top_k`) took `T` as their row count. Each node's concrete shape now comes from its
  own shape rule applied to its inputs' concrete shapes
  (`teeny_core::graph::infer_output_shape`, now public). Found by dumping every node's
  shape for the static and dynamic graphs (`INKLING2_DUMP_SHAPES`) and diffing; all 1876
  agree.
- **Weight reuse across rows** (`b87d09b18`): the bf16 linears number their programs down
  the rows, so a batch reads each weight row from memory once and from cache after.
- **One pass per expert** (`51bc1e695`): the first slot routed to an NVFP4 expert computes
  every slot routed to it, with the expert's 32-row block (~54 KB) hot in cache. The same
  change to the MXFP8 projection made the prompt slower (its block is ~74 KB and does not
  stay in cache), so it was left out.

Chunk 1 and chunk 16 give identical output on both test prompts.

##### Round 2, step by step

**8. Fewer bytes per token.**

Decode reads every weight once per token, so its speed is bytes over bandwidth.
- **The attention projections and unembedding are int8.** Each output row is
  quantised symmetrically, with one scale per row (`LinearLanesI8Op`). That halves
  3.5 GB a token, the largest single read, to about 1.75 GB. Two prompts give identical
  text; the third rewords its reasoning and stays correct.
  `INKLING2_BF16_LINEARS=1` restores the exact bf16 weights.
- **NVFP4 expert scales are E4M3 bytes.** They had been folded to one f32 per 16
  weights, a third of every NVFP4 expert's bytes. The kernel now decodes the byte by
  bit construction, times one scale per expert.
- **The token embedding is bf16**, its checkpoint dtype, instead of f32.
- **Output features are the lanes** (`LinearLanesBf16Op`, then int8). A weight word is
  unpacked once and feeds up to four rows, with no horizontal sum. At 32 lanes the int8
  kernel spends half the instructions per byte that 16 lanes did, which gained 10% on
  decode.

**9. Loading: 67 s to 12 s.**

`INKLING2_LOAD_TIMING=1` prints where the time goes.
- **The first version was one thread.** It decoded each tensor from the mapped
  checkpoint into a fresh vector at about 0.5 GB/s, then copied it into its buffer.
- **Now six loader threads read while the main thread compiles.**
  - Tensors stored as-is are borrowed from the mapping, not decoded.
  - Where the backend's buffers are host memory, the loader threads write straight
    into them.
  - Buffers are allocated zeroed by the allocator instead of written a zero at a
    time, which used to touch 22 GB first.
  - Each kernel program loads once per process, not once per layer.
- **The checkpoint gains compact tensors in place.**
  `inkling2_convert --model <converted> --add-int8` and
  `inkling2_convert --model <original> --add-compact <converted>` add extra shards (both
  since folded into the converter teeny-llm runs and caches itself):
  int8 linears, E4M3 scale bytes and a bf16 embedding. Existing tensors are untouched,
  so older builds still load it. With fewer bytes read, the load fits in page cache
  beside the 22 GB of parameters, and a repeated load no longer reads the SSD.
- Removing the superseded f32 tensors would save about 9 GB of disk, but older builds
  could then no longer load the checkpoint. Not done.

**10. The K3's A100 cluster.**

The K3's second cluster has 8 A100 cores at VLEN 1024 with SpacemiT's matrix extension
(IME2: `smt.vmadot`, int4 and int8 tiles accumulating int32). A process reaches it
through `/proc/set_ai_thread`, not `taskset`. Measured on this board:

| | Read bandwidth | Note |
|---|---|---|
| X100 cluster, 8 threads | 17.8 GB/s | |
| A100 cluster, 6-8 threads | 21.8-23.5 GB/s | |
| Both clusters at once | 25.7 GB/s total | one shared memory path |
| Our kernels moved to the A100s | 0.85 tokens/s | ordinary vector code runs ~4x slower there |
| int8 matrix-vector through `smt.vmadot` (prototype) | 22.4 GB/s at 8 threads | about 3.5 GB/s per core below that |

A first run of the prototype gave 29 GB/s at 4 threads and never reproduced. Huge pages,
alignment, clocks and other load were all ruled out; every later run scales about
linearly to about 22 GB/s at 8 threads.

- **What went in (`a4edee2ff`, opt-in, `INKLING2_IME=1`), and came out again.** The
  hand-written C kernels, `build.rs`, `INKLING2_IME`, `RuntimeOp::native_library` and
  teeny-riscv's A100 pool were removed until the kernel compiler supports the matrix
  engine natively; `a4edee2ff` has them.
  - A `RuntimeOp` can launch a prebuilt native library (`RuntimeOp::native_library`).
    `build.rs` cross-compiles `native/*.c` and the crate embeds the libraries.
  - `teeny-riscv` sends `*_a100_entry_point` kernels to a pool on the A100 cores, and
    the launching X100 thread only waits.
  - The int8 linears run on the matrix engine, with activations quantised per token.
    Up to 8 tokens share a tile, so prompts got 15% faster.
  - Decode only broke even, 3.20 against 3.15 tokens/s. Inside the model it streams at
    about 19.7 GB/s, and each launch costs about 8 us more than it would on the X100s.
- **The experts on the matrix engine don't pay.** NVFP4 has a scale per 16 weights,
  so every matrix op needs its result read out, converted and scaled. The best
  prototype reached 9.7 GB/s, against 13.5 GB/s for the X100 kernel. Only
  re-quantising the experts to the engine's int4 with block scales could change that,
  and that changes the model's numbers.
- **The compiler's matrix kernels, 2026-12-12 (teenygrad#385).** teenyc now generates
  the matrix instructions itself, so `INKLING2_W8A8_LINEARS=1` runs the int8 linears and
  the unembedding on int8 activations (`LinearW8a8Op`) with no hand-written C. Set it when
  building the board's kernels as well as when running. It stays off by default, because
  prompts gain less than decode loses:

  | 8 threads, 3 runs | pp128 | tg32 | a token |
  |---|---|---|---|
  | default | 5.3 tokens/s | **3.1** tokens/s | 328 ms |
  | W8A8 on the X100s (`TEENYC_CAPABILITY=spacemit-k3-x100`) | **5.7** | 2.8 | 356 ms |
  | W8A8 on the A100s, the rest on the X100s | 5.7 | 2.3 | 439 ms |

  - The last row pins the linears with
    `TEENY_PLACE='*attn.w*=a100,*gate_attn=a100,*mlp.gate=a100,*unembed*=a100'`.
  - Timed alone (3072x2304), the linear takes 540 us for 16 tokens on the A100s, against
    2,460 us for the default one on the X100s. The experts take most of a prompt's time,
    so little of that shows.
  - For one token, quantising the activations (39 us on the X100s, 87 us on the A100s) and
    launching on another core group cost more than the linear saves.
  - Running every op on the A100s is far slower: 1.2 tokens/s for both.
  - Of three 64-token greedy answers, two are the same as the default's word for word and
    the third differs in its last sentence. The X100s and the A100s gave identical text.
- **Overlapping the two clusters has a 9% ceiling.** `INKLING2_DUMP_DAG` and
  `scripts/inkling2-overlap-sim.py` (both removed since; f39c3e78b has them) list-schedule the real layer DAGs with measured
  per-node times. Of 312 ms of layer kernels a token, the X100 side alone is 240 ms,
  so overlap could save at most 30 ms. Shared memory bandwidth would take part of that.

**11. What SGLang and vLLM fuse.**

Both serve Inkling-2 on GPUs. Their attention inputs run as one "prologue" kernel: the
k/v convolutions with their norms, the q, k and rel clips, the rel-bias projection and
the KV write. Our runtime gives an op one output, so `ac809effa` fuses what fits that
limit:
- the key and value convolutions now end in their L2 clip and RMS norm (`sconv::Post`);
- the relative bias's clip, projection and gather run in one kernel (`RelBiasFusedOp`).

That's about 240 launches a token fewer, but no measured decode gain. The per-op profile
that would show why did not finish.

Their other fusions are candidates for the remaining small-op time:
- multi-query attention residuals, with query scaling at load;
- attention plus output gate plus sink in one kernel;
- the MoE tail: router with top-k and renormalisation, then combine with the MLP
  convolution and residual add.

The study estimated about 30 ms a token across all of them.

**12. Speculative decoding (DSpark).**

`mtp.safetensors` is a 3-layer DSpark drafter. It predicts blocks of 8 tokens from four
target features with a low-rank Markov head.
- **The engine can verify and roll back.** `Engine::keep_undo` and `truncate` roll a
  step back, and `step_many_logits` returns logits for every row.
  `test_rolling_back_junk_tokens_matches_plain_decoding` checks that generating through a
  rollback gives the same text as plain decoding.
- **The drafter works in a reference.** `scripts/inkling2-dspark-ref.py` (deleted since; it is in f39c3e78b) was a PyTorch
  drafter replayed against the engine's own traces (`INKLING2_TRACE`). It accepts 1.6 of
  7 drafted tokens per step, using the target's visit *inputs* as features.
- **On the earlier build it broke even at best.** Each extra token in a verify step
  cost 0.14 s against 0.43 s for one token, because each token routes to different experts.
  The drafter itself reads roughly 1 GB per draft, an estimate.
- **Re-measured on the current build, it loses.** Steps of N prompt tokens
  (the former `inkling2` example's `--prompt-chunk N`, a 27-token prompt) cost:

  | N | 1 | 2 | 3 | 4 | 8 |
  |---|---|---|---|---|---|
  | step | 0.32 s | 0.48 s | 0.62 s | 0.75 s | 1.39 s |

  Each extra token still adds about 0.15 s, half a plain step. 1.6 accepted of 7 fits a
  per-token acceptance of about 0.62. Verifying 1, 2 or 3 drafts would then give
  1.6, 2.0 or 2.3 tokens per step: 3.4, 3.3 or 3.0 tokens/s with a free drafter, and
  2.9, 2.9 or 2.8 with the drafter's ~70 ms. Plain decoding is 3.1 to 3.3 tokens/s.
  So the drafter is not ported. It would pay only once an extra verify token costs
  well under a third of a plain step, which needs experts that are shared across
  tokens or cheaper to read.

**13. Tried and dropped: int4 linears, two row blocks per expert program.**

- **int4 linears** (a scale per output row and 64 inputs, 0.56 bytes a weight) cut the
  linears' stored bytes from 1.12 GB to 0.63 GB, but decode only went from 3.20 to
  3.33 tokens/s. With half the bytes, unpacking the nibbles (mask, shift, subtract,
  widen to f32) bounds the kernel instead of memory: the attention linears got only
  about 5% faster. Not worth the accuracy risk, so int8 stays. The kernel, a qemu test,
  the loader and `inkling2_convert --add-int4` are on the
  `experiment/inkling2-int4-linears` branch of
  [realitymatrix/teenygrad](https://github.com/realitymatrix/teenygrad/tree/experiment/inkling2-int4-linears).
- **Two blocks of 32 rows per NVFP4 expert program**, to share each activation's scalar
  load between them, made decode 2-3% slower (3.14 against 3.20 tokens/s): half as many
  programs cost more than the shared loads saved.

##### The compiler side

Three commits in teenyc, now [teenygrad/teeny#62](https://github.com/teenygrad/teeny/pull/62):

- **`tt.gather` lowers to `vrgather.vv`** (`93aef2ff475`). It had no
  `TritonToTritonCPU` pattern and crashed teenyc. A 1-D gather now puts the table and
  indices in the low lanes of a scalable vector and calls `llvm.riscv.vrgather.vv` with
  `vl` set to the result length; without RVV it goes through a stack buffer. Tested under
  qemu at VLEN 128, 256, 512 and 1024.
- **Sized for the target's minimum VLEN** (`3ac523284a5`). Sizing for VLEN=64 sent a
  32-lane f32 gather to the slow fallback. The pass option is `rvv-min-vlen`, which
  `RiscvBackend` derives from `v` and `zvl<N>b`.
- **Poison operands** (`65b0fa1d147`). Zeros in lanes nothing reads forced a register-group
  copy before every `vrgather`; poison removed all 30 from the expert loop.

And in `teeny-triton`, `&` and `>>` on `u8` tensors and `*` by a scalar on `i16`
tensors, for the byte-lane kernels.

##### Tests

The commands are [above](#inkling2-on-the-k3). Round 2 added tests for:
- the lanes linears (bf16 and int8) at 1 to 7 rows;
- int8 against its dequantised weights;
- NVFP4 with E4M3 scale bytes, subnormals included;
- the bf16 embedding, exactly;
- the fused key/value norms (static and dynamic convolutions);
- the fused relative bias against a host reference.

Round 1's tests include:

- the int8 projection against an exact host integer reference, and against the f32
  gather within the bound the activation rounding allows;
- q8 activation quantisation against a host reference, including an all-zero block;
- the MXFP8 projection over every non-NaN E4M3 byte with a different scale per row and
  block;
- the bf16 linear against the f32 linear;
- one compiled model giving bit-identical rows at 4 rows and at 1;
- tokens routed to the same expert in one batch.

Plus host unit tests for the spin pool, bf16 packing and both interleaves, and two
teeny-rustc tests that `tt.gather` becomes `vrgather.vv` with RVV and still compiles
without it.

##### Not done

- **A logit-level check** of the int8 activations and int8 linears against the f32
  build, beyond greedy text.
- **Why the attention fusion did not speed decode up.** Its per-op profile did not
  finish.
- **More fusions from SGLang** (above), about 30 ms a token in all.
- **Experts on the A100 matrix engine** would need re-quantising them to int4 with block
  scales, which needs a quality check first.
- **Pruning the superseded f32 tensors** from the converted checkpoint (about 9 GB of
  disk).

## License

Apache-2.0. See [LICENSE](https://github.com/teenygrad/teenygrad/blob/main/LICENSE).
