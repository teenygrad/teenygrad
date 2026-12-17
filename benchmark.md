# Inkling-2-Mini benchmarks: teeny vs llama.cpp

The [comparison](#comparison-teeny-and-llamacpp) is the current standing against llama.cpp, and the [history](#history) is teeny's own progress. The dated sections below them are the record of each run, including older llama.cpp versions. All runs since 2026-12-02 use llama-bench's default test sizes:

- **pp512:** a 512-token prompt.
- **tg128:** 128 generated tokens.

Each test ran 5 times after a warm-up. The figures are tokens per second, and higher is better.

## Comparison: teeny and llama.cpp

Only systems that ran the same code are compared here: teeny at 81ffc08a7 (merged into `release/0.3.3` as aaff15ce9 in #524, with the same code) and llama.cpp **v1.1.1** (1579b02), its latest stable release. All runs are from 2026-12-14, on the same machine, with Inkling-2-Mini. Figures are tokens per second, and the percentage is teeny's speed relative to llama.cpp's.

| System | pp512: teeny | llama.cpp | % | tg128: teeny | llama.cpp | % |
|---|---:|---:|---:|---:|---:|---:|
| i7-8700K | 12.5 | 26.3 | 48% | 5.7 | 6.5 | 87% |
| RTX 5070 (10 GiB limit) + i7, llama.cpp set up for generation | 22.0 | 81.3 | 27% | 7.0 | 28.9 | 24% |
| RTX 5070 (10 GiB limit) + i7, llama.cpp set up for prompts | 22.0 | 309.8 | 7% | 7.0 | 13.8 | 51% |

teeny has one setup on the GPU, so its figures are the same in both GPU rows. llama.cpp's are its best within 10 GiB that run both tests: `-ncmoe 10 -nopo 1` for generation and `-ncmoe 21` for prompts.

**Settings:**

| | Context allocated | pp512 | tg128 | Weights |
|---|---:|---|---|---|
| teeny | 1,024 | 512 tokens into an empty context | 29-token prompt, then 128 generated | int8 |
| llama.cpp | 512 for pp512, 157 for tg128 | 512 tokens into an empty context | 29 tokens, then 128 generated (`-d 29`) | 4-bit (Q4_0) |

- **The weights differ:** llama.cpp reads about half the bytes for each token.
- **1,024 is teeny's standard context for this model,** and its limit: the engine covers only the model's sliding window. The model itself supports 1,048,576. llama-bench sizes its context to each test.
- **The SpacemiT K3 isn't here** because neither current version has been measured on it. Its older results are below.

## History

How teeny's own speed has changed on each machine, oldest first, in tokens per second. Every row is Inkling-2-Mini with a 1,024-token context and the standard tests. Bold marks the latest result. Add a row for each new measurement, and a section below with the details.

Runs before 2026-12-14 didn't record a context. Their commands don't set one, so the tables show the default at that commit.

### RTX 5070 (10 GiB limit) + i7-8700K

| Date | Commit | What | Context | pp512 | tg128 |
|---|---|---|---:|---:|---:|
| 2026-12-02 | d37b22a04 | GPU only; the weights don't fit on the card | – | – | – |
| 2026-12-12 | ac6af5d75 | Split across the GPU and CPU (#497), experts of 11 layers on the CPU | 1,024 | 20.7 | 4.9 |
| 2026-12-12 | ac6af5d75 | The same commit, placed automatically from timings | 1,024 | 20.2 | 6.9 |
| 2026-12-14 | 6c078ea54 | Release branch before the KV cache work, measured again | 1,024 | 20.7 | 6.9–7.0 |
| 2026-12-14 | 81ffc08a7 | KV caches on the device of their attention, and recorded GPU steps (#512–#516, #499) | 1,024 | **21.9–22.0** | **7.0** |

### i7-8700K

| Date | Commit | What | Context | pp512 | tg128 |
|---|---|---|---:|---:|---:|
| 2026-12-02 | d37b22a04 | First x86 result | 1,024 | 2.3 | 2.4 |
| 2026-12-03 | d37b22a04 | Same code, `teenyc` ce8b8b08c; the earlier compiler wasn't recorded | 1,024 | 12.6 | 5.4 |
| 2026-12-03 | d4d730614 | Memory-mapped weights (#182) | 1,024 | 12.5 | 5.7 |
| 2026-12-12 | ac6af5d75 | `--placement cpu` in the GPU + CPU build (#497) | 1,024 | 12.4 | 5.5 |
| 2026-12-14 | 6c078ea54 | Release branch before the KV cache work, same build type | 1,024 | 12.5 | 5.8 |
| 2026-12-14 | 81ffc08a7 | KV cache work and recorded GPU steps (#512–#516, #499) | 1,024 | **12.5** | **5.7** |

### SpacemiT K3

| Date | Commit | What | Context | pp512 | tg128 |
|---|---|---|---:|---:|---:|
| 2026-12-02 | d37b22a04 | First run with the standard tests | 1,024 | **4.6** | **3.2** |

The K3 started at 0.33 t/s generating on 2026-11-25 and reached 3.2–3.3 the next day. Those were short chat runs rather than these tests, so they aren't in the table; `apps/teeny-llm/docs/running-models.md` has every step.

Int8 activations on the K3's matrix units (#509, 2026-12-13) read prompts 7% faster but generated 9% slower, so they are off by default and have no row. The KV cache work hasn't been measured on the K3.

## Update, 2026-12-14: llama.cpp v1.1.1

The search behind the comparison above, with the same settings as the older version below. Commit 1579b02, 5 runs per test, flash attention on, 6 threads, built with `GGML_CUDA=ON` and `GGML_NATIVE=ON`.

| Experts on the CPU | Copying | pp512 (t/s) | tg128 after 29 (t/s) | Peak, pp512 | Peak, tg128 | Within 10 GiB |
|---:|---|---:|---:|---:|---:|---|
| All layers (no GPU) | – | 26.3 ± 0.1 | 6.5 ± 0.1 | – | – | – |
| 5 layers | on | out of memory | out of memory | – | – | no |
| 6 | on | out of memory | **55.3 ± 1.6** | – | 11,502 MiB | no |
| 7 | on | **751.4 ± 12.5** | 45.3 ± 0.5 | 11,428 MiB | 11,168 MiB | no |
| 8 | on | 690.6 ± 7.0 | 38.1 ± 0.3 | 11,356 MiB | 11,170 MiB | no |
| 10 | on | 578.9 ± 4.2 | 28.8 ± 0.2 | 11,354 MiB | 11,168 MiB | no |
| 20 | on | 324.4 ± 2.9 | 14.0 ± 0.0 | 10,276 MiB | 10,078 MiB | tg128 only |
| 21 | on | **309.8 ± 4.4** | 13.8 ± 0.1 | 9,730 MiB | 9,532 MiB | yes |
| 22 | on | 299.3 ± 1.6 | 13.6 ± 0.1 | 9,182 MiB | 8,984 MiB | yes |
| 24 | on | 274.7 ± 2.0 | 13.1 ± 0.1 | 8,090 MiB | 7,892 MiB | yes |
| 7 | off | 158.1 ± 1.5 | 45.4 ± 0.5 | 11,428 MiB | 10,812 MiB | no |
| 8 | off | 120.0 ± 0.6 | 38.2 ± 0.3 | 10,882 MiB | 10,266 MiB | no |
| 9 | off | 96.9 ± 0.7 | 33.0 ± 0.2 | 10,334 MiB | 9,718 MiB | tg128 only |
| 10 | off | 81.3 ± 0.3 | **28.9 ± 0.2** | 9,788 MiB | 9,172 MiB | yes |
| 11 | off | 69.6 ± 0.4 | 25.9 ± 0.2 | 9,242 MiB | 8,626 MiB | yes |

Against beb9d4933, generation on the GPU is 8–14% faster from 7 to 11 layers. Prompts are 8–11% faster with copying on, and 6–9% slower with it off.

## Update, 2026-12-14: llama.cpp beb9d4933, matched to teeny's tests

Superseded by v1.1.1 above, and kept as a record. The 2026-12-02 llama.cpp results generated from an empty context and could use the whole 12 GB card. These generate after 29 tokens, as teeny does, and look for its best setup within teeny's 10 GiB (10,240 MiB).

Commit beb9d4933, `Inkling-2-Mini-Q4_0.gguf`, flash attention on, 6 threads, 5 runs per test. Peak memory is `nvidia-smi`'s total for the card, sampled about three times a second. "Copying" is llama.cpp's default of running CPU-held experts on the GPU for large batches; `-nopo 1` turns it off.

| Experts on the CPU | Copying | pp512 (t/s) | tg128 after 29 (t/s) | Peak, pp512 | Peak, tg128 | Within 10 GiB |
|---:|---|---:|---:|---:|---:|---|
| All layers (no GPU) | – | 24.7 ± 0.1 | 6.4 ± 0.1 | – | – | – |
| 7 layers | on | **675.6 ± 9.6** | **39.9 ± 0.9** | 11,442 MiB | 11,192 MiB | no |
| 8 | on | 622.1 ± 6.8 | 34.2 ± 0.6 | 11,402 MiB | 11,192 MiB | no |
| 9 | on | 576.5 ± 5.2 | 30.0 ± 0.5 | 11,400 MiB | 11,192 MiB | no |
| 10 | on | 534.1 ± 3.8 | 26.6 ± 0.4 | 11,400 MiB | 11,192 MiB | no |
| 11 | on | 497.3 ± 3.9 | 24.0 ± 0.3 | 11,402 MiB | 11,194 MiB | no |
| 14 | on | 411.3 ± 4.5 | 18.5 ± 0.2 | 11,404 MiB | 11,192 MiB | no |
| 18 | on | 339.7 ± 2.5 | 14.2 ± 0.1 | 11,404 MiB | 11,192 MiB | no |
| 24 | on | **264.7 ± 1.7** | 12.7 ± 0.1 | 8,126 MiB | 7,910 MiB | yes |
| 7 | off | 168.7 ± 1.6 | 40.0 ± 0.8 | 11,430 MiB | 10,824 MiB | no |
| 8 | off | 130.0 ± 1.0 | 34.3 ± 0.6 | 10,884 MiB | 10,278 MiB | no |
| 9 | off | 105.6 ± 0.6 | 30.1 ± 0.4 | 10,336 MiB | 9,730 MiB | tg128 only |
| 10 | off | 89.1 ± 0.3 | **26.6 ± 0.4** | 9,790 MiB | 9,184 MiB | yes |
| 11 | off | 76.8 ± 0.3 | 24.0 ± 0.3 | 9,244 MiB | 8,638 MiB | yes |

- **Within 10 GiB there are two best setups:** 10 layers without copying for generation, and all 24 with copying for prompts.
- **With copying on, memory stays near 11.2 GiB** from 7 to 18 layers: from 7 to 11 layers, the compute buffer grew by as much as the weights shrank.
- **Where generation starts makes no difference on the i7:** 6.4 t/s from empty and after 29 tokens.

```sh
llama-bench -m Inkling-2-Mini-Q4_0.gguf -t 6 -ngl 99 -ncmoe 10 -nopo 1 -fa on -r 5 -p 512 -n 0
llama-bench -m Inkling-2-Mini-Q4_0.gguf -t 6 -ngl 99 -ncmoe 10 -nopo 1 -fa on -r 5 -p 0 -n 128 -d 29
# CPU only: CUDA_VISIBLE_DEVICES= and -ngl 0, without -ncmoe or -nopo
```

## Update, 2026-12-14: KV caches on the device, and recorded GPU steps (#512–#516, #499)

**What changed:**

- **Caches read in place (#512)**, on a GPU and on a CPU, with no copy into the graph's inputs.
- **Each cache kept on one device (#513, #514),** with the ops that use it. Its new rows are written there.
- **Automatic placement counts the cache (#515):** it moves those ops together and charges the cache's bytes to the GPU.
- **Inkling-2 uses all of this (#499)** when it is split across devices.
- **Steps with attention are recorded as CUDA graphs (#516)** and replayed.

The same machine and settings as the 2026-12-12 runs: `TEENY_MEMORY=cuda:0:10GiB`, int8 weights (`inkling2-i8x32-v2`), `teenyc` e7a867c52, 1,024-token context, 5 runs per test after a warm-up. The GPU + CPU rows use `--placement auto`, and each was run twice.

| Build | Placement | pp512 (t/s) | tg128 (t/s) | First token, pp512 | Decode step p50 / p90 / p99 | Load |
|---|---|---:|---:|---:|---:|---:|
| Before (6c078ea54) | GPU + CPU | 20.7 | 7.0 | 24.8 s | 141 / 155 / 173 ms | 22.6 s |
| | | 20.7 | 6.9 | 24.7 s | 142 / 155 / 179 ms | 22.0 s |
| With #512–#514 (3a8d1b63e) | GPU + CPU | 20.8 | 7.0 | 24.7 s | 141 / 156 / 170 ms | 23.0 s |
| | | 20.8 | 6.9 | 24.6 s | 142 / 155 / 175 ms | 22.1 s |
| **All of it (81ffc08a7)** | GPU + CPU | **22.0** | **7.0** | 23.3 s | 141 / 150 / 163 ms | 23.4 s |
| | | **21.9** | **7.0** | 23.4 s | 141 / 149 / 166 ms | 22.5 s |
| Before (6c078ea54) | CPU only | 12.5 | 5.8 | 41.0 s | 161 / 216 / 314 ms | 10.8 s |
| **All of it (81ffc08a7)** | CPU only | 12.5 | 5.7 | 41.0 s | 160 / 216 / 344 ms | 10.9 s |

| GPU + CPU | Before | All of it |
|---|---:|---:|
| Ops on the CPU, of 1,138 | 103 | 80 |
| Weights on the CPU | 8.10 GiB | 8.57 GiB |
| Held on the GPU | 8.80 GiB | 8.71 GiB |
| Segments a token | 382 | 288 |
| Values through host memory a token | 587 | 302 |

- **Prompts are about 6% faster** on the GPU + CPU pair, all of it from #515, #499 and #516. These tests don't separate the three.
- **Generation didn't change.** The median step takes the same time. The slower steps (p90) are about 4% shorter.
- **The CPU-only runs didn't change** beyond run-to-run noise. CPUs already read Inkling-2's cache in place.
- **#515 without #499 is slower:** in short runs (16 generated tokens), generation fell from 6.9 to 5.1 t/s. They are in one PR (#523) for that reason.
- **1,024 tokens is the longest context** the loader allows for this model, so longer ones weren't measured.
- The builds were made from the feature branches before they merged. 81ffc08a7 has the same code as aaff15ce9 on `release/0.3.3`, which merged it through PRs #517, #518, #522, #523 and #524.
- The "With #512–#514" build was made before its branch was rebased; 3a8d1b63e is the same change on a later #513, which added a fix for RISC-V under QEMU.

```sh
cargo build --release -p teeny-bench --no-default-features --features inkling2,cuda,x86
TEENY_MEMORY=cuda:0:10GiB target/release/teeny-bench -m inkling2 --context 1024 \
  --devices cuda:0,x86 --placement auto -p 512 -n 128 -r 5   # or --placement cpu
```

## Update, 2026-12-12: teeny across the GPU and the CPU (#497)

An RTX 5070 capped at 10 GiB (`TEENY_MEMORY=cuda:0:10GiB`) with the i7-8700K. Commit ac6af5d75, `teenyc` e7a867c52, int8 weights (`inkling2-i8x32-v2`), 5 runs per test after a warm-up. Each placement ran once.

| Placement | pp512 (t/s) | tg128 (t/s) | First token, pp512 | Decode step p50 / p90 / p99 | Load | Peak GPU memory | Segments a token | Values through host memory a token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Everything on the CPU (`--placement cpu`) | 12.4 ± 0.1 | 5.5 ± 0.0 | 41.3 s | 161 / 230 / 341 ms | 10.3 s | 0.2 GiB | 52 | 0 |
| Experts of all 24 layers on the CPU | 13.3 ± 0.0 | 4.0 ± 0.0 | 38.6 s | 241 / 273 / 298 ms | 10.8 s | 2.7 GiB | 148 | 144 |
| Experts of 18 layers on the CPU | 16.1 ± 0.0 | 4.4 ± 0.0 | 31.8 s | 223 / 242 / 260 ms | 11.0 s | 5.9 GiB | 112 | 90 |
| Experts of 11 layers on the CPU | **20.7 ± 0.0** | 4.9 ± 0.0 | 24.8 s | 203 / 212 / 225 ms | 9.0 s | 9.7 GiB | 74 | 33 |
| Placed from timings (`--placement auto`) | 20.2 ± 0.1 | **6.9 ± 0.0** | 25.3 s | 142 / 159 / 186 ms | 20.6 s | 9.1 GiB | 354 | 560 |

- **11 is the fewest layers that fit.** With 10, the model loads but a step goes over the 10 GiB limit.
- **llama.cpp is still far ahead** on this pair: 666.7 and 39.9 t/s with `-ncmoe 7`. It isn't a like-for-like run: it uses Q4_0 weights and all 12 GB of the card.
- **Automatic placement estimated 128 ms a token**, and the median step took 142 ms. It put 113 of 1,138 ops and 8.2 GiB of weights on the CPU.
- **Peak GPU memory** is `nvidia-smi`'s total for the card, sampled each second.
- The machine also ran light file searches during part of the last two placements.

## Update, 2026-12-03: teeny on x86, with and without the mmap changes

Both rows use the same machine, model, settings and compiler (`teenyc` ce8b8b08c). Only the code differs:

- **With mmap:** d4d730614 (PR #182).
- **Without mmap:** d37b22a04, the commit the mmap branch starts from.

| Version | pp512 (t/s) | tg128 (t/s) | Load | First token, pp512 | Decode step p50 / p90 / p99 | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| With mmap | 12.5 ± 0.2 | 5.7 ± 0.1 | 10.4 s | 40.8 s | 160 / 220 / 311 ms | 26.9 GB |
| Without mmap | 12.6 ± 0.0 | 5.4 ± 0.5 | 10.6 s | 40.7 s | 164 / 245 / 384 ms | 27.0 GB |

- **No clear speed difference from mmap.** The speed differences are within the run-to-run spread.
- **Both are much faster than the 2026-12-02 teeny x86 result below** (2.3 and 2.4 t/s). The "without mmap" row uses the same code commit as that result. Its compiler was not recorded, so the cause is likely the new compiler but this was not tested.
- **Memory was tight.** Swap was nearly full, and each run had about 40,000 page faults that read from disk. Each version ran once (5 measured runs per test), mmap first.
- **Peak memory** is the maximum resident size from `/usr/bin/time -v`. It may not be measured the same way as the 22.9 GB below.

## Results, 2026-12-02

| Device | Engine | Weights | pp512 (t/s) | tg128 (t/s) |
|---|---|---|---:|---:|
| x86_64 CPU (i7-8700K) | teeny (`x86`) | int8 (`inkling2-i8x32`) | 2.3 | 2.4 |
| x86_64 CPU (i7-8700K) | llama.cpp, 6 threads | Q4_0 | **24.7** | **6.6** |
| RISC-V (SpacemiT K3) | teeny (`riscv`) | int8 (`inkling2-i8x32`) | 4.6 | 3.2 |
| RISC-V (SpacemiT K3) | llama.cpp, 8 X100 cores | Q4_0 | **12.7** | **4.1** |
| RISC-V (SpacemiT K3) | llama.cpp, 8 A100 AI cores | Q4_0 | 7.4 | 3.5 |
| CUDA (RTX 5070 12 GB) | teeny (`cuda`) | int8 | does not fit | does not fit |
| CUDA (RTX 5070) + CPU | llama.cpp, experts on the CPU (`-ot exps=CPU`) | Q4_0 | 265.0 | 12.6 |
| CUDA (RTX 5070) + CPU | llama.cpp, experts of 7 of 24 blocks on the CPU (`-ncmoe 7`) | Q4_0 | **666.7** | **39.9** |

### teeny compared with llama.cpp on the same CPU

| Device | pp512: llama.cpp ÷ teeny | tg128: llama.cpp ÷ teeny |
|---|---:|---:|
| x86_64 (i7-8700K) | 10.7× | 2.8× |
| RISC-V (K3, X100 cores) | 2.8× | 1.3× |

## Details from the teeny runs

| Device | Load | First token, pp512 | Decode step p50 / p90 / p99 | Peak memory |
|---|---:|---:|---:|---:|
| x86_64 (i7-8700K) | 10.7 s | 221.6 s | 395 / 473 / 608 ms | 22.9 GB |
| RISC-V (K3) | 19.4 s | 110.1 s | 313 / 319 / 348 ms | 30.5 GB |

## Notes

- **The weight formats differ.** teeny runs its own int8 conversion, and llama.cpp runs a 4-bit Q4_0 GGUF. Decoding is limited by memory bandwidth, so Q4_0 reads about half the bytes per token. That accounts for part of llama.cpp's lead on tg128; it doesn't account for the prompt gap.
- **teeny's tg128 starts after a 29-token prompt.** llama-bench's tg128 starts from an empty context.
- **CUDA:**
  - **teeny:** it has no partial offload, and Inkling-2 keeps about 22 GB of weights resident, more than the 12 GB card holds.
  - **llama.cpp:** keeps some or all of the MoE expert weights in system RAM, and those experts run on the i7. The best split that fits is `-ncmoe 7`: the experts of 7 of the 24 blocks stay on the CPU and the rest go to the GPU. With 6 blocks on the CPU, it runs out of GPU memory.

  | `-ncmoe` | pp512 (t/s) | tg128 (t/s) |
  |---:|---:|---:|
  | 6 | out of memory | out of memory |
  | 7 | 666.7 | 39.9 |
  | 8 | 624.5 | 34.2 |
  | 10 | 532.0 | 26.5 |
  | 12 | 465.5 | 21.8 |
  | all (`-ot exps=CPU`) | 265.0 | 12.6 |
- **K3 core types:** on the K3, llama.cpp does better on its eight X100 cores than on its eight A100 AI cores. teeny uses both kinds of core: it moves its last `TEENY_RISCV_AI_THREADS` workers to the AI cores.

## Setup

- **x86_64 and CUDA machine:**
  - Intel i7-8700K (6 cores, 12 threads, AVX2), 32 GB RAM;
  - NVIDIA RTX 5070 12 GB, driver 610.43.02, CUDA 13.4.
- **RISC-V board:** SpacemiT K3 (`jupiter2`), 32 GB RAM.
- **teeny:**
  - branch `release/0.3.3` at d37b22a04, built with `--release`;
  - model `inkling2:mini`, checkpoint revision fcd43a4.
  - On the K3, the binary was cross-built with cargo-teeny, and its kernels were compiled ahead of time for `spacemit-k3`.
- **llama.cpp:**
  - commit beb9d4933 (version 1.1.0, build 12752);
  - model `Inkling-2-Mini-Q4_0.gguf` (14.02 GiB), the same file on both machines;
  - flash attention on;
  - on x86, built with `GGML_CUDA=ON` and `GGML_NATIVE=ON`;
  - on the K3, a SpacemiT build (`CPU_RISCV64_SPACEMIT`), with `-ub 128` and the cores pinned with `taskset`.

### Commands

```sh
# teeny, x86_64
cargo build --release -p teeny-bench --no-default-features --features inkling2,x86
target/release/teeny-bench --model inkling2:mini --model-dir $MODEL_DIR -p 512 -n 128 -r 5

# teeny, K3: cross-build and compile the kernels here, then run on the board
cargo teeny build --target spacemit-k3 -p teeny-bench --no-default-features --features inkling2,riscv
TEENYC_CAPABILITY=spacemit-k3 TEENYC_CACHE_DIR=$PWD/dist/inkling2-k3/cache \
  cargo run --release -p teeny-llm --example chat --no-default-features --features inkling2,riscv -- \
  --model inkling2 --model-dir $MODEL_DIR --compile-only
# on the board:
TEENYC_PATH=/nonexistent/teenyc TEENYC_CACHE_DIR=$PWD/cache TEENYC_CAPABILITY=spacemit-k3 \
  bin/teeny-bench --model inkling2:mini --model-dir ~/models/Inkling-2-Mini-converted-v2 -p 512 -n 128 -r 5

# llama.cpp, x86_64 CPU only (GPU hidden)
CUDA_VISIBLE_DEVICES= llama-bench -m Inkling-2-Mini-Q4_0.gguf -t 6 -ngl 0 -fa on -p 512 -n 128 -r 5
# llama.cpp, CUDA with the experts of 7 blocks on the CPU
llama-bench -m Inkling-2-Mini-Q4_0.gguf -t 6 -ngl 99 -ncmoe 7 -fa on -p 512 -n 128 -r 5
# llama.cpp, K3 X100 cores
taskset -c 0-7 llama-bench -m Inkling-2-Mini-Q4_0.gguf -t 8 -ub 128 -fa on -p 512 -n 128 -r 5
```
