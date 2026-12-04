#!/usr/bin/env bash
# Serves Caveling-2-Mini (an Inkling-2-Mini fine-tune) over the OpenAI-compatible API.
# The server loads the vision tower whenever the checkpoint declares one (a converted
# folder finds it through its `converted-from` file); INKLING2_VISION=0 turns it off.
#
# Every path can be overridden from the environment; extra arguments go to teeny-api
# (for example --port 8001). Builds teeny-api first unless SKIP_BUILD=1.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models="${CAVELING_DIR:-$HOME/models-caveling}"
weights="${CAVELING_WEIGHTS:-$models/conv}"
context="${CAVELING_CONTEXT:-98304}"
# 96K is the most this workstation holds (16 + 8 GB, vision on); 128K runs out of memory.
name="${CAVELING_NAME:-caveling-2-mini}"
# The released teenyc toolchain is stale; use the stage1 build unless told otherwise.
export TEENYC_PATH="${TEENYC_PATH:-$HOME/teeny-rustc/build/host/stage1/bin/teenyc}"

[[ -d "$weights" ]] || { echo "serve-caveling: no such directory: $weights" >&2; exit 1; }
[[ -x "$TEENYC_PATH" ]] || { echo "serve-caveling: teenyc not found at $TEENYC_PATH" >&2; exit 1; }

cd "$repo"
if [[ "${SKIP_BUILD:-0}" != 1 ]]; then
    # -j 4: more parallel jobs run this machine out of memory.
    nice cargo build --release -j 4 -p teeny-api --features inkling2,cuda
fi

exec target/release/teeny-api \
    --model inkling2:mini \
    --model-dir "$weights" \
    --served-name "$name" \
    --context "$context" \
    "$@"
