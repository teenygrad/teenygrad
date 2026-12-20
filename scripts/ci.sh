#!/usr/bin/env bash
#
# Runs the jobs of .github/workflows/ci.yml on this machine, so a branch can be checked before
# it is pushed rather than on GitHub's runners. Keep the commands here in step with ci.yml.
#
#   scripts/ci.sh                 every job
#   scripts/ci.sh lint test       only those jobs
#   scripts/ci.sh --list          the job names
#
# Jobs: lint, test, x86-kernels, x86-apps, webapp-ui, riscv-qemu, book.
#
# Needs what the runners install: the CUDA toolkit (to compile, no GPU needed), Node, QEMU
# user mode with the RISC-V cross compiler, cargo-nextest, and teenyc (`cargo teeny
# install-toolchain`). Jobs run one after another, each logging to target/ci-logs/<job>.log
# (or $CI_LOG_DIR); a failed job doesn't stop the others. Exits non-zero if any job failed.
#
# Differences from the runners: x86-kernels runs every shard in one nextest run, and the
# cargo build cache is this checkout's own.

set -u

cd "$(dirname "$0")/.."

ALL_JOBS=(lint test x86-kernels x86-apps webapp-ui riscv-qemu book)
LOG_DIR="${CI_LOG_DIR:-target/ci-logs}"
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-always}"

job_lint() {
    cargo fmt --all -- --check
    cargo build --workspace --exclude teeny-torch
    cargo clippy --workspace --exclude teeny-torch -- -D warnings

    # Clippy teeny-llm models (cuda, riscv, x86)
    cargo clippy -p teeny-llm --all-targets -- -D warnings
    cargo clippy -p teeny-llm --all-targets --features download -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features gguf -- -D warnings
    cargo clippy -p teeny-data --all-targets --no-default-features --features gguf -- -D warnings
    # Qwen4's kernels and blocks so far (#547), on each backend.
    cargo clippy -p teeny-llm --all-targets --no-default-features --features qwen4,cuda -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features qwen4,riscv -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features qwen4,x86 -- -D warnings
    cargo clippy -p teeny-data --all-targets --no-default-features -- -D warnings
    cargo clippy -p teeny-data --all-targets --features download -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features functiongemma3,riscv -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features inkling2,riscv -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features inkling2,qemu -- -D warnings
    cargo clippy -p teeny-api --all-targets --features functiongemma3,cuda,audio,image -- -D warnings
    cargo clippy -p teeny-api --all-targets --features functiongemma3,riscv -- -D warnings
    cargo clippy -p teeny-api --all-targets --no-default-features --features inkling2,riscv -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features functiongemma3,x86 -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features inkling2,x86 -- -D warnings
    cargo clippy -p teeny-api --all-targets --no-default-features --features inkling2,x86 -- -D warnings
    cargo clippy -p teeny-runtime --all-targets --no-default-features --features x86 -- -D warnings
    cargo clippy -p teeny-cli --all-targets --features x86 -- -D warnings
    cargo clippy -p teeny-runtime --all-targets --no-default-features --features host -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features functiongemma3,host -- -D warnings
    cargo clippy -p teeny-cli --all-targets --features host -- -D warnings
    cargo clippy -p teeny-kernels --all-targets --no-default-features --features host,hardware,training -- -D warnings
    cargo clippy -p teeny-llm --all-targets --no-default-features --features inkling2,host -- -D warnings

    # Clippy teeny-api domains
    cargo clippy -p teeny-api --all-targets --no-default-features -- -D warnings
    cargo clippy -p teeny-api --all-targets --no-default-features --features audio -- -D warnings
    cargo clippy -p teeny-api --all-targets --no-default-features --features image -- -D warnings

    # Clippy teeny-bench
    cargo clippy -p teeny-bench --all-targets -- -D warnings
    cargo clippy -p teeny-bench --all-targets --features functiongemma3,cuda -- -D warnings
    cargo clippy -p teeny-bench --all-targets --no-default-features --features inkling2,riscv -- -D warnings
    cargo clippy -p teeny-bench --all-targets --no-default-features --features inkling2,x86 -- -D warnings

    cargo doc --workspace --no-deps --exclude teeny-torch
}

job_test() {
    cargo test --workspace \
        --exclude teeny-cuda \
        --exclude teeny-kernels \
        --exclude teeny-llm \
        --exclude teeny-torch \
        --exclude teeny-triton --exclude teeny-vision
    cargo test -p teeny-kernels --features cuda
    cargo test -p teeny-kernels --no-default-features --features riscv,training
    cargo test -p teeny-api --features audio,image
    cargo test -p teeny-bench
    cargo test -p teeny-bench --no-default-features --features inkling2,riscv
    cargo test -p teeny-llm --no-default-features --features functiongemma3,riscv
    cargo test -p teeny-llm --no-default-features --features inkling2,riscv
    cargo test -p teeny-data --no-default-features --features gguf
}

job_x86_kernels() {
    cargo nextest run -p teeny-kernels --no-default-features \
        --features x86,hardware,training --no-fail-fast
    cargo test -p teeny-kernels --no-default-features --features x86,hardware,training --doc
}

job_x86_apps() {
    cargo test -p teeny-llm --no-default-features --features functiongemma3,x86
    cargo test -p teeny-llm --no-default-features --features inkling2,x86
    cargo test -p teeny-llm --no-default-features --features qwen4,x86
    cargo test -p teeny-runtime --no-default-features --features host
    cargo test -p teeny-cli --features host
    cargo test -p teeny-llm --no-default-features --features functiongemma3,host
    cargo test -p teeny-llm --no-default-features --features inkling2,host
}

job_webapp_ui() {
    (
        cd apps/teeny-webapp/ui
        npm ci --no-audit --no-fund
        npm run type-check
        npm run lint:check
        npm run format:check
        npm test
    )
}

job_riscv_qemu() {
    # TEENYC_CAPABILITY is unset for the generic runs, as on the runner.
    (
        unset TEENYC_CAPABILITY
        ./scripts/test.sh -p teeny-riscv --features qemu -- --test-threads=1
        ./scripts/test.sh -p teeny-kernels --no-default-features \
            --features qemu,hardware,training --no-fail-fast -- --test-threads=1
        ./scripts/test.sh -p teeny-llm --no-default-features \
            --features functiongemma3,qemu --no-fail-fast -- --test-threads=1
        ./scripts/test.sh -p teeny-llm --no-default-features \
            --features inkling2,qemu --no-fail-fast -- --test-threads=1
    )
    TEENYC_CAPABILITY=spacemit-k3 ./scripts/test.sh -p teeny-llm --no-default-features \
        --features inkling2,qemu --no-fail-fast -- --test-threads=1
    # The A100 cores' kernels, under QEMU with their 1024-bit vectors (#349).
    TEENYC_CAPABILITY=spacemit-k3-a100 ./scripts/test.sh -p teeny-kernels --no-default-features \
        --features qemu,hardware,training --no-fail-fast \
        --test test_batched_matmul --test test_linear_ragged --test test_einsum \
        --test test_capture -- --test-threads=1
    # One model on x86 and on RISC-V under QEMU, in one process (#333).
    ./scripts/test.sh -p teeny-kernels --no-default-features \
        --features x86,qemu,hardware,training --test test_two_backends
}

job_book() {
    python3 books/check-includes.py
    python3 books/check-triton-table.py
}

if [ "${1:-}" = "--list" ]; then
    printf '%s\n' "${ALL_JOBS[@]}"
    exit 0
fi

jobs=("$@")
[ ${#jobs[@]} -eq 0 ] && jobs=("${ALL_JOBS[@]}")
for job in "${jobs[@]}"; do
    if ! declare -F "job_${job//-/_}" >/dev/null; then
        echo "scripts/ci.sh: unknown job '$job'; the jobs are: ${ALL_JOBS[*]}" >&2
        exit 2
    fi
done

mkdir -p "$LOG_DIR"
failed=()
for job in "${jobs[@]}"; do
    log="$LOG_DIR/$job.log"
    start=$SECONDS
    printf '%-12s ... ' "$job"
    # Each job stops at its first failing command, like a runner's step. Not run as an `if`
    # condition: bash ignores `set -e` inside one.
    (set -e -o pipefail; "job_${job//-/_}") >"$log" 2>&1
    status=$?
    if [ $status -eq 0 ]; then
        printf 'ok     (%ss)\n' $((SECONDS - start))
    else
        printf 'FAILED (%ss) -- see %s\n' $((SECONDS - start)) "$log"
        failed+=("$job")
    fi
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "failed: ${failed[*]}"
    exit 1
fi
echo "all jobs passed"
