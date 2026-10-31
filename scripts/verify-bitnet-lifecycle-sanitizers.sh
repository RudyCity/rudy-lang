#!/usr/bin/env bash
# Reproducible Linux/WSL GCC sanitizer certification gate for native BitNet
# Usage: bash scripts/verify-bitnet-lifecycle-sanitizers.sh [all|asan|tsan]
set -euo pipefail
mode="${1:-all}"
case "$mode" in all|asan|tsan) ;; *) echo "Usage: $0 [all|asan|tsan]" >&2; exit 2;; esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
command -v gcc >/dev/null || { echo "gcc unavailable" >&2; exit 2; }
[[ -f models/ggml-model-i2_s.gguf ]] || {
    echo "Real GGUF fixture missing: models/ggml-model-i2_s.gguf (cannot certify)" >&2
    exit 2
}

tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "$tmp_dir"' EXIT
sources=(
    tests/native_bitnet_lifecycle_sanitizer.c
    src/ai/native/bitnet.c
    src/ai/native/model.c
    src/ai/native/tensor.c
    src/ai/rudy_tensor_mmap_adapter.c
    src/ai/native/cpu/scalar.c
)
common=(
    -D_POSIX_C_SOURCE=200809L -std=c11 -O1 -g
    -Wall -Wextra -pthread -fno-omit-frame-pointer
    -ffunction-sections -fdata-sections -Iinclude
)
build_run() {
    local sanitizer="$1"
    local out="$tmp_dir/rudy-native-${sanitizer//,/-}"
    echo "GCC: $(gcc --version | head -1)"
    echo "Building native BitNet lifecycle harness with $sanitizer"
    gcc "${common[@]}" "-fsanitize=$sanitizer" "${sources[@]}" \
        -Wl,--gc-sections -Wl,--wrap=malloc -lm -o "$out"
    echo "Running $sanitizer on real model and concurrency/fault-injection fixtures"
    if [[ "$sanitizer" == "thread" ]]; then
        TSAN_OPTIONS=halt_on_error=1 "$out"
    else
        ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
        UBSAN_OPTIONS=halt_on_error=1 "$out"
    fi
    echo "PASS: $sanitizer"
}
if [[ "$mode" == all || "$mode" == asan ]]; then build_run address,undefined; fi
if [[ "$mode" == all || "$mode" == tsan ]]; then build_run thread; fi
echo "RUDY BITNET NATIVE LIFECYCLE SANITIZER GATE: PASS"
