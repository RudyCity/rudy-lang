#!/usr/bin/env bash
#
# Build the Rudy libFuzzer targets.
#
#   Requirements: Clang 14+ (libFuzzer lives in compiler-rt), Linux.
#   Usage:
#     ./fuzz/build.sh                  # build every target
#     ./fuzz/build.sh run 60           # build, then fuzz the compiler for 60s
#     ./fuzz/build.sh run-parsers 60   # build, then fuzz the 4 model parsers for 60s each
#     ./fuzz/build.sh run-all 60       # build, then do both of the above
#     ./fuzz/build.sh clean            # remove fuzz/build/
#
# Targets (all live in fuzz/build/):
#   compile_fuzzer       compile()            - language frontend (fuzz/compile_fuzzer.c)
#   gguf_parse_fuzzer    convertGgufToRmdl()  - GGUF importer (src/ai/ai_gguf_converter.c)
#   rmdl_load_fuzzer     rmdlLoadModel()/rmdlLoadModelMmap() - RMDL container
#                                             (src/ai/ai_model_format.c)
#   lora_load_fuzzer     rmdlLoraLoad()       - LoRA adapters (src/ai/ai_rmdl_lora.c)
#   onnx_import_fuzzer   onnxImportFile()     - ONNX protobuf importer
#                                             (src/ai/onnx_import.c)
#
# Why one compile pass and five links instead of five full builds: every
# harness links the same runtime (all of src/ except main.c/repl.c, the
# stubs, and QuickJS when the submodule is present), so compiling each
# translation unit once into fuzz/build/obj and linking five binaries
# keeps the CI cost at the old single-target build, plus a few seconds
# of linking.
#
# The -fsanitize split below is the documented libFuzzer contract:
#   -fsanitize=fuzzer-no-link at compile time instruments the
#   translation units with sanitizer coverage (trace-cmp/gep/div) but
#   does not pull in the fuzzer runtime;
#   -fsanitize=fuzzer at link time adds libclang_rt.fuzzer, which
#   supplies main() and the mutation engine.
# Both halves keep address,undefined and -fno-sanitize-recover=all, so
# a UB hit aborts and is reported as a crash exactly like an ASan hit.
#
# After a crash, libFuzzer writes a reproducer to fuzz/build/crash-*.
# Re-run it without -close_fd_mask to get the full sanitizer report:
#   ./fuzz/build/rmdl_load_fuzzer fuzz/build/crash-<hash>

set -euo pipefail

FUZZ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$FUZZ_DIR/.." && pwd)"
BUILD_DIR="$FUZZ_DIR/build"
OBJ_DIR="$BUILD_DIR/obj"

CC="${CC:-clang}"

# -O1 is the sweet spot: high enough for code layout to look like
# release, low enough that the source maps back accurately. -g adds
# debug info.
CFLAGS_COMMON=(-g -O1 -fno-omit-frame-pointer)
COMPILE_SAN=(-fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all)
LINK_SAN=(-fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all)
DEFINES=(-D_GNU_SOURCE '-DCONFIG_VERSION="0.8.0"')
INCLUDES=(
    -I"$ROOT_DIR/include"
    -I"$ROOT_DIR/third_party/quickjs"
    -I"$ROOT_DIR/third_party/llama.cpp/include"
    -I"$ROOT_DIR/third_party/llama.cpp/ggml/include"
    # src/ai/onnx_engine.c includes <onnxruntime_c_api.h> unconditionally;
    # the main build gets this from CMakeLists.txt, the fuzz build has to
    # add it or the whole link is missing the ONNX engine entry points.
    -I"$ROOT_DIR/third_party/onnxruntime/include"
    # src/polyglot/webgpu_native.c uses the vendored WebGPU C API header.
    -I"$ROOT_DIR/third_party/webgpu/include"
)
LIBS=(-lm -lpthread -ldl)

usage() {
    # Print the leading comment block of this script as the help text.
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
}

case "${1:-build}" in
    build|run|run-parsers|run-all) ;;
    clean)
        rm -rf "$BUILD_DIR"
        echo "==> Removed $BUILD_DIR"
        exit 0
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        echo "FATAL: unknown mode '${1}'" >&2
        usage >&2
        exit 2
        ;;
esac

# libFuzzer only exists in Clang's compiler-rt. Keep this a warning (not a
# hard failure) so a wrong CC reports the real compiler error further down
# instead of a second opinion about it here.
CC_VERSION="$("$CC" --version 2>/dev/null | head -n 1 || true)"
case "$CC_VERSION" in
    *clang*|*Clang*) ;;
    *)
        echo "WARNING: CC=$CC does not look like Clang; libFuzzer needs Clang 14+." >&2
        echo "         Override with CC=clang ./fuzz/build.sh" >&2
        ;;
esac

# QuickJS configuration. The fuzz build links the vendored engine when it
# is present (the CI checkout is recursive), and then it must be exactly
# one of the two QuickJS variants - the same switch CMakeLists.txt makes
# with `if(NOT TARGET quickjs)`. quickjs_bridge*.c and quickjs_disabled.c
# both define the qjs* API (qjsAwaitPromise, qjsEvalAsync, ...), so
# compiling "every .c file under src/" defines each of those twice and
# the link dies with a multiple-definition error instead of producing a
# fuzzer.
QJS_SRC_FILES=()
HAVE_QJS=0
if [ -f "$ROOT_DIR/third_party/quickjs/quickjs.c" ]; then
    HAVE_QJS=1
    for q in quickjs.c quickjs-libc.c libregexp.c libunicode.c dtoa.c; do
        QJS_SRC_FILES+=("$ROOT_DIR/third_party/quickjs/$q")
    done
fi

# Build every .c file except:
#   - main.c / repl.c: the standalone binary entry points collide with
#     libFuzzer's main(), and the fuzz targets never run the CLI;
#   - mmbert_pipeline.c: its tokenizer/encoder come from pinned Rust cdylibs
#     (rudy_mmbert_tokenizer / rudy_mmbert_safetensors) that this link does
#     not carry; the tool project under tools/ai/rml12_native_pipeline builds
#     it against them;
#   - the QuickJS variant that is not part of this configuration.
# fuzz/stubs.c closes the link for the CLI helpers the remaining
# translation units still reference.
FIND_ARGS=("$ROOT_DIR/src" -name '*.c' ! -name 'main.c' ! -name 'repl.c'
           ! -name 'mmbert_pipeline.c')
if [ "$HAVE_QJS" -eq 1 ]; then
    FIND_ARGS+=(! -name 'quickjs_disabled.c')
else
    FIND_ARGS+=(! -name 'quickjs_bridge.c' ! -name 'quickjs_bridge_core.c' \
                ! -name 'quickjs_bridge_eval.c' ! -name 'quickjs_bridge_node.c')
fi
mapfile -t SRC_FILES < <(find "${FIND_ARGS[@]}" | sort)

if [ "${#SRC_FILES[@]}" -eq 0 ]; then
    echo "FATAL: no source files found under $ROOT_DIR/src"
    exit 1
fi

mkdir -p "$BUILD_DIR" "$OBJ_DIR"

# src/... -> build/obj/src/....o (the tree shape is mirrored because a
# flat object directory would clobber same-named sources in different
# folders).
object_path() {
    local rel="${1#"$ROOT_DIR"/}"
    printf '%s/%s.o\n' "$OBJ_DIR" "${rel%.c}"
}

echo "==> Building fuzz objects"
echo "    CC=$CC"
echo "    CFLAGS=${CFLAGS_COMMON[*]} ${COMPILE_SAN[*]} ${DEFINES[*]}"
echo "    Sources: ${#SRC_FILES[@]} runtime + ${#QJS_SRC_FILES[@]} QuickJS"

OBJECTS=()
for src in "${SRC_FILES[@]}"; do
    obj="$(object_path "$src")"
    mkdir -p "$(dirname "$obj")"
    "$CC" "${CFLAGS_COMMON[@]}" "${COMPILE_SAN[@]}" \
        "${DEFINES[@]}" "${INCLUDES[@]}" \
        -c "$src" -o "$obj"
    OBJECTS+=("$obj")
done

QJS_OBJECTS=()
for src in "${QJS_SRC_FILES[@]}"; do
    obj="$(object_path "$src")"
    mkdir -p "$(dirname "$obj")"
    "$CC" "${CFLAGS_COMMON[@]}" "${COMPILE_SAN[@]}" \
        "${DEFINES[@]}" "${INCLUDES[@]}" \
        -c "$src" -o "$obj"
    QJS_OBJECTS+=("$obj")
done

# Link one harness: its own translation unit + the shared CLI stubs +
# every runtime object + QuickJS.
link_target() {
    local name="$1"
    shift
    "$CC" "${CFLAGS_COMMON[@]}" "${LINK_SAN[@]}" \
        "${DEFINES[@]}" "${INCLUDES[@]}" \
        "$@" "$FUZZ_DIR/stubs.c" \
        "${OBJECTS[@]}" "${QJS_OBJECTS[@]}" \
        "${LIBS[@]}" \
        -o "$BUILD_DIR/$name"
    echo "==> Built $BUILD_DIR/$name"
}

link_target compile_fuzzer       "$FUZZ_DIR/compile_fuzzer.c"
link_target gguf_parse_fuzzer    "$FUZZ_DIR/gguf_parse_fuzzer.c"
link_target rmdl_load_fuzzer     "$FUZZ_DIR/rmdl_load_fuzzer.c"
link_target lora_load_fuzzer     "$FUZZ_DIR/lora_load_fuzzer.c"
link_target onnx_import_fuzzer   "$FUZZ_DIR/onnx_import_fuzzer.c"

PARSER_TARGETS=(gguf_parse_fuzzer rmdl_load_fuzzer lora_load_fuzzer onnx_import_fuzzer)
PARSER_SEEDS=(gguf rmdl lora onnx)

run_compiler() {
    local secs="$1"
    local seed="$FUZZ_DIR/seed"
    if [ ! -d "$seed" ]; then
        echo "FATAL: seed directory not found: $seed" >&2
        exit 1
    fi
    echo "==> Fuzzing compile_fuzzer for ${secs}s (corpus: $seed)"
    "$BUILD_DIR/compile_fuzzer" "$seed" \
        -max_total_time="$secs" \
        -print_final_stats=1 \
        -artifact_prefix="$BUILD_DIR/"
}

run_parsers() {
    local secs="$1"
    local i bin corpus log rc
    for i in "${!PARSER_TARGETS[@]}"; do
        bin="$BUILD_DIR/${PARSER_TARGETS[$i]}"
        corpus="$FUZZ_DIR/seed/${PARSER_SEEDS[$i]}"
        log="$BUILD_DIR/${PARSER_TARGETS[$i]}.log"
        if [ ! -x "$bin" ]; then
            echo "FATAL: $bin missing (build failed?)" >&2
            exit 1
        fi
        if [ ! -d "$corpus" ]; then
            echo "FATAL: seed corpus missing: $corpus" >&2
            exit 1
        fi
        echo "==> Fuzzing ${PARSER_TARGETS[$i]} for ${secs}s (corpus: $corpus)"
        echo "    parser diagnostics + libFuzzer status -> $log"
        rc=0
        "$bin" "$corpus" \
            -max_total_time="$secs" \
            -print_final_stats=1 \
            -artifact_prefix="$BUILD_DIR/" \
            2>"$log" || rc=$?
        if [ "$rc" -eq 0 ]; then
            tail -n 8 "$log"
        else
            echo "!! ${PARSER_TARGETS[$i]} exited $rc - last 80 log lines:" >&2
            tail -n 80 "$log" >&2
            exit "$rc"
        fi
    done
}

SECONDS_LIMIT="${2:-60}"

case "${1:-build}" in
    run)
        run_compiler "$SECONDS_LIMIT"
        ;;
    run-parsers)
        run_parsers "$SECONDS_LIMIT"
        ;;
    run-all)
        run_compiler "$SECONDS_LIMIT"
        run_parsers "$SECONDS_LIMIT"
        ;;
esac
