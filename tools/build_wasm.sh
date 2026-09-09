#!/usr/bin/env bash
set -e

echo "=== Building RudyLang WebAssembly (WASM32-WASI) ==="

if command -v emcc >/dev/null 2>&1; then
    emcc src/*/*.c \
        -I include \
        -s WASM=1 \
        -s EXPORTED_FUNCTIONS="['_rudyEvalWasm', '_interpret', '_main']" \
        -s EXPORTED_RUNTIME_METHODS="['ccall', 'cwrap', 'UTF8ToString']" \
        -s ALLOW_MEMORY_GROWTH=1 \
        -O3 \
        -o web/playground/rudy.js
    echo "✓ Built web/playground/rudy.js and web/playground/rudy.wasm"
else
    echo "[!] Emscripten (emcc) not found in PATH. Please install Emscripten SDK to generate production .wasm."
fi
