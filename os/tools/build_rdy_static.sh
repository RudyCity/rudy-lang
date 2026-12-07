#!/bin/bash
# Build a fully static (musl) Rudy interpreter for RudyOS.
#
# Fallback note (AGENTS.md rule 5/6): this is a host-side *build* script; it is
# Bash because it drives gcc/ld over the repo's C sources. The canonical Rudy
# tooling (image.rdy, emit_blob.rdy, ...) stays in Rudy. The static interpreter
# it produces is real Rudy (same compiler/VM/stdlib sources) and is what
# RudyOS runs in ring 3; the only non-Rudy parts here are the host compiler
# invocations, which Rudy cannot perform on itself yet.
#
# Uses the Alpine musl libc + headers already extracted under
# os/build/bb/musl (see os/tools/get_musl.sh / build_musltest.sh for how that
# tree is obtained). QuickJS's libc helpers are replaced by no-op stubs: the
# RudyOS build only needs the language runtime, not the JS std/os modules.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
MUSL=os/build/bb/musl/root-musl-dev
OUT=os/build/rdy_static
LOG=os/build/musl_rdy.log
rm -rf "$OUT"; mkdir -p "$OUT"
GCCINC=$(gcc -print-file-name=include)
CFLAGS="-O2 -std=gnu11 -fno-pie -fno-stack-protector -fno-asynchronous-unwind-tables \
 -w -Iinclude -isystem third_party/quickjs \
 -Ithird_party/llama.cpp/include -Ithird_party/llama.cpp/ggml/include \
 -Ithird_party/onnxruntime/include -Ithird_party/webgpu/include \
 -isystem $MUSL/usr/include -isystem $GCCINC"
: > "$LOG"
tr ' ' '\n' < build-wsl-gcc/CMakeFiles/rudy.dir/link.txt \
  | grep '^CMakeFiles/rudy.dir/.*\.c\.o$' \
  | sed 's|^CMakeFiles/rudy.dir/||; s|\.c\.o$|.c|' > "$OUT/sources.txt"
for q in quickjs libregexp libunicode dtoa; do
  echo "third_party/quickjs/$q.c" >> "$OUT/sources.txt"
done

cat > "$OUT/qjs_stubs.c" <<'EOF'
#include "quickjs.h"
#include "quickjs-libc.h"
JSModuleDef *js_init_module_std(JSContext *ctx, const char *n) { (void)ctx; (void)n; return 0; }
JSModuleDef *js_init_module_os(JSContext *ctx, const char *n) { (void)ctx; (void)n; return 0; }
void js_std_add_helpers(JSContext *ctx, int argc, char **argv) { (void)ctx; (void)argc; (void)argv; }
void js_std_init_handlers(JSRuntime *rt) { (void)rt; }
void js_std_free_handlers(JSRuntime *rt) { (void)rt; }
int js_std_loop_once(JSContext *ctx) { (void)ctx; return 0; }
JSModuleDef *js_module_loader(JSContext *ctx, const char *n, void *o, JSValueConst a) {
    (void)ctx; (void)n; (void)o; (void)a; return 0;
}
EOF
echo "$OUT/qjs_stubs.c" >> "$OUT/sources.txt"
wc -l "$OUT/sources.txt" >> "$LOG"

ok=0; fail=0
while read -r src; do
  obj="$OUT/$(echo "$src" | tr '/' '_').o"
  if gcc $CFLAGS -c "$src" -o "$obj" >> "$LOG" 2>&1; then
    ok=$((ok+1))
  else
    fail=$((fail+1))
    echo "FAILED: $src" >> "$LOG"
  fi
done < "$OUT/sources.txt"
echo "compiled ok=$ok fail=$fail" >> "$LOG"
if [ "$fail" -ne 0 ]; then
  grep -E 'error: ' "$LOG" | head -20 >> "$LOG"
  echo "MUSL_RDY_RESULT=COMPILE_FAILED" >> "$LOG"
  exit 1
fi

echo "== linking static" >> "$LOG"
gcc -static -no-pie -nostdlib -o "$OUT/rudy_static" \
  "$MUSL/usr/lib/crt1.o" "$MUSL/usr/lib/crti.o" \
  $(ls "$OUT"/*.o) \
  -Wl,--start-group "$MUSL/usr/lib/libc.a" "$MUSL/usr/lib/libm.a" \
    "$MUSL/usr/lib/libpthread.a" -lgcc -lgcc_eh -Wl,--end-group \
  "$MUSL/usr/lib/crtn.o" >> "$LOG" 2>&1
rc=$?
echo "link rc=$rc" >> "$LOG"
if [ "$rc" -ne 0 ]; then
  grep -E 'undefined reference|error' "$LOG" | sed 's/.*undefined reference to/undef:/' | sort -u | head -60 >> "$LOG"
  echo "MUSL_RDY_RESULT=LINK_FAILED" >> "$LOG"
  exit 1
fi
file "$OUT/rudy_static" >> "$LOG"
ls -l "$OUT/rudy_static" >> "$LOG"
echo "MUSL_RDY_RESULT=OK" >> "$LOG"
