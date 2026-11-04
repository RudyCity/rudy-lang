#!/usr/bin/env bash
# Build/test the bounded native LFM3 POSIX queue without touching CMake.
# With one GGUF argument, run two synthetic sessions using one model.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT=build/lfm3_persistent_queue
mkdir -p "$OUT"
gcc -O3 -std=c11 -Wall -Wextra -Werror -Iinclude \
  -c tools/ai/lfm3_posix_persistent_queue.c -o "$OUT/runner.o"
gcc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -pthread \
  -Iinclude -Isrc/ai/native -o "$OUT/rudy_lfm3_queue" \
  "$OUT/runner.o" \
  src/ai/rudy_tensor_mmap_adapter.c \
  src/ai/native/{model,tensor,tokenizer,lfm3,lfm3_shortconv,lfm3_attention,lfm3_kv_fp16,lfm3_attention_model,lfm3_ffn,lfm3_forward,lfm3_sampling,lfm3_generate,lfm3_chat}.c \
  src/ai/native/cpu/{scalar,lfm3_qk,lfm3_qk_avx2,lfm3_matvec}.c \
  -lm
python3 tools/ai/lfm3_persistent_queue_contract.py "$OUT/rudy_lfm3_queue"
echo QUEUE_COMPILE_CONTRACT_PASS
if [ "$#" -gt 1 ];then echo "Usage: $0 [AUTHENTIC_OFFICIAL_Q6_GGUF]" >&2;exit 2;fi
if [ "$#" -eq 1 ];then
  MODEL="$1"
  test -r "$MODEL"
  test "$(stat -c '%s' "$MODEL")" = 1427638304
  printf '%s  %s\n' \
      54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6 \
      "$MODEL" | sha256sum -c -
  test "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200
  available="$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
  test "$available" -ge 3000000
  printf 'tenant_a\tBerapa hasil 12 dikali 7?\ntenant_b\tBerapa hasil 12 dikali 7?\nFLUSH\nQUIT\n' |
    RUDY_LFM3_MATVEC_WORKERS=2 nice -n 12 timeout 125 "$OUT/rudy_lfm3_queue" "$MODEL" 1 |
    tee "$OUT/live_two_tenants.log"
  grep -q 'EXIT_OK served=2 model_loads=1' "$OUT/live_two_tenants.log"
  test "$(grep -c 'first_id=24359' "$OUT/live_two_tenants.log")" = 2
  test "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200
  echo LIVE_TWO_TENANT_Q6_PASS
fi
