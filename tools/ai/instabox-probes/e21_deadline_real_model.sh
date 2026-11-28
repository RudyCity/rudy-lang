#!/usr/bin/env bash
# Scoped real GGUF deadline cancellation test. Never runs a server.
set -euo pipefail
if [[ $# -ne 1 || ! -r "$1" ]]; then
  echo "usage: $0 LOCAL_LFM3_GGUF" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT=build/lfm3_e21_deadline_real_model.log
set +e
printf 'a\tHi\nFLUSH\nQUIT\n' |
  RUDY_LFM3_MATVEC_WORKERS=1 RUDY_LFM3_JOB_DEADLINE_MS=1 timeout 105 \
    ./build/lfm3_persistent_queue/rudy_lfm3_queue "$1" 1 > "$OUT" 2>&1
rc=$?
set -e
tail -8 "$OUT"
printf 'REAL_MODEL_DEADLINE_EXIT_CODE=%s\n' "$rc"
if [[ "$rc" -ne 9 ]]; then
  echo "FAIL: expected per-job deadline batch rejection" >&2
  exit 1
fi
grep -q '^READY ' "$OUT"
grep -q '^INFERENCE_FAILED_OR_DEADLINE tenant=a' "$OUT"
if grep -q '^RESULT ' "$OUT"; then
  echo "FAIL: a cancelled job published a completed result" >&2
  exit 1
fi
printf 'PASS real-model job deadline rejected without publishing a result\n'
