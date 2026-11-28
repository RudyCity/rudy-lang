#!/usr/bin/env bash
# R8-E24: production-safe *probe*, NOT deployment. First-party Rudy native only.
# Reuse an existing Instabox terminal; no service restarts, new ports, or downloads.
set -euo pipefail
umask 077
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
HOSTDIR="${RUDY_E24_HOSTDIR:-/data/workspace/rudy-lfm3-r8e12-20261102}"
EXE="${RUDY_E24_NATIVE_EXE:-$ROOT/build/lfm3_persistent_queue/rudy_lfm3_queue}"
MODEL="${RUDY_E24_Q6_MODEL:-$HOSTDIR/LFM3-1.7B-Q6_K.gguf}"
OUTDIR="${RUDY_E24_OUTDIR:-$ROOT/build/r8e24_instabox}"
REPEATS="${RUDY_E24_REPEATS:-1}"
CONCURRENCY="${RUDY_E24_CONCURRENCY:-1}"
if [[ "$CONCURRENCY" != 1 && "$CONCURRENCY" != 2 ]]; then
  echo "Refusing shared-host concurrency beyond 1/2" >&2
  exit 2
fi
if ! [[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || (( REPEATS > 30 )); then
  echo "Refusing invalid repetition count" >&2
  exit 2
fi
test -x "$EXE" || { echo "Missing first-party Rudy native queue binary" >&2; exit 2; }
test -r "$MODEL" || { echo "Missing official Q6_K model" >&2; exit 2; }
test "$(stat -c '%s' "$MODEL")" = 1427638304 || {
  echo "Official Q6 model size mismatch" >&2
  exit 2
}
mkdir -p "$OUTDIR"
printf 'tenant_a\tBerapa hasil 12 dikali 7?\ntenant_b\tBerapa hasil 12 dikali 7?\nFLUSH\nQUIT\n' > "$OUTDIR/requests.txt"
export RUDY_LFM3_MATVEC_WORKERS=2
export RUDY_LFM3_JOB_DEADLINE_MS=120000
python3 tools/ai/rudy_r8e24_linux_resource_probe.py \
  --exe "$EXE" --arg="$MODEL" --arg=1 \
  --model "$MODEL" \
  --model-sha256 54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6 \
  --stdin-file "$OUTDIR/requests.txt" \
  --expect-marker 'EXIT_OK served=2 model_loads=1' \
  --expected-first-id 24359 --expected-result-count 2 \
  --cgroup-root /sys/fs/cgroup --require-4vcpu-8gib \
  --health-url http://127.0.0.1:8080/health \
  --concurrency "$CONCURRENCY" --repetitions "$REPEATS" \
  --timeout-s 180 --min-available-mib 3000 --nice-level 12 \
  --output "$OUTDIR/rudy-e24-q6-live.json"
echo 'RUDY_R8E24_PROBE_COMPLETE: inspect JSON, service health and cgroup events before GO'
