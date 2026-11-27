#!/usr/bin/env bash
# RML22 experimental WSL Linux NVRTC/CUDA FP32 host build, no sudo/system install.
# Requires Linux NVIDIA GPU driver through WSL /usr/lib/wsl/lib/libcuda.so.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WHEELS="$ROOT/build/rml21-parity/linux-cuda-wheels"
DEVICE_SOURCE="$WHEELS/rudy_mmbert_sdpa_device_nvrtc_v4.cu"
STAGE=/tmp/rudy-rml22-cuda
NVRTC="$STAGE/nvidia/cuda_nvrtc"
RUNTIME="$STAGE/nvidia/cuda_runtime"
DEST="$ROOT/build/rml22-parity/linux-real-gpu"
mkdir -p "$STAGE" "$DEST"
python3 - "$WHEELS" "$STAGE" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import sys
wheels,dest=map(Path,sys.argv[1:])
wanted=["nvidia_cuda_nvrtc_cu12-12.6.85","nvidia_cuda_runtime_cu12-12.6.77"]
for prefix in wanted:
    files=list(wheels.glob(prefix+"*.whl"))
    if len(files)!=1:raise RuntimeError("MISSING_UNIQUE_PINNED_CUDA_WHEEL: "+prefix)
    with ZipFile(files[0]) as z:z.extractall(dest)
PY
test -f "$DEVICE_SOURCE"
test -f "$ROOT/src/cuda/rudy_mmbert_sdpa_f32.cu"
# Fail if generated scratch device kernels came from a different canonical source.
MODEL_SHA="$(sha256sum "$ROOT/src/cuda/rudy_mmbert_sdpa_f32.cu" | cut -d' ' -f1)"
grep -F "Generated from pinned canonical CUDA source: $MODEL_SHA" "$DEVICE_SOURCE" >/dev/null
g++ -std=c++17 -O2 -fPIC -shared -Wall -Wextra \
  -I"$RUNTIME/include" -I"$NVRTC/include" \
  "$ROOT/tools/ai/rml21_cuda_nvrtc_linux_host.cpp" \
  -L"$NVRTC/lib" -l:libnvrtc.so.12 \
  -L/usr/lib/wsl/lib -lcuda \
  -Wl,-rpath,"$NVRTC/lib" -Wl,-rpath,/usr/lib/wsl/lib \
  -o "$STAGE/librudy_mmbert_cuda_nvrtc_deterministic.so"
if [ ! -e "$DEST/librudy_mmbert_cuda_nvrtc_deterministic.so" ]; then
  cp "$STAGE/librudy_mmbert_cuda_nvrtc_deterministic.so" "$DEST/"
elif ! cmp -s "$STAGE/librudy_mmbert_cuda_nvrtc_deterministic.so" "$DEST/librudy_mmbert_cuda_nvrtc_deterministic.so"; then
  echo "RML22_IMMUTABLE_LINUX_SO_MISMATCH" >&2
  exit 11
fi
sha256sum "$STAGE/librudy_mmbert_cuda_nvrtc_deterministic.so" "$DEVICE_SOURCE"
echo RML22_LINUX_GPU_SO_REPRODUCIBLE_BUILD_PASS
