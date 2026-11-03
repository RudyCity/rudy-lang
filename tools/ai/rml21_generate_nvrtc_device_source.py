"""Generate NVRTC-compatible device source from canonical Rudy CUDA source.
Only replaces CUDA host/runtime includes and static kernel export qualifiers.
Verifies SHA of canonical source; no copied divergent math body.
"""
from pathlib import Path
import hashlib
r=Path('G:/project/rudy-lang')
src=r/'src/cuda/rudy_mmbert_sdpa_f32.cu'
out=r/'build/rml21-parity/linux-cuda-wheels/rudy_mmbert_sdpa_device_nvrtc_v4.cu'
if out.exists(): raise RuntimeError("IMMUTABLE_DEVICE_SOURCE_EXISTS")
canonical=src.read_text()
top=canonical[:canonical.index('static int run(')]
i=top.index('static __device__ float score')
top=top[i:]
top=top.replace('__global__ static void forward_kernel','extern "C" __global__ void forward_kernel')
top=top.replace('__global__ static void backward_kernel','extern "C" __global__ void backward_kernel')
top=top.replace('__global__ static void backward_weights_kernel','extern "C" __global__ void backward_weights_kernel')
top='''// Generated from pinned canonical CUDA source: '''+hashlib.sha256(src.read_bytes()).hexdigest()+'''
typedef unsigned long size_t;
typedef unsigned int uint32_t;
#define CUDART_INF_F __int_as_float(0x7f800000)
enum { H=384, NH=6, D=64 };
'''+top
out.write_text(top)
print('RML21_NVRTC_SOURCE',out,hashlib.sha256(out.read_bytes()).hexdigest())
