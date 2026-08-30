# Rudy GPU — Hybrid Tensor Acceleration Engine

Rudy has a built-in **tensor engine** for multi-dimensional arrays of
`double` values. Operations can run on the **host CPU** (always
available) or on **GPU-style hardware acceleration** when present
(Windows DirectCompute / D3D12 / Vulkan, Linux OpenCL, etc.). The
implementation is in `src/gpu.c`.

> **Authority:** This file documents the behavior implemented in
> `src/gpu.c` and the API declared in `include/rudy/gpu.h`. When the
> source disagrees with this file, this file wins — open a
> `docs:` PR to fix the source.

## What Rudy calls a "tensor"

A tensor is a **dense, row-major, double-precision, N-dimensional
array**. The header is `ObjTensor` in `include/rudy/object.h`:

```c
typedef struct {
    Obj obj;            // GC header
    int* shape;         // e.g. {2, 3} for a 2x3 matrix
    int* strides;       // e.g. {3, 1} for row-major contiguous
    int rank;           // number of dimensions
    int64_t size;       // total number of elements
    double* data;       // heap- or GPU-allocated backing store
    bool isGpu;         // true if `data` is a device pointer
} ObjTensor;
```

* `shape` and `strides` are heap-allocated `int` arrays.
* `data` is either a host pointer (`isGpu == false`) or a
  device pointer (`isGpu == true`).
* **All tensors are GC-managed.** When an `ObjTensor` becomes
  unreachable, its `shape`/`strides`/`data` buffers are freed.

## Module API (Rudy)

```python
import tensor as t

# Create
a = t.zeros([2, 3])           # 2x3 matrix of zeros
b = t.ones([3, 4])            # 3x4 matrix of ones
c = t.from_list([[1, 2], [3, 4]])  # from a nested list

# Arithmetic
d = a + b                      # element-wise add
e = a - b                      # element-wise sub
f = a * 2.0                    # scalar multiply

# Matmul (the only @-supported opcode)
g = a @ b                      # 2x3 @ 3x4 = 2x4 result

# Inspect
print(t.shape(a))              # [2, 3]
print(t.size(a))               # 6
print(t.is_gpu(a))             # False (host)
```

## CPU vs GPU dispatch

Every operation goes through a **dispatch function** that picks the
fastest available path:

| Op              | CPU path              | GPU path        |
|-----------------|-----------------------|-----------------|
| `+` `-` `*` `/` | `gpuVectorOp` loop    | DirectCompute/Vulkan kernel |
| `@` (matmul)    | naive triple loop     | tiled kernel    |
| `zeros` `ones`  | `calloc`              | device alloc + fill |
| `from_list`     | `memcpy` into buffer  | alloc device, copy H->D |

If `gpuIsAvailable()` returns `false`, the dispatch falls back to
the CPU path silently — there is no error. This is why the
`isGpu` flag is informational: scripts can check it but should
not branch on it for performance.

> **Caveat.** The "GPU" backend on non-Windows hosts is currently a
> host-side fallback that reports the device as an
> OpenCL/Vulkan-compatible accelerator. The actual computation still
> runs on the CPU. True device offload requires the
> `RUDY_GPU_BACKEND` build flag and a working OpenCL/Vulkan SDK.

## Memory model

* **Host tensors** (`isGpu == false`) live in regular heap memory.
  Their `data` pointer is `free()`-ed by the GC.
* **Device tensors** (`isGpu == true`) live in GPU-style aligned
  memory. The GC calls `gpuFree()` to release. On Windows this is
  `_aligned_free`; on POSIX it is `posix_memalign`/`free`.
* **H<->D copies.** `t.to_gpu(x)` allocates a device buffer, copies
  `x.data` into it, and returns a new `ObjTensor` with
  `isGpu == true`. `t.to_cpu(y)` does the reverse. Intermediate
  expressions do **not** implicitly move tensors between hosts.
* **No unified memory.** A matrix multiply of two host tensors
  produces a host result; a matrix multiply of two device tensors
  produces a device result. A mixed expression (`host @ device`)
  copies the host operand to the device first.

## Performance characteristics

* The CPU matmul is **naive O(n^3)**. It is fast enough for
  matrices up to ~256x256 but is dominated by cache misses
  beyond that.
* The CPU elementwise ops are **cache-line**-aligned but do not
  use SIMD. AVX2/AVX-512 vectorization is a roadmap item.
* The GPU path is **stub-quality on non-Windows hosts**. Real
  workloads should not expect device offload unless they are
  running on Windows with a DirectCompute-capable GPU.

## Limits

| Limit                          | Value                  |
|--------------------------------|------------------------|
| Maximum rank                   | 8 dimensions           |
| Maximum single dimension       | `INT_MAX` (~2.1B) — but memory will fail long before that |
| Per-tensor memory              | bounded by available RAM / device memory |
| Supported dtype                | `double` only (no `float`, no integer) |

## Safety and correctness

* **All operations are bounds-checked.** Out-of-range shape access
  raises an `IndexError`; mismatched matmul shapes raise a
  `ValueError`.
* **No automatic broadcasting.** `a + b` requires `a` and `b` to
  have the same shape. To broadcast, the user must explicitly
  expand with `t.broadcast_to(a, [m, n])`.
* **Tensor objects are first-class GC citizens.** A tensor that
  goes out of scope is freed at the next collection. There is
  no `t.close()`.

## See also

* `src/gpu.c` — the entire tensor engine, ~370 lines.
* `include/rudy/gpu.h` — the C API.
* `include/rudy/object.h:ObjTensor` — the tensor struct.
* `examples/11_tensor_gpu.rdy` — a working example.
* `examples/26_gpu_acceleration.rdy` — performance demonstration.
* `docs/jit.md` — the JIT does **not** compile tensor ops; they
  go through `gpuMatMul` directly.
* `docs/gc.md` — tensors are GC-managed; their buffers follow the
  normal `Obj*` lifecycle.
