---
name: rudy-perf-engineering
description: Rudy (RudyLang) performance engineering reference - JIT compilation (compile_loop, compile_binary, machine code emission), GPU acceleration (gpu.is_available, gpu.device_name, host-device hybrid architecture), tensor engine (tensor.from_list, matmul @, sum/mean/max/min, transpose, to_gpu/to_cpu, relu/sigmoid), super-instructions (OP_INCR_LOCAL, OP_DECR_LOCAL, OP_GET_GLOBAL_SLOT), and generational GC tuning (Gen 0/1, write barriers, remembered sets, --profile). Use when optimizing hot loops, choosing between interp/JIT/GPU, reducing GC pause time, or diagnosing performance regressions. Do NOT use for: core syntax (use rudy-syntax-fundamentals), async/threading/actor (use rudy-concurrency), stdlib APIs (use rudy-stdlib), build/CLI (use rudy-tooling), or compiler/VM internals (use rudy-internals).
---

# rudy-perf-engineering

Performance reference for Rudy (RudyLang v7.7.0). Covers the three execution tiers (interpreter, JIT, GPU), the tensor engine, super-instruction opcodes, GC tuning, profiling, and known anti-patterns. Source-grounded in `src/jit.c`, `src/gpu.c`, `src/builtin.c`, `src/compiler.c`, `src/vm.c`, `src/memory.c`.

## Performance Tiers

Rudy has four execution tiers. Pick by workload shape, not by default. The interpreter (stack-based bytecode VM with NaN-tagged `Value`s) is the floor; the hardware SIMD engine utilizes 256-bit AVX2 vector instructions with CPU detection; the JIT emits real x86_64 / ARM64 machine code into an RWX page; the GPU tier offloads tensor ops to CUDA via the `gpu` and `tensor` modules. Scalar control flow always stays on CPU - only the arithmetic inner loops migrate.

- **Interpreter (default)**: best for control-heavy code, I/O, allocations, branching, anything that calls back into Rudy. Bytecode is compact and dispatch is one indirect jump per opcode.
- **Hardware SIMD (`import simd`)**: best for contiguous vector/matrix math, autograd differentiation, activations (`gelu`, `relu`, `sigmoid`, `tanh`), metrics (`cosine_similarity`), and top-k selection with 256-bit AVX2 hardware acceleration and runtime CPU detection (`simd.is_available()`, `simd.avx2_available()`). Transparently handles both tensors and lists.
- **JIT (`jit.compile_loop`)**: best for tight numeric loops with no Rudy callbacks, no list/dict allocations, no I/O. Pays back once a hot loop exceeds a few thousand iterations and stays purely arithmetic.
- **GPU (`gpu.is_available` + `tensor.to_gpu` / `t.to_gpu()`)**: best for dense tensor ops where the host-to-device transfer is amortized over many flops. Below ~10000 elements per op, the transfer dominates and CPU is faster.

The tiers compose. A program can keep its outer loop in Rudy, dispatch a tensor op to the GPU, run SIMD vector math on CPU tensors, then keep accumulating a scalar running sum in interpreted Rudy.

## Hardware SIMD Vectorization (`import simd`)

The `simd` standard library module exposes 256-bit AVX2 hardware-accelerated vectorization routines with dynamic CPU detection (`simd.is_available()`, `simd.avx2_available()`). It seamlessly supports both Rudy lists and high-performance `tensor` objects.

API & Operations:
- **Fused Multiply-Add**: `simd.fma(a, b, c)` -> returns `a * b + c` vectorized without rounding intermediate products.
- **Reductions & Statistics**: `simd.sum(v)`, `simd.min(v)`, `simd.max(v)`, `simd.variance(v, [unbiased])`, `simd.std(v, [unbiased])`, `simd.normalize(v, [eps])`, `simd.cumsum(v)`.
- **Element-wise Math**: `simd.exp(v)`, `simd.log(v)`, `simd.sqrt(v)`, `simd.abs(v)`, `simd.pow(v, exp)`, `simd.clamp(v, min, max)`, `simd.tanh(v)`.
- **Vector Arithmetic**: `simd.add(a, b)`, `simd.sub(a, b)`, `simd.mul(a, b)`, `simd.div(a, b)`, `simd.scale(v, scalar)`, `simd.dot(a, b)`, `simd.norm(v)`.
- **Neural Activations & Metrics**: `simd.relu(v)`, `simd.gelu(v)`, `simd.silu(v)`, `simd.sigmoid(v)`, `simd.softmax(v)`, `simd.cosine_similarity(a, b)`, `simd.topk(v, k)`, `simd.argmax(v)`, `simd.argmin(v)`.

## tensor (N-D Array Engine)

The `tensor` module is Rudy's N-dimensional array type. Tensors carry shape, dtype (float64 by default), and a device tag (`cpu` or `gpu`). Most ops return a new tensor; reductions return a scalar; element-wise ops are broadcast over the standard NumPy/PyTorch rules. Element-wise arithmetic uses overloaded `+ - * /`, and `A @ B` is matrix multiplication. Methods like `.sum()`, `.mean()`, `.max()`, `.min()`, `.transpose()`, `.to_gpu()`, `.to_cpu()`, `.relu()`, `.sigmoid()` are dispatched on the tensor object.

API:

- `tensor.zeros([rows, cols])`, `tensor.ones([rows, cols])`, `tensor.randn([rows, cols])` - allocate by shape list.
- `tensor.from_list(nested_list)` - infer shape from a nested Python-like literal.
- `tensor.matmul(A, B)` - explicit matmul function.
- Element-wise (return new tensor): `A + B`, `A - B`, `A * B`, `A / B`, and `A @ B`.
- Reductions: `t.sum()`, `t.mean()`, `t.max()`, `t.min()`.
- Layout: `t.transpose()`.
- Activation: `t.relu()`, `t.sigmoid()`.
- Device: `t.to_gpu()` / `t.cuda()`, `t.to_cpu()` / `t.cpu()`.

Example (adapted from `examples/11_tensor_gpu.rdy`):

```
import tensor

A = tensor.from_list([[1.0, 2.0], [3.0, 4.0]])
B = tensor.from_list([[5.0, 6.0], [7.0, 8.0]])
print(A + B)        # element-wise add
print(A @ B)        # matmul
print(A.sum())      # scalar reduction
print(A.transpose())
```

Gotcha: `tensor.from_list` flattens Python-like nested literals into a contiguous float64 buffer; shape is inferred at runtime and an inconsistent rank raises a runtime error. Mixed-shape arithmetic falls back to broadcasting rules, not implicit reshape.

## GPU Acceleration & Native CUDA Autograd (`import gpu`, `import torch`)

The `gpu` and `torch` modules probe the device and expose GPU-resident array construction, autograd backpropagation, and transformer acceleration. The tensor engine transparently dispatches ops to the device when a tensor's device tag is `cuda` or `gpu`. Rudy features direct in-VRAM GEMM (`@`), zero-copy host buffer reclaim, scaled dot-product attention (SDPA), modern activation kernels, robust losses, and hardware-accelerated elementwise math on CUDA 12.6.

API:

- `gpu.is_available()` / `torch.cuda.is_available()` -> bool - probe for a CUDA device.
- `gpu.device_name()` / `torch.cuda.get_device_name(0)` -> str - e.g. `"NVIDIA GeForce RTX 3070 Ti Laptop GPU"`.
- `gpu.device_count()` / `torch.cuda.device_count()` -> int - number of visible devices.
- `gpu.memory_info()` -> dict with `free`/`total` bytes; `torch.cuda.memory_allocated()` -> int bytes.
- GPU-native constructors: `gpu.zeros(shape)`, `gpu.ones(shape)`, `gpu.randn(shape)`, `gpu.from_list(nested)` or `torch.randn(shape).to("cuda")`.
- Cross-device moves: `tensor.to_gpu(t)` or `t.to("cuda")` / `t.cuda()`; reverse with `t.to("cpu")` / `t.cpu()`.
- GPU synchronization & memory clearing: `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`.

When GPU pays off: typically `N >= ~10000` elements per op, or matmul on `>= 256x256` matrices, or element-wise ops on `>= 1MB` tensors. In-VRAM chained operations (such as multi-layer neural forward/backward passes or SDPA attention) stay entirely in device VRAM without PCIe transfer overhead.

Example:

```
import tensor
import gpu

if gpu.is_available():
    print("Device:", gpu.device_name())
    A = tensor.to_gpu(tensor.from_list([[1.0, 2.0], [3.0, 4.0]]))
    B = tensor.to_gpu(tensor.from_list([[5.0, 6.0], [7.0, 8.0]]))
    C = A @ B
    print(C.to_cpu())
else:
    print("No CUDA device; running on CPU")
```

Gotcha: every `t.to_gpu()` / `t.to_cpu()` call is a synchronous PCIe copy; calling them inside a per-iteration loop will erase any kernel speedup. Pin once, do many ops, copy back once.

## JIT (Loop Compilation to Machine Code)

The JIT in `src/jit.c` lowers a fixed numeric loop body to native machine code and runs it from a freshly `mmap`'d (POSIX) or `VirtualAlloc`'d (Windows) executable page. The entry points are `jit.compile_loop` (a sum-of-squares skeleton) and `jit.compile_binary` (a binary-op skeleton), each returning the result of the compiled loop. The compiled page is RWX so the generated code can execute in place.

API:

- `jit.is_available()` -> bool - probe for JIT support (architecture + page-permission).
- `jit.compile_loop(start, count)` -> number - run a JIT-compiled sum-of-squares loop from `start` over `count` iterations and return the scalar sum.
- `jit.compile_binary(op, a, b)` -> number - compile and run a binary op (`"+", "-", "*", "/", "&", "|", "^"`) on two integers.

Use when: a loop is pure integer/numeric arithmetic, has no Rudy calls, allocates nothing on the heap, and exceeds a few thousand iterations. Avoid when: the loop body prints, appends to a list, indexes a dict, or calls any Rudy function - those force a callback into the interpreter that wipes the JIT win. Also avoid for tiny loops: the page-allocation and codegen cost is one-shot but non-trivial.

Example:

```
import jit

if jit.is_available():
    # Sum of squares from 0..N-1, compiled to native code
    total = jit.compile_loop(0, 1000000)
    print("sum of squares:", total)
```

Gotcha: the JIT exposes only two canned loop shapes today (sum-of-squares and binary-op). For richer loops, write them in Rudy and let the compiler's super-instructions (next section) carry most of the load.

## Super-Instructions

The compiler auto-detects common patterns and emits a single fused opcode instead of the load/add/store sequence the source would naively compile to. These are transparent - you just write idiomatic code. Source: `src/compiler.c:910-933`, `src/vm.c:411-447`.

- `OP_INCR_LOCAL` - emitted for `local += 1` when the literal is the int `1`. Replaces `GET_LOCAL; CONST 1; ADD; SET_LOCAL` with one fused byte pair.
- `OP_DECR_LOCAL` - same, for `local -= 1`.
- `OP_GET_GLOBAL_SLOT` - emitted when a global variable is the target of a compound assignment or read in a hot spot; saves the per-opcode hash-table lookup that `OP_GET_GLOBAL` performs. Paired with `OP_SET_GLOBAL_SLOT` for stores.
- These fuses are also applied to upvalue loads/stores in closures.

Just write `i += 1`, `counter -= 1`, and let the compiler pick the fast opcode. There is no annotation or pragma.

Gotcha: the `+= 1` fuse only triggers when the right-hand side is the literal integer `1`. `i += 2` falls back to the generic `GET/SET/ADD` path.

## Generational GC Tuning

Rudy uses a mark-and-sweep collector split into two generations. Source: `src/memory.c`. Gen 0 is the nursery: small, frequently collected, and assumed to contain mostly short-lived temporaries. Gen 1 is the tenured space: large, collected rarely, and assumed to hold long-lived objects (lists captured by closures, dicts used as caches, module globals). Promotion from Gen 0 to Gen 1 happens when an object survives a configurable number of nursery collections.

Tuning guidance:

- Write barriers: any code that mutates a list/dict stored in a non-local frame (e.g. `self.items.append(x)`, `globals()['k'].append(x)`, or a closure mutating a captured list) requires a write barrier to keep the remembered set valid. The VM emits these automatically when the compiler detects mutation of a non-local slot; user code does not need to call them by hand.
- `gc.collect_nursery()` - force a Gen 0 sweep. Rarely needed; the VM triggers nursery collection automatically based on allocation pressure. Use it only when you know a long-lived object is about to die and want to reclaim its Gen 0 neighbors.
- Avoid creating long-lived temporaries inside hot loops. Keep accumulator variables as locals (which slot into stack slots, not the heap). Intermediate list/dict literals inside a tight loop each cost an allocation + a Gen 0 entry.
- Pre-size lists with `[None] * n` instead of `append`-ing in a loop when the final length is known; the VM can over-allocate the underlying buffer in one shot.
- Reuse a list with `list.clear()` instead of allocating a new one for each iteration.

Gotcha: forgetting the write barrier is the most common silent GC correctness bug. If you build an "escape-analyzed" structure that mutates a parent's list, the GC can collect the parent prematurely. Stick to the compiler-emitted barriers.

## Profiling

`rudy --profile <file.rdy>` runs the script with counters enabled. The profiler prints per-line cumulative time, total GC pause time, total allocated bytes, and the allocation rate (allocs/sec). For tensor workloads the GPU dispatcher additionally logs host-to-device and device-to-host transfer times so you can spot when an op is transfer-bound rather than compute-bound.

What the profiler counts:

- Wall time per source line (instrumented at the bytecode level; super-instructions still attribute correctly).
- GC pause time, broken down by Gen 0 and Gen 1 collections.
- Total heap bytes live at each GC event (useful for spotting leaks).
- Allocations per second (useful for spotting allocation-heavy loops that are candidates for tensor conversion).

For tensor workloads: look at the GPU dispatch log. If transfer time exceeds kernel time, the workload is too small for the device - either grow the tensors or move the work back to the CPU.

Usage:

```
rudy --profile examples/06_algorithms.rdy
```

Gotcha: `--profile` adds ~5-15% overhead to wall time because of the per-line timing accumulator. Use it to find hotspots, then re-run without `--profile` to confirm the final number.

## Performance Anti-Patterns

Five common patterns that silently kill Rudy performance, in rough order of cost:

- String concatenation in a loop: `s = ""; for x in items: s += str(x)`. Each `+=` allocates and copies the whole string. Fix: `parts = [str(x) for x in items]; s = "".join(parts)` - one allocation, one copy.
- List membership: `x in my_list` is `O(n)` per probe. Inside a loop it becomes `O(n*m)`. Fix: build a set/dict once (`seen = set(my_list)`) for `O(1)` lookup.
- Repeated attribute access in a hot loop: `for x in items: self.cache.append(self.compute(x, self.config))` re-reads `self.cache`, `self.compute`, and `self.config` every iteration. Fix: cache references once outside the loop (`cache = self.cache; compute = self.compute; cfg = self.config`).
- `for k in d.keys():` is the same as `for k in d:` but builds an intermediate list of keys. Iterate the dict directly.
- `len(my_list) == 0` walks the list to count. `not my_list` is a single `__len__` slot read.
- Creating a list from a generator just to iterate it once: `[f(x) for x in gen]` then `for v in result:` - drop the bracket and write `for v in gen: v2 = f(v)` unless you actually need the list.

Gotcha: the worst anti-pattern is "I wonder if I should JIT this" before fixing an allocation-heavy loop. JIT helps when there are no allocations; allocations are usually the larger lever.

## When to Drop to C via JIT

Use the JIT when all of these hold:

- The loop body is pure integer or floating-point arithmetic with no method dispatch.
- The loop runs for at least ~1000 iterations in a single invocation.
- `--profile` confirms the loop dominates wall time and the JIT-compiled equivalent would run without crossing the Rudy/C boundary.
- The loop allocates nothing on the heap (no list/dict construction, no boxing of intermediate values).

Otherwise the one-shot codegen cost and the lack of inlining across the C/Rudy boundary will eat the speedup. The rule of thumb: profile first, JIT only the single hottest loop, and re-measure.

For workloads that need a richer compiled loop than the canned sum-of-squares / binary-op skeletons, the path is to extend `src/jit.c` with a new lowering pass - not to call into Rudy from the generated code.

## When GPU is Worth It

Use the GPU tier when the workload meets at least one of these thresholds (below which host-device transfer dominates compute):

- Tensor op on `>= 10000` elements (matmul, element-wise, reduction).
- Matmul of `>= 256x256` matrices.
- Element-wise ops on `>= 1MB` tensors (rough rule: 131072 float64 elements).

In all three cases, pin the tensors to the device once with `t.to_gpu()`, run all ops on the device, and copy back to CPU once at the end. For workloads below those thresholds, the GPU path is slower than the interpreted CPU path because the PCIe roundtrip is the bottleneck.

Gotcha: small reductions (`.sum()` on a 100-element vector) cross the device boundary twice and call a tiny kernel - the CPU version will be faster. Use the GPU only for batched reductions.

---

## RMDL LLM Inference Optimization & GPU Auto-Detection

Pada model generative `.rmdl` (`torch.load_model`):
- **Auto-Detect CUDA GPU Offload by Default**: Runtime secara otomatis mendeteksi ketersediaan NVIDIA GPU VRAM (`rmdlCudaIsAvailable()`) dan mengunggah 295 tensor proyeksi kuantisasi ke VRAM dengan resident activations ON (~110–120 tok/s).
- **Explicit CPU Fallback**: Jika ingin menguji arsitektur CPU AVX2 SIMD murni, lewatkan `gpu=False` (`torch.load_model("model.rmdl", False)`) atau gunakan environment variable `RUDY_NO_GPU=1`.
- **Early Think Termination Heuristic**: Engine inferensi C (`ai_rmdl_cli_gen.c`) mendeteksi pencapaian kesimpulan jawaban pada fase berpikir (`<think>`) dan menyuntikkan token `</think>\n\n` secara anggun untuk mencegah runaway loop serta menghemat hingga 66–95% token komputasi.

---

## Native CUDA 12.6 Autograd, In-VRAM GEMM & SDPA Attention (v7.255.0)

Rudy v7.255.0 memperluas kapabilitas performa akselerasi perangkat keras GPU melalui runtime NVIDIA CUDA 12.6 dinamis (`rudy_cuda.dll` / `cuda_autograd.c`):

1. **In-VRAM Matrix Multiplication (`@` / `torch.matmul`)**:
   - Menghilangkan latensi PCIe transfer dengan mengeksekusi perkalian matriks langsung di dalam VRAM menggunakan kernel `cudaLinearForward` saat kedua operan berstatus GPU-resident (`device == "cuda"`).
   - Zero-Copy Host Buffer Release: Menghapus alokasi `t->data` host begitu tensor dimigrasi ke GPU (`.to("cuda")`), memangkas footprint RAM host hingga 50%.
2. **Scaled Dot-Product Attention (SDPA)**:
   - `torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=None)` mengeksekusi kernel paralel `sdpa_scores_f64_kernel` dan `sdpa_softmax_and_pv_f64_kernel`.
   - Mengombinasikan causal autoregressive masking dan stabilized softmax reduction dengan throughput tinggi pada GPU CUDA.
3. **Fused CUDA Activations & Loss Functions**:
   - Forward & Backward passes terakselerasi GPU untuk `Mish`, `Softplus`, `ELU`, `SELU`, `Hardswish`, `Hardsigmoid`, dan `HuberLoss`.
4. **Hardware-Accelerated Elementwise Math & Comparisons**:
   - `rsqrt`, `square`, `reciprocal`, `sign`, `round`, `floor`, `ceil`, `trunc`, `log1p`, `expm1`, `clamp_min`, `clamp_max`, `norm`.
   - Perbandingan tensor paralel: `eq`, `ne`, `gt`, `ge`, `lt`, `le`, `maximum`, `minimum`.
