# WebGPU Compute (`webgpu`)

The `webgpu` module runs **real GPU compute** through
[wgpu-native](https://github.com/gfx-rs/wgpu-native): WGSL shaders are compiled,
storage buffers live in GPU memory, and `read_buffer()` maps back actual device
results.

> **Support tier:** T3 Best-effort — see [SUPPORT.md](../SUPPORT.md).
>
> **Two modes, reported honestly.** When `third_party/webgpu/lib/wgpu_native.dll`
> (Windows) or a system `libwgpu_native` is present and a GPU adapter can be
> created, the module is native — `webgpu.is_native()` returns `True`. Without
> the library or an adapter it keeps a documented simulation so applications and
> tests still run; every handle then reports `native: False`, `request_adapter()`
> says `backend: "simulation"`, and `read_buffer()` returns a synthetic ramp.

---

## 📦 API

| Call | Returns |
|---|---|
| `webgpu.is_available()` | `True` — the module is callable in both modes |
| `webgpu.is_native()` | `True` when wgpu-native + adapter are active |
| `webgpu.request_adapter()` | `{name, backend, max_buffer_size, native}` — e.g. `NVIDIA GeForce RTX 3070 Ti Laptop GPU`, `Vulkan` |
| `webgpu.create_shader_module(wgsl)` | handle `{type, code, native, _ptr, error?}` |
| `webgpu.create_buffer(size, usage="storage", data=None)` | handle `{type: "GPUBuffer", size, native, _ptr}`; `data` is a list of numbers uploaded as `f32` |
| `webgpu.write_buffer(buffer, values)` | `True` — uploads a list of numbers |
| `webgpu.dispatch_compute(shader, x, y, z, [buffers])` | `True` — dispatches `workgroup_size`-sized groups; buffers bind to `@binding 0..n-1` (defaults to all live buffers) |
| `webgpu.read_buffer(buffer)` | list of `f32` values read back from device memory |

---

## 🧪 Example — elementwise kernel

```python
import webgpu

wgsl = """
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    o[i] = a[i] * b[i] + 2.0;
}
"""

shader = webgpu.create_shader_module(wgsl)
a = webgpu.create_buffer(16, "storage", [1.0, 2.0, 3.0, 4.0])
b = webgpu.create_buffer(16, "storage", [10.0, 20.0, 30.0, 40.0])
out = webgpu.create_buffer(16, "storage", [0.0, 0.0, 0.0, 0.0])

webgpu.dispatch_compute(shader, 1, 1, 1, [a, b, out])
print(webgpu.read_buffer(out))   # [12.0, 42.0, 92.0, 162.0]
```

Verified on 2026-11-29 with `wgpu-native v29.0.1.1` on an RTX 3070 Ti
(Vulkan backend): the values above are the actual GPU result.

---

## ⚙️ How it runs

1. `wgpu_native.dll` is resolved at runtime (beside `rudy.exe`, the working
   directory, or `third_party/webgpu/lib/`); CMake copies it next to the
   binaries when it is vendored.
2. Instance → high-performance adapter → device → queue are created once and
   cached for the process.
3. Shader modules are compiled from WGSL (`@compute` entry point must be
   `main`).
4. A dispatch compiles a compute pipeline with an **auto layout**, builds a bind
   group from the supplied buffers (whole-buffer bindings, storage usage), runs
   one compute pass and submits it.
5. `read_buffer()` copies to a `MAP_READ` staging buffer and maps it back.
6. Validation errors are captured with a WebGPU error scope: a mismatch between
   declared `@binding`s and supplied buffers raises a normal Rudy runtime error
   instead of aborting the process.

---

## 🔒 Safety notes

* Validation errors surface as Rudy exceptions; the GPU process does not crash.
* `read_buffer()` returns `size / 4` floats; reads larger than the buffer are
  rejected.
* A shader with no `@group` bindings is dispatched without a bind group (WebGPU
  rejects setting one the pipeline layout does not declare).

---

## 🔗 See Also

* [gpu.md](gpu.md) — CUDA/SIMD acceleration in `torch`.
* [torch.md](torch.md) — tensor runtime and device dispatch.
