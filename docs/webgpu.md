# WebGPU Module Surface (`webgpu`)

The `webgpu` module exposes the shape of the WebGPU compute API (adapter →
shader module → storage buffer → dispatch → read-back) from inside Rudy.

> **Support tier:** T3 Best-effort — see [SUPPORT.md](../SUPPORT.md).
>
> **Scope, stated honestly:** this module is an **API-compatible simulation**.
> No GPU adapter is opened, no WGSL shader is compiled, and no compute pass is
> dispatched — `dispatch_compute()` returns `True` and `read_buffer()` returns a
> fixed synthetic ramp. It exists so application code and tests can be written
> against the WebGPU call shapes today. For real acceleration use the T2 stack
> (`torch` with CUDA, or the AVX2 SIMD engine) — see [gpu.md](gpu.md).

---

## 📦 API

| Call | Returns |
|---|---|
| `webgpu.is_available()` | `True` (the module is always present) |
| `webgpu.request_adapter()` | `{name, backend, max_buffer_size}` |
| `webgpu.create_shader_module(wgsl)` | `{type: "GPUShaderModule", code}` |
| `webgpu.create_buffer(size, usage)` | `{type: "GPUBuffer", size, usage}` |
| `webgpu.dispatch_compute(module, x, y, z)` | `True` |
| `webgpu.read_buffer(buffer)` | 16 floats: `[0.0, 1.0, … 15.0]` |

---

### 1. Adapter discovery

```python
import webgpu

if webgpu.is_available():
    adapter = webgpu.request_adapter()
    print(adapter["name"])        # WebGPU Compute Device
    print(adapter["backend"])     # WGSL/Vulkan/Metal (label, not a live backend)
    print(adapter["max_buffer_size"])
```

---

### 2. Shader, buffer and dispatch round-trip

```python
import webgpu

shader = webgpu.create_shader_module("""
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {}
""")

buf = webgpu.create_buffer(4096, "storage_read_write")

webgpu.dispatch_compute(shader, 16, 1, 1)   # returns True; no GPU work

data = webgpu.read_buffer(buf)
print(data[:5])   # [0.0, 1.0, 2.0, 3.0, 4.0]  <- synthetic, not shader output
```

Positional arguments and keywords both reach the native
(`dispatch_compute(shader, workgroups_x=16, workgroups_y=1, workgroups_z=1)`),
but the workgroup counts are currently ignored.

---

## 🔗 See Also

* [gpu.md](gpu.md) — real CUDA/SIMD acceleration in `torch`.
* [torch.md](torch.md) — tensor runtime and device dispatch.
