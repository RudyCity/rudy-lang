# WebGPU Compute Acceleration in RudyLang

RudyLang provides a native **`webgpu`** module for general-purpose GPU compute (GPGPU) using modern **WGSL (WebGPU Shading Language)** compute shaders. It runs across Windows (DirectX 12 / Vulkan), Linux (Vulkan), macOS (Metal), Android, iOS, and WebAssembly.

---

## ⚡ Overview

* **Cross-Platform GPGPU**: Unified shader execution across Desktop, Mobile, and Web targets.
* **Pure WGSL Compute Pipelines**: Direct authoring and compilation of WGSL compute shaders.
* **Zero-Copy Memory Mapping**: Fast host-to-device buffer transfers and asynchronous compute dispatch.

---

## 📦 API Reference

### 1. Adapter & Device Discovery
```python
import webgpu

if webgpu.is_available():
    adapter = webgpu.request_adapter()
    print("GPU Adapter Initialized:", adapter['name'])
    print("Backend API            :", adapter['backend']) # Direct3D12 / Metal / Vulkan
else:
    print("WebGPU device is not available.")
```

---

### 2. Compiling WGSL Shaders & Executing Compute Pipelines

```python
import webgpu

# 1. Author WGSL compute shader
wgsl_shader = """
@group(0) @binding(0) var<storage, read> inputA: array<f32>;
@group(0) @binding(1) var<storage, read> inputB: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index < arrayLength(&output)) {
        output[index] = inputA[index] * inputB[index] + 2.0;
    }
}
"""

# 2. Compile shader module
shader_module = webgpu.create_shader_module(wgsl_shader)

# 3. Create GPU storage buffers
size_bytes = 1024 * 4 # 1024 float32 values
buf_a = webgpu.create_buffer(size_bytes, "storage_read")
buf_b = webgpu.create_buffer(size_bytes, "storage_read")
buf_out = webgpu.create_buffer(size_bytes, "storage_read_write")

# 4. Dispatch compute grid
webgpu.dispatch_compute(shader_module, workgroups_x=16, workgroups_y=1, workgroups_z=1)

# 5. Read back results to host CPU memory
result_data = webgpu.read_buffer(buf_out)
print("Computed Results Sample:", result_data[:5])
```

---

## 🔗 See Also

* [`gpu.md`](gpu.md) — Rudy native tensor GPU backend and SIMD routines.
* [`torch.md`](torch.md) — PyTorch tensor runtime with CUDA / GPU acceleration.
