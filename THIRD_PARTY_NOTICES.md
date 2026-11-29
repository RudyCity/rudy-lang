# Third-party components and licensing

The repository's top-level [Apache License 2.0](LICENSE) applies to
**RudyLang-authored code**, not automatically to bundled dependencies,
submodules, externally supplied models, or runtime libraries. Preserve all
upstream copyright and license notices when redistributing.

| Component | Use / location | Upstream licensing |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF inference; `third_party/llama.cpp` Git submodule | MIT; see upstream `LICENSE` |
| [QuickJS-NG](https://github.com/quickjs-ng/quickjs) | JavaScript engine; `third_party/quickjs` Git submodule | MIT; see upstream `LICENSE` |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | C API header and license in `third_party/onnxruntime/` | MIT; see [vendored license](third_party/onnxruntime/LICENSE) |
| [CPython](https://www.python.org/) | Windows Python 3.12 DLLs in `third_party/python/windows/` | Python Software Foundation License Version 2; full text in [`third_party/python/LICENSE-PSF.txt`](third_party/python/LICENSE-PSF.txt) and provenance in [`third_party/python/README.md`](third_party/python/README.md) |
| [SQLite](https://www.sqlite.org/copyright.html) | Database engine / interface | Public domain (upstream SQLite code); confirm licensing for any optional packaged extensions |
| [wgpu-native](https://github.com/gfx-rs/wgpu-native) | Optional real WebGPU backend: `third_party/webgpu/include/webgpu.h`, `third_party/webgpu/lib/wgpu_native.dll` (release `v29.0.1.1`, Windows x86_64 MSVC) | Dual MIT / Apache-2.0; see `third_party/webgpu/LICENSE.MIT` and `third_party/webgpu/LICENSE.APACHE` (refresh with `scripts/fetch_webgpu_native.ps1`). The DLL is loaded at runtime only; delete `third_party/webgpu/lib/` to fall back to the built-in WebGPU simulation |
| [NVIDIA CUDA runtime](https://developer.nvidia.com/cuda-toolkit) | `cublas*` / `cudart*` DLLs under `third_party/llama_bin/` (git-ignored, never committed) | NVIDIA CUDA Toolkit EULA; do not redistribute those DLLs without reviewing the EULA |
| Qwen tokenizer snapshots | Frozen tokenizer/vocab copies in `experiments/jade_nextgen_v2/vendor/` (origin recorded in `vendor/SOURCES.md`) | Upstream model license (not audited here); confirm the upstream terms before redistributing |

The [Python](https://www.python.org/), [PyTorch](https://pytorch.org/), and
[NumPy](https://numpy.org/) interfaces referenced in documentation do not
imply those organizations sponsor or endorse RudyLang.

## Distribution checklist

1. Include RudyLang's [LICENSE](LICENSE) and [NOTICE](NOTICE). The release workflow
   bundles them at the archive root (Linux/macOS `.tar.gz`, Windows `.zip`) and in
   the `.deb`'s `/usr/share/doc/rudy/`, together with the upstream license texts
   under `licenses/`.
2. For Git submodules, distribute the applicable upstream license and notices.
3. If distributing CPython DLLs, include the relevant PSF license, notices, and
   licenses for any bundled third-party components in that Python distribution.
4. Check the license and distribution conditions of CUDA, GPU drivers, ONNX
   Runtime binaries, model weights, and other **optional** assets separately.
5. Preserve copyright and attribution statements for all third-party content.

Earlier published RudyLang snapshots under MIT may continue to be available
under their original MIT terms. This change does not retroactively remove
license grants already given for those snapshots or relicense contributions
the project does not own.

This inventory is a starting point for compliance review, not a claim that
all optional dependencies have been audited.
