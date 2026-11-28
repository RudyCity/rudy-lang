# RudyLang Repository Layout

The repository root intentionally retains only **entrypoints, project
configuration, high-level policies, and top-level subsystem directories**.
Runtime scratch files and generated binaries do not belong in the root.

## Top-level structure

```text
rudy-lang/
├── .github/                  # CI workflows, issue and PR templates
├── .agents/                  # Agent skills and project instructions
├── src/                      # C11 compiler, VM, builtins and runtime
├── include/                  # Public and internal C headers
├── stdlib/                   # Rudy standard-library modules
├── modules/                  # Additional modules and integrations
├── tests/
│   ├── fixtures/             # Checked-in test fixtures
│   └── regressions/
│       └── legacy_root/      # Historical .rdy reproduction scripts
├── examples/                 # Examples and demos
├── experiments/              # Non-production research/prototype code
│   ├── rust_types/           # Historical Rust-style ADT prototypes
│   └── quality_check.rdy     # Model-quality experiment
├── benchmarks/               # Performance experiments and fixtures
├── fuzz/                     # Fuzz-test harnesses
├── tools/
│   └── dev/
│       ├── cleanup_root_artifacts.py
│       └── legacy/           # Superseded developer utilities
├── scripts/                  # Install/release and automation scripts
├── docs/                     # Guides, specifications, plans
├── rfcs/                     # Design proposals and RFC process
├── models/                   # Optional local model assets (ignored where needed)
├── third_party/              # Submodules and independently licensed libraries
├── build/                    # Local build output and archived root artifacts (ignored)
├── CMakeLists.txt            # CMake entrypoint (must stay in root)
├── build_cuda.bat            # Windows CUDA-build convenience entrypoint
├── cliff.toml                # git-cliff default configuration (must stay in root)
├── models.example.json       # Example model configuration
├── README.md                 # Project entrypoint
├── LICENSE, NOTICE           # Apache-2.0 and project notices
└── *.md                      # Project governance, support, release history
```

The source and code generation paths remain unchanged: **do not move**
`src/`, `include/`, `CMakeLists.txt`, the project-specific
`rudy_modules/` package directory, `cliff.toml` or build entrypoints
without auditing their dependencies. Other high-level trees such as
`ai_rsi/`, `ai_autoheal/`, `web/`, and `platforms/` are preserved
because they are functional source/project directories.

## Historical test and prototype locations

- Root-level `test_*.rdy` scripts that were not referenced by the CMake
  test runner were relocated, **without content changes**, to
  `tests/regressions/legacy_root/`.
- The separate `rust_types*.c` prototypes now live in
  `experiments/rust_types/`. These files are not standalone build
  targets or a replacement for the main native runtime.
- `scratch_quality_check.rdy` lives at `experiments/quality_check.rdy`.
- The obsolete hard-coded `bump_version.py` prototype lives in
  `tools/dev/legacy/`; it is retained for reference, **not** for release
  automation.

## Safely cleaning generated root artifacts

Use the allowlist-based cleanup utility rather than manually removing
unknown files:

```bash
python tools/dev/cleanup_root_artifacts.py           # dry-run: counts only
python tools/dev/cleanup_root_artifacts.py --apply   # archive, never delete
```

`--apply` moves only **untracked** known build logs, dump files, empty
temporary files, generated test-model files, local package state, local
binaries, and selected old build directories to
`build/_local/root-artifacts/`. A full JSON archive manifest is saved
beside them. Existing destination paths are not overwritten. The `build/`
tree is ignored by Git.

The utility deliberately avoids tracked code, user models under
`models/`, packages in `rudy_modules/`, dependencies, and project
configuration. A zero-byte Windows-reserved filename `NUL` was removed
separately using an extended-length Win32 path. Never run a generic recursive
cleanup over the whole repository.

## Native mmBERT tool projects

The native mmBERT work lives in `src/ai/native/`, `src/cuda/` and one project per
piece under `tools/ai/`. Two of those sources are part of the normal build; the
rest are opt-in because they need a Rust toolchain, a CUDA toolset or pinned
model assets:

| Piece | Location | Built by default? |
|---|---|---|
| F64 SDPA reference kernels (CPU oracle + batched/CUDA-shared reference) | `src/ai/native/mmbert_sdpa_reference.c`, `src/ai/native/mmbert_sdpa_batch.c` | **Yes** — compiled into `rudy` and `rudy_test` |
| CPU reference tests | `tools/ai/rml10_sdpa_reference/`, `tools/ai/rml11_sdpa_batch/` | `-DRUDY_BUILD_MMBERT_TOOLS=ON` (registers CTest cases) |
| CUDA SDPA reference | `src/cuda/rudy_mmbert_sdpa.cu`, `tools/ai/rml11_cuda_sdpa/` | `-DRUDY_BUILD_MMBERT_TOOLS=ON -DRUDY_BUILD_MMBERT_CUDA=ON`; the kernel is also compiled into `rudy_cuda.dll` by `build_cuda.bat` |
| Rust-backed text pipeline (tokenizer + encoder + heads) | `src/ai/native/mmbert_pipeline.c`, `tools/ai/rml12_native_pipeline/` | `-DRUDY_BUILD_MMBERT_PIPELINE=ON` with `-DTOKEN_BIN=`, `-DMODEL_BIN=`, `-DTOKENIZER_JSON=`, `-DMODEL_SAFETENSORS=` (this option also configures `tools/ai/rml10_tokenizer_ffi/` and `tools/ai/rml12_native_text_infer/`) |
| Experimental FP32 SDPA shared library | `src/cuda/rudy_mmbert_sdpa_f32.cu`, `tools/ai/rml15_cuda_sdpa/` | `-DRUDY_BUILD_MMBERT_TOOLS=ON -DRUDY_BUILD_MMBERT_CUDA=ON` |
| LoRA gradient audit | `tools/ai/rml12_lora_gradient_audit/` | Cargo project (not part of CMake): `cargo test --manifest-path tools/ai/rml12_lora_gradient_audit/Cargo.toml` |

The CUDA projects need a generator with a CUDA toolset (Visual Studio's "CUDA
toolset" component, or Ninja + `nvcc`); without one, build the DLL with
`build_cuda.bat`, which is the path the shipped `rudy_cuda.dll` uses.

```bash
# CPU reference oracles (no CUDA, no Rust, no model files needed):
cmake -S . -B build -DRUDY_BUILD_MMBERT_TOOLS=ON
cmake --build build --config Release --target rml10_sdpa_reference_test rml11_sdpa_batch_test
ctest --test-dir build -C Release
```

These targets are pinned to `/fp:precise` on MSVC: the project-wide Release
profile uses `/fp:fast`, and the reference kernels depend on IEEE semantics for
their `-INFINITY` causal-mask handling.

**Build and test from the repository root:**

```bash
cmake --build build --config Release --target rudy rudy_test
python tools/dev/cleanup_root_artifacts.py
```

For installation, release, and build instructions, see
[Build documentation](build.md), [Development guide](../CONTRIBUTING.md),
and [support tiers](../SUPPORT.md).
