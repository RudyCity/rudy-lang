
# Benchmarks — Reference Micro-Suite

Formal home of the interpreter/tensor micro-benchmarks (Grand Plan task
**P1-1**). These scripts are the yardstick for every engine change: run them
before and after touching `src/runtime/`, `src/frontend/`, `src/core/`, or
the CUDA autograd layer.

## Quick start

```bash
python benchmarks/run.py                    # full suite, 5 iters, JSON + table
python benchmarks/run.py --quick            # 3 iters
python benchmarks/run.py --save-baseline    # also write results/baseline.json
python benchmarks/run.py --baseline benchmarks/results/baseline.json   # gate
python benchmarks/run.py --rudy build/Release/rudy.exe  # test a specific binary
python benchmarks/run.py --only fib27,loop10m --no-py   # fast Rudy-only check
python benchmarks/run.py --list             # list registered benches
```

Exit codes: `0` pass, `1` regression (gate mode), `2` harness error.
The harness is stdlib-only Python; it auto-locates `rudy.exe` (repo root,
`build/`, or PATH) and uses the running interpreter for the CPython twins.

## What is measured

| Bench | Measures | CPython twin |
|---|---|---|
| `fib27` | recursive calls, int arithmetic, branch density | `py_fib27.py` |
| `loop10m` | loop overhead, `OP_INCR_LOCAL` fast path | `py_loop10m.py` |
| `string_build` | string concat + `str()` + allocator/GC churn | `py_string_build.py` |
| `dict_churn` | hash insert / membership / lookup / overwrite | `py_dict_churn.py` |
| `method_call` | OOP method dispatch, `self` attribute traffic | `py_method_call.py` |
| `method_call_poly` | 3-class polymorphic dispatch fan-out (P1-3 MIC) | `py_method_call_poly.py` |
| `attribute_heavy` | instance attribute read/write churn, 2 fields | `py_attribute_heavy.py` |
| `instance_create` | object churn: constructor + field define (P1-4) | `py_instance_create.py` |
| `attribute_wide` | wide-instance (10-field) get/set churn (P1-4) | `py_attribute_wide.py` |
| `matmul_tensor` | tensor engine GEMM (32x32 x2000; see KNOWN-ISSUES) | `py_matmul_tensor.py` |

Protocol: each script self-times its workload (setup excluded) and prints
`result = <value>` plus `elapsed_ms = <float>`. The harness discards one
warmup run, parses self-reported elapsed (wall-clock fallback), verifies
correctness tokens, and writes a JSON report (bench stats, git commit,
versions, machine tag) to `results/`.

## Baseline (2026-10-24, rudy 7.256.1 post-P1-4 shapes-lite build, RTX 3070 Ti)

| Bench | Rudy | CPython | Advantage |
|---|---|---|---|
| `fib27` | 15.6 ms | 24.8 ms | **Rudy 1.59x** |
| `loop10m` | 804.8 ms | 890.9 ms | Rudy 1.11x (anchor captured on a busy desktop; the nightly CI anchor is authoritative) |
| `method_call` | 63.7 ms | 94.4 ms | **Rudy 1.48x** |
| `method_call_poly` | 37.9 ms | 69.8 ms | **Rudy 1.84x** |
| `attribute_heavy` | 59.2 ms | 137.5 ms | **Rudy 2.32x** |
| `attribute_wide` | 11.7 ms | 27.6 ms | **Rudy 2.36x** |
| `instance_create` | 51.6 ms | 48.8 ms | CPython 1.06x |
| `dict_churn` | 105.9 ms | 58.8 ms | CPython 1.8x |
| `string_build` | 287.6 ms | 32.0 ms | CPython ~9.0x |
| `matmul_tensor` | 11.8 ms | 6.4 ms | numpy 1.86x |

History: the pre-fix capture (2026-10-23) had `string_build` at 1721 ms
(~51x gap) and matmul silently broken at N>=64. Both fixed in the first
Grand Plan execution round — see KNOWN-ISSUES.md for the full record.

P1-3 note (method caching): the 2026-10-23 baseline measured `method_call`
at 62.9 ms (1.50x); the generation-guarded MIC + OP_INVOKE fast path brings
it to 53.2 ms (1.72x). On the dedicated fan-out bench the old shared 1-entry
memo thrashed at ~46.8 ms; the hashed MIC runs the same workload at ~37.2 ms
(1.62-1.71x vs CPython). Attribute reads/writes were deliberately left on the
inline scan: the fast array caps at 4 fields, where a pointer-compare scan is
already optimal, and overflow fields live in a hash table — documented
"already optimal" verdict with the code-path evidence above.

P1-4 note (instance representation): that P1-3-era layout is gone. The fixed
64-slot inline blob (~1.6KB per instance, 4 slots ever used) was replaced by
exact-fit heap arrays grown on demand (hidden-classes-lite step 1); the
inline threshold rose to 64 fields and the hash table remains as dictionary
mode beyond that. Wide-instance access (5..64 fields) stays on the
interned-pointer scan — see the `attribute_wide` row — and copy/deepcopy no
longer drops fields past the fourth (KI-20). A per-site shape-guarded IC and
per-class shared layout presets remain P2 follow-ups.

## Correctness repros

Not every engine bug fits a timing bench, so the suite also carries
deterministic repro scripts (`rudy benchmarks/repro_*.rdy`, each prints a
`*_result = PASS/FAIL` line):

- `repro_ki1b.rdy` — GPU backward host-mirror staleness: two backwards
  without `zero_grad` must exactly double the grad sums (KI-1b). Run it
  after touching `src/ai/cuda_autograd.c` or any GPU autograd path.
- `repro_ki7.rdy` — host/GPU coherence across the CUDA autograd wrappers
  (KI-7): RMSNorm/embedding forward reads must be non-zero, grad sums
  accumulated twice must exactly double, and one AdamW step must be visible
  to a CPU-side reader. Run it together with `repro_ki1b.rdy` whenever a
  wrapper in `src/ai/cuda_autograd.c` changes.
- `repro_p21_cublas.rdy` — cuBLAS float GEMM (P2-1): small 4x3@3x2 all-ones
  must equal 3, an 8x8 @ identity must return the input, and a 1024^3 GEMM
  must equal 2K everywhere. Run after touching `src/cuda/rudy_cuda.cu`.
  The cuBLAS backend dynamic-loads `cublas64_12.dll` (then `_11`, then
  `%CUDA_PATH%\bin`) and falls back to the naive kernel on any failure;
  set `RUDY_NO_CUBLAS=1` to force the naive path for A/B comparisons
  (1024^3 end-to-end: cuBLAS ~2.9 ms vs naive ~5.2 ms on the RTX 3070 Ti).
- `repro_p22_cublas_f64.rdy` — cuBLAS f64 GEMM (P2-2): all-ones
  `tensor @` at 64^3 / 256^3 / 512^3 must read max == min == K exactly
  (the GPU route triggers at M*K*N >= 131072 in `tensorMatmul`). Run
  after touching `src/cuda/rudy_cuda.cu`. The f64 route is OPT-IN:
  `RUDY_CUBLAS_F64=1` enables `cublasDgemm_v2` (resolved by its `_v2`
  suffix — the bare export is the Fortran ABI, the P2-1 trap).
  Default stays the naive kernel: measured on the RTX 3070 Ti
  (zero-copy ctypes A/B, random data, best-of-20) cuBLAS DP loses
  3-9% at every probed size (1024^3 14.2 vs 13.4 ms; 512x1024x4096
  27.2 vs 25.0 ms; 2048^3 89.0 vs 86.2 ms) — GeForce FP64 is 1/64
  rate with no DP tensor cores. Both routes agree with numpy to
  rel ~1e-15 (bias included, bitwise on small exact cases);
  `RUDY_NO_CUBLAS=1` still kills every cuBLAS route including an
  opt-in f64 one.
- **P2-2b backward**: the same opt-in also routes the linear
  BACKWARD gemms (`dX = dY@W^T` via OP_T/OP_N, `dW = dY^T@X` via
  OP_N/OP_T) through `cublasDgemm` with beta=1.0 — the naive
  kernels accumulate (`+=`), and KI-1b grad-doubling depends on
  it (verified: two calls on the same buffers double exactly,
  rel ~1e-15, all three env modes). dB keeps the shared
  column-reduction kernel; any cuBLAS failure falls back to the
  naive kernel per output. `repro_ki1b.rdy` +
  `testDistillRetrainSuite` stay green in both modes.
- **Residency finding (measured, 512^3 f64, best-of-30)**:
  GPU-resident tensors (`.cuda()`) run `tensor @` ~2x faster than
  host tensors (resident 1.0 ms vs staged 2.0 ms naive; 2.0 vs 3.0
  with the cuBLAS opt-in) — the DLL stages device copies +
  cudaMalloc/free per call for host tensors, residency skips all
  of it (only the KI-1 mirror D2H remains). Keep training-loop
  weights/activations on the GPU.

- **P2-2c residency auto-pin (opt-in `RUDY_CUDA_RESIDENT=1`)**: host
  tensors are pinned to persistent device mirrors on first CUDA-op
  contact (same machinery as an explicit `.cuda()` — device-authoritative
  mirror, KI-1b mirror-back for kernel outputs, destructor frees via
  `cudaAutogradFree`; RMDL quant buffers are never touched). Repeated
  ops stop paying per-call cudaMalloc+H2D+free staging. Default (env
  unset) is a strict no-op: zero behavioral change. `repro_p22c_residency.rdy`: a
  deterministic 20-step 2-layer AdamW loop with every matmul exactly at
  the 131072-element CUDA threshold, so both modes run identical kernels —
  outputs match bit-for-bit and the loop runs 4.3x faster
  (1507 -> 348 ms on the RTX 3070 Ti). Regression: `repro_ki1b`
  (ratio 2.0), `repro_ki7`, `testDistillRetrainSuite` green in both
  modes. Caveats (same class as manual `.cuda()`): raw host writes to a
  pinned tensor are not propagated to the device copy; pinned tensors
  hold VRAM until freed; `RUDY_NO_CUBLAS` interacts only with the
  cuBLAS route, not with residency.

### P2-2d — residency budget + LRU eviction + wrapper auto-pin (`repro_p22d_residency_budget.rdy`)

  Extends P2-2c with a hard VRAM cap for pinned mirrors and auto-pins on
  the remaining dispatch surfaces. `RUDY_CUDA_RESIDENT_BUDGET` (MB, needs
  `RUDY_CUDA_RESIDENT=1`) caps total tracked mirror bytes; when a new pin
  would exceed the budget, the least-recently-used mirror is evicted
  (device sync, host-mirror refresh, detach, free) and that tensor simply
  falls back to per-call staging until its next CUDA op re-pins it.
  Budget 0/unset keeps P2-2c behavior. SDPA (and the FA2 delegation
  path) auto-pin q/k/v/mask; embedding forward auto-pins the weight
  mirror; `torch.apply_rotary_emb` serves cos/sin tables from a
  device-resident cache (4 round-robin slots, bytes accounted into the
  budget) instead of rebuilding + staging them per call.
  `repro_p22d_residency_budget.rdy` runs three modes (DEFAULT /
  RESIDENT / RESIDENT+BUDGET=1MB) and requires every metric
  bit-identical across modes — eviction changes placement, never
  results (loss 0.912 -> 0.0137 identical in all three; LRU evictions
  visible with `RUDY_CUDA_RESIDENT_DEBUG=1`; budget mode pays ~10%
  eviction overhead in the churn loop).

- `repro_p23_rmdl_roundtrip.rdy` — RMDL v1 spec round-trip (P2-3):
  export -> export of the same model is byte-identical except the
  header timestamp; load + inference parity; re-exporting a loaded
  model keeps magic/version/precision (the loader may materialize
  extra tensor slots — loader semantics, see docs/rmdl-spec.md
  section 11). Companion one-shot negative checks verified the
  refuse-future policy: a version=999 file is refused cleanly by
  the engine (`rmdlLoadModel` stdio + mmap) and the CLI paths, with
  the error naming both versions — an early draft of the mmap
  refusal dereferenced the header after `rmdlMmapClose`
  (use-after-unmap SIGSEGV); fixed by copying the version first.
  GGUF -> RMDL -> GGUF on models/qwen2.5-0.5b-instruct-q4_k_m.gguf
  keeps structural parity (291 tensors, 26 kvs both ways; mid-file
  flags 0x00490000 = Q4_0+MIXED_PRECISION+NOISE_OPTIMIZED — the
  `q4_k_m` alias target); bit-stability is NOT expected on K-quant
  inputs (dequant+requant, spec section 11). Format reference:
  `docs/rmdl-spec.md` (frozen spec, doc-wins rule).

## Regression gate (P1-2)

The harness prefers `build/Release/rudy.exe` over the repo-root `rudy.exe`
(KI-8): always rebuild before gating, or pass `--rudy` explicitly.

A bench **regresses** only when ALL of these hold:

- its Rudy **min-of-runs** worsens by more than the bench's threshold
  (global 10%; `dict_churn` carries a 25% budget — its min oscillates ~20%
  across runs due to GC noise),
- the absolute jump exceeds `--min-delta-ms` (default 3 ms — on a 12 ms
  bench even 10% is within cross-run noise), and
- the CPython twin did NOT also regress beyond the global threshold
  (the twin is the machine-noise control; twins use the global budget, not
  the per-bench one).

On regression the runner exits `1`. Gate runs NEVER roll the anchor
forward; re-seed deliberately with `tools/dev/nightly_bench.py --capture`.
On a live desktop, run the gate with the machine otherwise idle — the
nightly CI runner (fixed hardware) is the authoritative enforcement.

Two ways it runs:

- **Nightly CI** (`.github/workflows/bench.yml`): Linux build, CPU benches
  only (`--skip matmul_tensor`), gated against the per-platform
  `results/baseline_Linux.json` (seeded and rolled forward by the workflow).
- **Dev machine** (`tools/dev/nightly_bench.py`): Windows + GPU, gates
  `build/Release/rudy.exe` against `results/baseline.json`, rolls the
  baseline forward on PASS, appends `results/history.log`.

```bash
python tools/dev/nightly_bench.py --build   # rebuild, gate, log history
```

## Layout

- `run.py` — the harness (stdlib-only)
- `results/` — JSON run reports; `baseline.json` is the Windows gate anchor,
  `baseline_Linux.json` the CI anchor, `history.log` the nightly ledger
- `repro_*.rdy` — deterministic engine-bug repros (see Correctness repros)
- `KNOWN-ISSUES.md` — engine + harness bugs surfaced by this suite
  (KI-1..KI-8, KI-20, P1-4 landing note), including the GC-cadence and allocator experiments behind
  P1-7 step 2 and the wrong-binary gate false alarm (KI-8)
- `benchmark_vs_python.py`, `run_comparison.ps1` — legacy suite (kept,
  independent of `run.py`)

## P2-2e (2026-10-25) — device elementwise paths; KI-21/KI-22 fixed

- KI-21: `q * 0.3` and the whole scalar/binary elementwise family now run
  on the device when the inputs are device tensors (new kernel op codes
  13-18 / 8-11); CPU fallback materializes freed host mirrors first.
- KI-22: `F.flash_attention_2` validates q/k/v shapes and routes device
  tensors through `cudaSDPAForward` (host tensors keep the CPU kernel).
- Residency budget default: with `RUDY_CUDA_RESIDENT=1` and no explicit
  `RUDY_CUDA_RESIDENT_BUDGET`, the budget defaults to 25% of total VRAM
  (min 256 MB); explicit `0` keeps unlimited pin-until-GC.
- KI-23: one-line `if` with a false condition no longer silently skips
  the rest of the script (compiler one-line-suite line guard); scalar /
  tensor division (`8.0 / q`) is now wired to the autograd rdiv path.
- Repros: `repro_p22e_ki21_ki22_device_ops.rdy`,
  `repro_ki23_oneline_if.rdy` (DEFAULT mode; also part of the
  regression battery under residency).
