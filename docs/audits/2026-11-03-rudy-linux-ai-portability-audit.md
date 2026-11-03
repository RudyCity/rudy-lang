# Rudy Lang Linux AI Runtime Portability — P0/P1 Audit (2026-11-03)

Workspace: `G:\project\rudy-lang`; branch `master`; observed HEAD `3f4d042`.
The repository was already dirty in multiple unrelated areas. This work used the existing workspace only: no new worktree, no reset/stash, and no commit/push.

## Implemented

### Portable x86-64 baseline
- Removed global GCC/Clang Release switches `-mavx2 -mfma -mf16c` from `CMakeLists.txt`.
- Generic Linux Release code now uses `-O3 -flto -fomit-frame-pointer`; AVX2 remains isolated to the dedicated LFM3 kernel translation unit / per-function target attributes.
- `RUDY_LFM3_DISABLE_AVX2=1` forces the native LFM3 scalar path.

### QuickJS-optional AI runtime
- Fixed `RUDY_QUICKJS=OFF`: QuickJS bridge sources are excluded and `src/polyglot/quickjs_disabled.c` supplies fail-closed link/runtime behavior.
- Split Unicode normalization into always-available `rudy_unicode`; the Rudy compiler uses `unicode_normalize` independently of the JavaScript engine.
- Added `qjsIsAvailable()`; `js.is_available()` is false in QuickJS-OFF builds.
- JavaScript execution and `js.Runtime()` now raise explicit RuntimeError when QuickJS is disabled instead of silently returning `None`.
- Direct process verification reports runtime failure exit code 70.
- QuickJS-ON rebuild and JavaScript example remain functional after the Unicode split.

### Linux model-fixture portability
- Native LFM3 test suites now honor `RUDY_LFM3_GGUF_PATH` / `LFM3_GGUF_PATH` first and use platform-appropriate local fallback paths.
- Linux fallback uses `/mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf` instead of a Windows-only path.
- Official trace is skippable when a model is genuinely unavailable, but `RUDY_LFM3_OFFICIAL_TRACE_REQUIRED=1` restores a hard parity gate.

### Linux AArch64 / ARM64
- Added `platforms/linux/aarch64-linux-gnu.cmake` for GNU cross-compilation.
- Fixed CLI/doctor architecture reporting for aarch64 and added common Linux architecture names (x86_64, x86, arm, riscv64, ppc64, s390x).
- Added native AArch64 NEON LFM3 QK dot-product kernel:
  - `include/rudy/ai/native/cpu/lfm3_qk_neon.h`
  - `src/ai/native/cpu/lfm3_qk_neon.c`
- NEON is used on Linux AArch64; `RUDY_LFM3_DISABLE_NEON=1` forces scalar fallback.
- AVX2 remains unavailable/stubbed on non-x86 architectures.

### CI portability gates
Added PR/manual CI jobs:
- `linux-portable-runtime`: QuickJS OFF, CLI fail-closed behavior, AVX2 disabled probe, scalar Q4/Q6 numeric tests.
- `linux-arm64-runtime`: AArch64 GNU cross-build, QEMU smoke, NEON numeric parity, forced scalar parity.
- `linux-musl-runtime`: Alpine/musl portable build and smoke.

CI YAML parses successfully.

## Local evidence

1. Ubuntu WSL x86_64, GCC 13.3 Release + QuickJS ON: configure/build PASS; Rudy CLI and hello-world PASS.
2. Ubuntu WSL x86_64, Debug + QuickJS OFF: fresh build to 100% PASS.
3. QuickJS OFF: `js.is_available() == False`; `js.eval()` and `js.Runtime()` fail closed with RuntimeError; direct process exit = 70.
4. QuickJS ON: `examples/31_polyglot_js_and_flutter.rdy` executes JS correctly (`10 + 25 * 2 == 60`, arrays/objects/React bridge work).
5. AVX2 feature probe:
   - forced scalar: `POSIX_AVX2_DISABLED_SCALAR_FALLBACK_PASS`
   - AVX2 host path: F64 dot oracle parity PASS (abs diff ~4.44e-16).
6. x86 scalar Q4_K/Q6_K oracle with `RUDY_LFM3_DISABLE_AVX2=1`:
   - five real-model fixtures PASS
   - late-block Inf/NaN failure atomicity PASS
   - all 65,536 binary16 patterns: 63,488 finite exact, 2,048 NaN/Inf rejected.
7. QuickJS-OFF `rudy_test` target builds successfully.
8. Native LFM3 suites 224-231 with scalar path: 8/8 PASS after portable fixture handling; official trace generated from the real GGUF.
9. Linux scalar real-model tests after path fix:
   - tokenizer: 18/18 certified vectors exact parity + 18/18 byte roundtrip PASS
   - ShortConv real GGUF layer-0 Step 0/1/sequence parity PASS.
10. Alpine 3.20 x86_64 / musl container: Debug QuickJS-OFF build + `--version` + hello-world PASS.
11. Alpine 3.20 AArch64 (Docker emulation): full Rudy Debug QuickJS-OFF build PASS; ELF is AArch64; `--version` reports `Linux aarch64`; hello-world PASS.
12. AArch64 NEON QK oracle:
   - NEON default: five real-model fixtures + exhaustive FP16 PASS.
   - `RUDY_LFM3_DISABLE_NEON=1`: same oracle PASS through scalar fallback.
13. Full AArch64 Rudy rebuild with NEON integrated: PASS and smoke PASS.
14. `git diff --check` on scoped portability files: PASS (only pre-existing CRLF warnings on unrelated/previously modified files).

## Remaining gates

- P0: run on a **physical x86_64 CPU without AVX2**, or a reliable CPU-feature-masked VM. The environment override proves dispatch/fallback logic but not absence of every possible illegal instruction on old silicon.
- P0: run on **physical ARM64 Linux hardware** and compare NEON vs scalar for full-model Q4/Q6/Q8 token/logit parity, TTFT and throughput. QEMU proves functional compatibility, not performance.
- P0: execute the new GitHub ARM64 cross-build/QEMU job on CI; local AArch64 musl emulation passed, but CI glibc ARM64 is not yet independently observed.
- P1: expand distro certification to Debian, Fedora/RHEL-family and minimum supported glibc; Alpine/musl is locally verified.
- P1: add release packaging/artifact provenance for Linux AArch64 and musl after CI gates pass.
- P1: validate Docker/Kubernetes cgroup v1/v2 CPU quota, memory limits, queue admission, cancellation, KV rollback and OOM behavior.
- P1: benchmark NEON and scalar on real ARM64 hardware with >=30 warm samples; promote further ARM kernels only with measured gains and numeric parity.
- P1: run the complete 232-suite regression from one exact final binary/source fingerprint after concurrent working-tree changes are stabilized.

## Verdict

- Linux x86_64 glibc functional portability: **PASS locally**.
- Linux x86_64 musl/Alpine functional portability: **PASS locally**.
- Linux AArch64 musl functional build/smoke: **PASS under Docker ARM64 emulation**.
- LFM3 AArch64 NEON numeric micro-oracle: **PASS under ARM64 emulation**.
- Old non-AVX2 physical x86 certification: **PENDING**.
- Physical ARM64 performance/full-model certification: **PENDING**.

Overall universal-Linux production verdict remains **NO-GO** until physical-hardware and final full-regression gates are completed, but the principal build/ISA blockers found in this audit are now implemented and locally verified.
