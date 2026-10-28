# Local gate sweep — commands, evidence, and known findings

**Status:** local gate leg for [GRAND_PLAN](../GRAND_PLAN.md) priority C
("Re-establish runnable green project gates"). Established 28 October 2026 on
`master` at `c6ff726` (`v7.256.1-64-gc6ff726`). Raw logs, evidence summaries,
and SHA256 checksums live under `build/reports/local-gates/` (generated files,
not tracked); this document is the committed summary per the GRAND_PLAN
section 9 evidence format.

A green local sweep is **not** a substitute for hosted CI. The Windows+Linux
CI matrix, Linux LeakSanitizer jobs, and scheduled nightly fuzz remain
**blocked** by the GitHub Actions billing/spending-limit issue (GRAND_PLAN
priority A). Per GRAND_PLAN section 1, checklist boxes stay unchecked until
full acceptance — including CI — is demonstrated.

## How to run

```powershell
# Build (or rebuild) the release binaries first
cmake --build build --config Release --target rudy rudy_test -- /v:minimal

# Release leg: focused suites, LSP/DAP selftests, full 222-suite run,
# CPython differential fuzz parity, root-artifact cleanup, tree verification
python tools/dev/run_local_gates.py --with-fuzz

# AddressSanitizer leg (one-time build, then sweep against the ASan binaries)
cmake -S . -B build-asan -G "Visual Studio 17 2022" `
  -DCMAKE_C_FLAGS="/fsanitize=address /Zi" `
  -DCMAKE_EXE_LINKER_FLAGS="/fsanitize=address /INCREMENTAL:NO /DEBUG"
cmake --build build-asan --config Release --target rudy rudy_test
python tools/dev/run_local_gates.py --tag asan `
  --test-bin build-asan/Release/rudy_test.exe `
  --rudy-bin build-asan/Release/rudy.exe --skip-cleanup
```

Each run writes `build/reports/local-gates/<UTC-stamp>-<tag>/` containing
per-gate logs, `evidence.md` (gate table + environment + checksums), and
`git_status_before/after.txt` proving the user's uncommitted work is never
counted against the gates. The runner refuses to fail the tree-verification
gate on pre-existing working-tree state; it only reports *new* entries.

## Evidence of record — release leg (PASS, 28 Oct 2026, `c6ff726`)

Sweep `build/reports/local-gates/20261028T013520Z-release/`, overall **PASS**:

| Gate | Result |
|---|---|
| Focused `testTraceJitSuite` / `testOnnxEngineSubsystem` | PASS (1/1 each) |
| `rudy lsp --selftest` | PASS (27/27) |
| `rudy dap --selftest` | PASS (10/10) |
| Full test suite | PASS (**222/222** suites, 0 failed) |
| CPython differential fuzz parity | PASS (**100%, 90/90**, 0 mismatches) |
| Root-artifact cleanup dry-run → apply | PASS (0 errors, manifest archived) |
| Tree verification (`git status --porcelain`) | PASS (no new entries) |

Environment: Windows 11 (10.0.26300), AMD Ryzen 7 6800H, cmake 4.3.0-rc2
(VS 17 2022 generator, MSVC 14.44.35207), Python 3.12.7. Binary checksums
(SHA256, from `evidence.md`): `rudy_test.exe`
`310d6747adcbd541bdda0540b3e7d534f5a4272ae5e9f97034004f2c1df2693f`,
`rudy.exe`
`7a77807f7c32a77ebba2efa079a5ed55375710d07d4033eb19fa67c8ed4aadd8`.

## AddressSanitizer leg — first full-suite ASan configuration: RED

The first MSVC `/fsanitize=address` full-suite run (build-asan directory,
same generator and options as above plus `/DEBUG` for symbolized reports)
exposed an **intermittent heap-use-after-free**. This is a real finding, not
a harness artifact — and it plausibly explains an intermittent release-mode
access violation (`0xC0000005`) observed the same day in the same suite
region (sweep `20261028T012958Z-release`, crash after suite
`testLoraResidualAndQ3BlockSuite` while loading RMDL models; log preserved).

Observations across three executions on identical binaries:

| Run | Scope | Result |
|---|---|---|
| ASan full suite, run 1 | 222 suites, aborted at 200/222 | heap-use-after-free (unsymbolized; pre-`/DEBUG`) |
| ASan full suite, run 2 | 222 suites, aborted at 200/222 | heap-use-after-free, **symbolized** |
| `--filter=testFullstackReactUltimateSuite` alone | 1 suite | PASS (no ASan error) |

The crash is data/layout dependent: it only manifests inside the full suite
sequence, always in `testFullstackReactUltimateSuite` (200/222), during its
`initVM` call. Symbolized report (79 lines):
`build/reports/local-gates/asan_uaf_report_run2.txt`; full log:
`build/reports/local-gates/asan_run2.log`.

### Symbolized traces (run 2)

**Read (use):** `markObject` `src/core/memory.c:209` ← `markTable`
`src/core/table.c:173` ← `markRoots` `src/core/memory.c:665` ←
`collectNursery` `src/core/memory.c:1046` ← `reallocate`
`src/core/memory.c:64` ← `copyString` `src/core/object_core.c:204` ←
`defineNativeInTable` `src/stdlib/builtin.c:58` ←
`registerDendriticArchModule` `src/ai/ai_dendritic_arch.c:518` ←
`registerTorchModule` `src/ai/torch.c:1322` ← `registerStandardModules`
`src/stdlib/builtin.c:195` ← `initVM` `src/runtime/vm_core.c:220` ←
`tests/test_suite_fullstack_react_ultimate.c:20`.

**Free:** `reallocate` `src/core/memory.c:77` ← `freeObject`
`src/core/memory.c:996` ← `freeVM` `src/runtime/vm_core.c:251` ←
`tests/test_suite_fullstack_react_extreme.c:131` (the *previous* suite's
teardown).

**Allocation:** `allocateString` `src/core/object_core.c:132` ← `copyString`
`src/core/object_core.c:207` ← `reactServerActionNative`
`src/web/react_server_actions.c:77` ← `callValue` `src/runtime/vm_call.c:300`
← `invoke` `src/runtime/vm_call.c:541`.

### Interpretation and next action

An object allocated while suite *N* ran is freed by `freeVM` during suite
*N*'s teardown, yet a later collection in suite *N+1*'s first nursery GC
still reaches it through root marking — evidence that some state outside the
VM instance (candidates: static registries in `src/web/react_server_actions.c`,
`src/ai/ai_dendritic_arch.c`, `src/ai/torch.c`) retains pointers into a torn
down VM heap, or that `freeVM`/`collectNursery` disagree about cross-VM
ownership. Until this is fixed, the ASan gate is **FAIL** — recorded honestly,
not waived.

Next action: audit the static registries reached by
`registerStandardModules` and the `markRoots` walk for cross-VM lifetime
bugs; fix; then require **two consecutive green ASan full-suite runs** before
treating the leg as established. Candidate follow-up task under GRAND_PLAN
priority C / Gate A ("full current sanitizer suite green").

## LeakSanitizer scope note

MSVC's AddressSanitizer on Windows does not include a leak detector; the LSan
leg of the sanitizer suite therefore requires the Linux CI job, which is
blocked by priority A. No leak claims are made from Windows evidence.

## Reproducing the ASan runtime setup

The ASan runtime DLL (`clang_rt.asan_dynamic-x86_64.dll`,
`VC/Tools/MSVC/<ver>/bin/Hostx64/x64/`) must be loadable: copy it next to
`build-asan/Release/rudy_test.exe` (most reliable) or prepend its directory
to `PATH`. Without it the binary exits with `0xC0000135`
(STATUS_DLL_NOT_FOUND) — distinct from a test failure.

## Resolution (Task 51, 28 October 2026): cross-VM static registry lifetime

Root cause confirmed and fixed: the react server-action registry
(`src/web/react_server_actions.c`) is a C-static `Table` whose keys and
values are GC objects allocated in the current VM's heap. `freeVM()`
released the whole heap but left the entries in place, so the next VM's
first collection reached the freed objects through `markRoots` ->
`markTable` (the KI-27/T33 root-marking that keeps the registry alive is
also what made the stale read observable). The ASan allocation/free/use
trio maps exactly onto that path: `reactServerActionNative` (allocate the
action id) -> the previous suite's `freeVM` (free) -> the next suite's
`initVM`-time collection (use).

Fix (post-`b15dbdf`):
- `reactResetServerActionRegistry()` drops the entries at VM teardown;
  the registry re-initializes lazily on next use.
- `stopHttpServer()` clears the static router root `s_currentRouter` -
  the only other C-static holder that `markRoots` marks (same bug class;
  latent via the background-server teardown path).
- `rmdlGetModelInfo()` (and its streaming twin in the same file)
  terminate the metadata buffer unconditionally - with
  `metadataLen == 0` the old guard left a `malloc(1)` buffer
  uninitialized and the info-dict `strlen` read past the allocation
  (heap-buffer-overflow, the second ASan finding, exposed by the first
  post-fix attempt at `testRmdlNoExecSuite`).
- New `testVmRegistryLifecycleSuite` forces the sequence
  deterministically: register server actions, teardown, collect garbage,
  allocation churn, re-register into the reset registry.

Result: ASan full-suite runs pass twice consecutively post-fix (223/223
suites each, including the new suite), and the release leg passes
223/223 suites with CPython differential fuzz parity 100% (90/90).

The first post-registry-fix attempt honestly still failed - at
`testRmdlNoExecSuite`, with the heap-buffer-overflow above (evidence
`20261028T030903Z-asan-fix1`). After the rmdl fix, sweep
`20261028T031820Z-asan-fix1` and `20261028T032146Z-asan-fix2` are green
back-to-back (223/223 suites each, zero sanitizer reports), and release
sweep `20261028T032438Z-release` passes all 9 gates including CPython
differential fuzz parity 100% (90/90). The red evidence directory is
kept on purpose: it is the record of what the sanitizer gate is for.

Remaining static-holder audit (documented follow-up, not waived): the
cached statics in `src/ai/ai_rsi_dpo.c` (dict-key `ObjString*` cache),
`src/stdlib/builtin_stdlib_itertools.c` (class caches),
`src/stdlib/orm.c` (last-created handles) and `src/runtime/jit.c`
(`g_recFn`) hold GC objects across VM lifetimes but are NOT marked by
`markRoots` and see no cross-VM read in the current suite set - the
Task 50/51 ASan runs prove no such read fires today. If a future suite
touches these across VM lifetimes, they need the same reset treatment as
the registry above.
