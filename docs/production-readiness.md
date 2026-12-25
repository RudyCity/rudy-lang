# RudyLang Production Readiness Ledger

**Status: OPEN — local hardening evidence recorded, not production-certified.**
**Last updated:** 2026-12-25
**Scope:** T1 language core (frontend, compiler, VM, object/GC model, builtin
protocols) and the gates needed to release it. AI/model serving and T3
integrations are outside this entry.

A green local test run is necessary evidence, not a production certificate.
This ledger separates measured local results from the gates that are still
open.

## 1. Evidence recorded in this tranche

Environment: Windows x64, Visual Studio 17 2022 Release configuration, MSVC
build, `RUDY_WERROR=ON`, 2026-12-25. Hosted CI, Linux, macOS,
ASan/UBSan/LSan, and clean-machine runs were not performed. A
`DEBUG_STRESS_GC` Windows build was exercised for a targeted gate; its result
is recorded below.

| Gate | Result |
|---|---|
| Warning-clean build (`rudy` + `rudy_test`) | exit 0 with `RUDY_WERROR=ON` |
| Full registered suite | **239/239 passed, 0 failed, 895.96 s, exit 0** |
| Targeted language/error suites | 9/9 passed: language core, protocols/itertools, Python syntax parity, Python advanced features, Python blockers, syntax fundamentals/stdlib, modern error handling, Python porting fixes, callback regression |
| Callback/dunder regression script | 19 sections passed; also runs the sort-key regression script through the new C suite |
| Provisional CPython 3.14 differential | 340/357 passed, 14 mismatched, 3 skipped, 0 timeouts; unchanged after this tranche. Not a CPython 3.15.2 certification |
| `DEBUG_STRESS_GC` targeted gate | Build exit 0 with `RUDY_WERROR=ON`. 9/9 targeted language suites pass, including `testSyntaxFundamentalsAndStdlibExtSuite` (previously crashed). Full-suite GC stress was not run |

Of the 17 non-PASS cases (14 failed, 3 skipped), 3 were skipped because the
oracle is too old, 10 failed when the older oracle raised `NameError` or
`SyntaxError` on Python 3.15-only features, and 4 were identity-cache stdout
differences tied to the oracle version. The differential runner deliberately
exits non-zero for a provisional oracle.

The former GC-stress crash was root-caused to `OBJ_BIGINT` objects falling
through an `ObjString` cast in `blackenObject()` (the GC read limb bytes as
cons-cell child pointers). The targeted stress gate passes after that fix;
unrestricted stress certification is still pending.

### Fixes verified

- `str()` and `print()` now use the checked `__str__`/`__repr__` boundary.
  A raising callback is caught once, does not fall through to `__repr__` or a
  default object rendering, and does not emit partial print output. A
  non-string dunder result raises `TypeError`.
- `len()` and `__iter__()` no longer mask a raising callback with a secondary
  builtin error.
- `next(instance)`, `next(instance, default)`, `for`, `list`, `dict`, `set`,
  and generator consumers propagate non-`StopIteration` errors from
  `__next__` unchanged. The temporary `StopIteration` handler is consumed and
  cleared; normal exhaustion, repeated defaults, and a later iterator remain
  balanced.
- `getattr()`/`hasattr()` route `__getattr__` through the checked dunder
  helper. `str.join()` stops after a single failing `__str__`. `hash()` honours
  `__hash__` and rejects non-integer results. Container hashing (dict/set
  literals, subscript, membership, delete, `dict.pop`, `set.remove`, and the
  dict/set `&`, `|`, `^` operators) propagates `__hash__` exceptions instead of
  crashing or masking them; the literal/print opcodes refresh the VM frame
  pointer after an unwind.
- `dict.setdefault()` returns the existing value or inserts the supplied
  default without swallowing hash exceptions. `min()`/`max()` accept `key=`
  callbacks and `default=` for an empty iterable; validating keys, raising key
  callbacks, and unknown keywords leave the handler path balanced.
- GC marking no longer reads non-string objects through the string cons-cell
  overlay. In particular `OBJ_BIGINT` is no longer cast to `ObjString*` in
  `blackenObject()`, fixing the GC-stress SIGSEGV on multi-digit base-prefixed
  literals such as `0b10` and `0o755`.
- `tests/callback_raise_regression.rdy` covers these contracts.
  `testCallbackRegressionScriptsSuite` executes it and
  `tests/sort_key_regression.rdy`; the latter was previously an orphaned file
  not run by the runner. Registered suite count is now 239.

## 2. Known open core gaps

These are confirmed at the recorded revision, not hypothetical issues. They
are not covered by the green suite and must not be read as fixed.

| Gap | Reproduction / observed behavior | Relevant code |
|---|---|---|
| `min()`/`max()` key ordering is limited | Key results compare only when both are numbers or both are strings; `min([(1, "a"), (0, "b")], key=lambda x: x)` raises `TypeError` instead of returning `(0, "b")` | [builtin_core.c](../src/stdlib/builtin_core.c) (`minMaxOrderCompare`) |
| `min()`/`max()` accept a single non-iterable | `min(5)` returns `5`, while CPython raises `TypeError`; this is a pre-existing Rudy extension | [builtin_core.c](../src/stdlib/builtin_core.c) (`builtinNumericExtremeWithOptions`) |
| User iterator `for` loops materialize eagerly | A `for` loop over an instance iterator collects the whole iterator before running the body, unlike CPython streaming; an infinite iterator will not yield control | recorded as a known M5-A limitation in [the Python 3.15.2 baseline audit](audits/2026-11-01-rudy-python-3152-m0-baseline-audit.md) |

Additional parity evidence: `GFI-01` in `GOOD_FIRST_ISSUES.md` describes a
string-literal `/*` space-swallow bug that is no longer reproducible. The
existing `benchmarks/repro_t41_string_slashstar.rdy` pins the correct Python
semantics (16/16) and records that the original observation came from a
corrupted incremental build. The queue entry is stale documentation, not an
open lexer defect.

## 3. Verification still required

1. **Sanitizers and GC stress:** ASan/UBSan/LSan and full-suite GC stress are
   still unverified. The targeted `DEBUG_STRESS_GC` gate passes 9/9 language
   suites after the BigInt marking fix; the full stress suite is not run.
2. **Cross-platform:** build and run on Linux and macOS; Windows-only results
   do not prove portability.
3. **Hosted CI:** close the GitHub Actions billing/spending-limit blocker
   recorded in [GRAND_PLAN.md](../GRAND_PLAN.md) and rerun all gates.
4. **Python conformance:** run the differential runner against the exact
   CPython 3.15.2 oracle and address the known gaps above before claiming
   parity.
5. **Fuzzing:** rerun the compiler/differential fuzz cadence after these VM
   and stdlib changes; no new fuzz campaign was run for this tranche.

## 4. Reproduction commands

```powershell
cmake -S . -B bui-msvc-med -DRUDY_WERROR=ON
cmake --build .\bui-msvc-med --config Release --target rudy rudy_test --parallel 4
.\bui-msvc-med\Release\rudy_test.exe testCallbackRegressionScriptsSuite
.\bui-msvc-med\Release\rudy_test.exe
```

Targeted forced-GC build:

```powershell
cmake -S . -B build_gc -G "Visual Studio 17 2022" -A x64 `
  -DRUDY_WERROR=ON -DCMAKE_C_FLAGS="/DDEBUG_STRESS_GC"
cmake --build .\build_gc --config Release --target rudy rudy_test --parallel 4
.\build_gc\Release\rudy_test.exe testCallbackRegressionScriptsSuite
.\build_gc\Release\rudy_test.exe testSyntaxFundamentalsAndStdlibExtSuite
```

Provisional Python differential (replace the oracle path and report path):

```powershell
python tools\python_compat\differential_runner.py `
  --cpython <path-to-python.exe> `
  --rudy .\bui-msvc-med\Release\rudy.exe `
  --allow-provisional `
  --report <report.json>
```

## 5. Sign-off rule

Do not mark the language production-ready, or replace this ledger with a
green badge, until the sanitizer/GC-stress, cross-platform, hosted-CI, exact-
oracle, and fuzz evidence in section 3 is available. Each closed item should
link its command, raw result, and commit or pull request.
