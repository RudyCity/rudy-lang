# Rudy Lang — CPython 3.15.2 Full Compatibility Master Plan

**Date:** 2026-11-01 (Asia/Jakarta)
**Repository:** G:\project\rudy-lang
**Branch:** master; source audit HEAD 7ecf770
**Status:** MASTER PLAN — NOT IMPLEMENTED / GLOBAL NO-GO FOR “100% PYTHON COMPATIBLE”
**Oracle:** CPython 3.15.2; Python 3.14.x as migration reference
**Workspace:** In place only, no new worktree, preserve other changes, scoped commit, no push without permission.

## 0. Objective and honest scope

Build Rudy Lang into a native interpreter capable of running ordinary Python 3.15.2 programs with CPython-equivalent syntax and observable behavior, while retaining Rudy-specific syntax and its AI runtime.

“Python compatible” has independent dimensions:

| Category | Contract | Certification |
|---|---|---|
| PY-SYNTAX | Valid/invalid CPython grammar matches | Versioned grammar corpus, positive and negative tests |
| PY-SEMANTICS | Same values, side effects, scopes, exceptions | CPython differential oracle, native Rudy backend only |
| PY-BUILTINS | Python types, dunder methods, functions | Each public API and edge case tested |
| PY-STDLIB | Python standard modules and OS behavior | Versioned module/function inventory and tests |
| PY-PACKAGING | venv, wheel/sdist, metadata, module imports | Pinned clean-room package integration |
| PY-ABI-BRIDGE | C-extension wheels via actual CPython backend | Explicitly bridged, not native |
| PY-NATIVE-ABI | CPython C extensions inside Rudy VM, no CPython interpreter | Entirely separate future ABI program |
| PY-PLATFORM | Windows/Linux/macOS and CPU matrix | Actual per-platform test evidence |

Never count a bridged test as native PASS. Never treat a Python-looking module name, 224 Rudy suites, or a fallback simulator as proof of overall compatibility. Each release must identify Python version, backend, OS, supported modules, and exclusions.

### Runtime selection contract

- **Proposed: rudy --python program.py** — strict Python 3.15.2 dialect on Rudy VM; source semantics are the native target.
- **Existing: rudy script.rdy** — Rudy language dialect. Preserve its extra operators (??, ??=, ?., |>, arrow sugar), AI features and existing user code.
- **Proposed: rudy --python-backend=cpython program.py** — explicitly embed/use genuine matching CPython when dependencies require its interpreter or C ABI. Must report backend and never claim native Rudy execution.

Python strict mode must reject Rudy-only syntax; a failed native Python test MUST NOT silently fall back to CPython or a simple evaluator.

## 1. Authoritative reference and version control

Canonical sources:
- https://docs.python.org/3.15/reference/grammar.html — PEG grammar
- https://docs.python.org/3.15/reference/ — full language semantics
- https://docs.python.org/3.15/reference/datamodel.html — Python object model
- https://docs.python.org/3.15/reference/import.html — imports
- https://docs.python.org/3.15/library/functions.html — builtins
- https://docs.python.org/3.15/library/index.html — standard library
- https://docs.python.org/3.15/whatsnew/3.15.html — version delta
- https://docs.python.org/3.15/c-api/ — CPython C API
- https://docs.python.org/3.15/extending/ — embed and extension model
- https://docs.python.org/3.15/library/test.html — official regression runner
- https://packaging.python.org/en/latest/specifications/ — packaging
- https://peps.python.org/pep-0790/ — Python 3.15 release schedule

Pin the CPython 3.15.2 binary and canonical source by SHA-256. Record sys.version, Python build flags, platform, architecture, release metadata, test fixture license and hash.

Explicit Python 3.15 deltas: PEP 798 comprehension unpacking, PEP 810 lazy imports, PEP 814 frozendict, PEP 661 sentinel, PEP 686 UTF-8 default, and Python 3.15 free-threaded stable ABI (abi3t). Verify all release changes, not just these highlights. Include Python 3.14 t-string/template string and typing changes as prerequisites.

CPython and bundled standard library redistribution require PSF and component-specific license review. Any imported third-party dependency must have a documented commercially compatible license, attribution and SBOM entry.

## 2. Grounded repository audit

These are observed code structures, NOT parity certificates.

| Area | Existing source | Gap / mandatory audit |
|---|---|---|
| Lexer and tokens | src/frontend/lexer.c, include/rudy/frontend/token.h | Unicode names, encoding, exact 3.15 tokens, literals and strict dialect |
| Compiler/parser | src/frontend/compiler_*.c, compiler_rules.c, compiler_collections.c | Handwritten Pratt parsing vs full PEG, soft keywords, error positions, precedence |
| VM | src/runtime/vm*.c, src/runtime/vm_ops_*.c | Python calls, frame/exception machinery, GC, coroutine semantics |
| Value types | include/rudy/core/value.h | VAL_INT is currently int64_t; Python int is arbitrary precision |
| Objects | include/rudy/core/object.h | Descriptors, MRO, identity/hashing, weakref, frozenset/frozendict |
| Iteration | src/runtime/vm_ops_collections.c, src/stdlib/builtin_core.c | OP_ITER can materialize generator source; zip/enumerate currently eager lists |
| Builtins | src/stdlib/builtin_*.c | Full signatures, Python numeric/string/collection protocols not proven |
| Imports | src/frontend/compiler_stmt_import.c, src/runtime/vm_ops_import.c | importlib loaders, namespace packages, caching, circular imports |
| Polyglot bridge | src/polyglot/python_bridge.c and python_bridge_call.c | CPython dynamic symbols, refcounts, GIL, fallback simulator must not count as parity |
| Packages | src/tooling/pkg_manager.c, src/tooling/cli.c | Calling pip by shell is not wheel/venv/import compatibility |
| Existing tests | tests/test_runner.c, test_suite_real_python_syntax.c, modern .rdy tests | Native Rudy regression is not CPython conformance; no general differential ledger |
| Existing docs | README.md, docs/grammar.ebnf, docs/modern-expressions.md | Truthful per-version and per-API coverage matrix needed |

At planning time, existing branch HEAD is 7ecf770; preserve unrelated src/stdlib/builtin_stdlib_io.c edits and older untracked R4/R5 documents. A pre-existing detached worktree exists but MUST NOT be cloned or replaced.

## 3. Engineering invariants

1. Native Python conformance measured with CPython bridge disabled, including no fallback simulator.
2. Correctness first; JIT ON and OFF must agree, and GC stress must not alter program results.
3. New arbitrary precision int representation must preserve safe small-int optimization, hash/equality and FFI contracts.
4. Generators and iterators must be lazy and resource-bounded where CPython specifies laziness.
5. Real exceptions must propagate: never turn exhausted generators or failed native functions into silent successes.
6. Python mode and Rudy mode separated; do not break existing .rdy programs.
7. All native/bridge reports include backend, Python version, OS, test counts and skip reasons.
8. No uncontrolled network, arbitrary package execution or untrusted wheel downloads in CI.
9. One writer per source file, independent reviewer, bounded parallelism, no new worktree.
10. Scoped commits only; no reset, clean, stash, broad git add, or push without approval.

## 4. M0 — Pinned CPython oracle and complete gap inventory (P0)

**Deliverables & M0 Batch Status:**
- `docs/python-compat/python-3152-compatibility-matrix.json` (149 CPython 3.15.2 builtins, 53 inspectable signatures, 91 non-introspectable with documented limitations; 296 stdlib modules, 268 importable, 7,854 public members, 3,309 inspectable signatures, 925 non-introspectable, import side effects safely isolated)
- `docs/python-compat/python-3152-grammar-rule-inventory.json` (278 PEG rules, 663 production alternatives from official v3.15.2 python.gram, SHA256 `36722c947a268326f585c12c1be2b7be62cb8034ad0ccebc85807b41795a30e6`; explicit coverage metrics: 70/278 rules [25.18%] tested by manifest cases, 208 unverified rules)
- `docs/python-compat/semantic-gap-ledger.md` (15 P0 blockers, 21 P1 gaps, 4 P2 gaps triaged with exact stdout/stderr differentials; 2 P0 blockers remediated)
- `tools/python_compat/differential_runner.py` (hardened differential runner, comprehensive exception taxonomy, crash/assertion/signal detection, false-PASS defense on positive test cases, native-only backend verification, duration telemetry)
- `tools/python_compat/compat_matrix.py` (official oracle probe for per-member callable signatures and stdlib exports with complete side-effect isolation and platform reporting)
- `tools/python_compat/grammar_inventory.py` (production-level PEG grammar parser, rule-boundary validation, and explicit manifest coverage metrics)
- `tests/python_compat/cases.json` (131 verified differential test cases across grammar, numeric, builtins, scopes, exceptions, datamodel, iteration, unicode, 3.15 features, and strict dialect with explicit mode and grammar rule linkage)
- `tests/python_compat/test_framework.py` (13 unit tests for differential runner, classifier, crash detection, false-PASS defense, output truncation, version gate, and evaluation matrix)
- `docs/audits/2026-11-01-rudy-python-3152-m0-baseline-audit.md` (audit report with oracle SHA256 `d4e19e9a33268fb0ce575a24ab2d4b85972524f1933df008a6befc14dce19fbd`)
- `docs/audits/python-compat-m0-baseline.json` (machine-readable baseline evidence for all 131 cases: 100 PASS, 31 FAIL)

**M0 Differential Test Results (Current Post-Remediation Checkpoint):**
- Total cases executed: 144 (131 baseline + 8 M2-A + 5 new M2-B fixtures)
- PASS: 120 (improved from 113 in M2-A; improved from 78 baseline)
- FAIL: 24 (reduced from 26 in M2-A; reduced from 42 baseline)
- UNSUPPORTED: 0
- TIMEOUT: 0
- SKIPPED: 0
- Bridge status: Disabled (native Rudy CLI only; bridge contamination actively guarded)

**Remediated G0 / P0 & P1 Blockers in Latest Batches:**
1. **Strict Python dialect architecture (`--python` & `.py` context):** Enforced scoped strict Python dialect in `include/rudy/frontend/compiler.h`, `src/frontend/compiler.c`, `src/frontend/compiler_expr.c`, and CLI (`include/rudy/tooling/cli.h`, `src/tooling/cli.c`). Compile-time rejection of Rudy-only syntax extensions (`??`, `??=`, `?.`, `|>`, `=>`) with exact `SyntaxError` while preserving 100% compatibility for Rudy `.rdy` execution.
2. **Call-site argument ordering (`f(a=1, 2)` & `f(**kw, 2)`):** Enforced in `src/frontend/compiler_core.c` (`argumentList`). Emits canonical compile-time `SyntaxError: positional argument follows keyword argument` or `positional argument follows keyword argument unpacking` while preserving valid keyword-only and starred unpacking calls (`f(1, b=3)`, `f(1, *[2, 3])`).
3. **Compile-time loop and function boundary control statements:** Enforced in `src/frontend/compiler_stmt_control.c` and classified in `src/core/diagnostic.c`: `'break' outside loop`, `'continue' not properly in loop`, and `'return' outside function` now fail with compile-time `SyntaxError` (exit code 65) matching canonical CPython behavior rather than falling through to runtime exceptions.
4. **Top-level `yield` native crash (SIGSEGV / exit code 139):** Fixed in `src/frontend/compiler_expr.c` by rejecting `yield` expressions when `current->type == TYPE_SCRIPT`, emitting `SyntaxError: 'yield' outside function` (exit code 65) classified under `DIAG_CAT_SYNTAX` in `src/core/diagnostic.c`. Verified with positive/negative differential test case `grammar_negative_yield_outside_func` (PASS) and C unit regression in `test_suite_diagnostic.c`. Valid generator functions remain unaffected.
5. **Invalid parameter ordering (`def f(a=1, b): pass`):** Fixed in `src/frontend/compiler_decl.c` by enforcing Python parameter ordering invariants (non-default positional parameters cannot follow default parameters; parameters cannot follow `**kwargs`), while preserving valid keyword-only parameter definitions following bare `*` or `*args`. Emits `SyntaxError: parameter without a default follows parameter with a default` classified under `DIAG_CAT_SYNTAX`. Verified with differential test cases `grammar_negative_invalid_parameters` (PASS), `grammar_negative_invalid_kwds` (PASS), `grammar_param_with_default` (PASS), `grammar_slash_with_default` (PASS), `grammar_slash_no_default` (PASS), and C unit regressions.
6. **Arbitrary-precision BigInt arithmetic & literal parsing (Milestone M2-B):** Implemented native heap `ObjBigInt` with 30-bit limbs, transparent int64 overflow promotion, Knuth-style multi-limb floor division/modulo, two's complement bitwise logic, decimal and prefixed literal parsing, and base-10 formatting. Resolves `bigint_power_100`, `bigint_decimal_literal`, and 5 new differential fixtures.

**G0 Decision:** **G0 NO-GO / M2-B COMPLETED (In Progress)**
Oracle is reproducible and pinned (CPython 3.15.2); grammar production inventory is complete; builtin/stdlib signatures are inventoried across 7,854 public members; differential harness is hardened with false-PASS defense; 24 semantic discrepancies remain triaged (5 P0, 15 P1, 4 P2 across 144 differential cases). M2-A native numeric foundation and M2-B arbitrary precision BigInt are completed. Full Python 3.15.2 conformance is NOT certified. Do NOT proceed to broad M1 certification until remaining G0 blockers (M3 Unicode codepoints, M5 lazy iterators) are remediated.

**Next Immediate Batch (M3 Unicode Codepoint Model):**
1. Implement UTF-8 codepoint indexing and slicing in string object methods.
2. Unicode string length (`len(s)`) by codepoint instead of byte length.
3. Unicode escape sequence decoding (`\u`, `\U`) in compiler string parser.

## 5. M1 — Strict Python 3.15.2 grammar and diagnostics (P0)

- Implement versioned lexer/parser frontend based on actual 3.15 grammar, with validated lowering to Rudy IR. Do not approximate Python grammar solely with isolated token lookahead.
- Unicode NFKC identifiers, soft keywords, encodings, source spans, indentation, line continuation, source strings/bytes/f/t strings, literals and error diagnostics.
- Full expression grammar: operators, precedence, calls, assignment expressions, annotations, starred targets, comprehensions (including 3.15 unpacking), generators, lambdas, slicing.
- Full statements: def/class/decorators, sync/async functions, try/except/except*, with/async with, match/case, type parameters, imports, control flow, exceptions.
- Strict .py must reject Rudy-only ??, ??=, ?., |> and non-Python arrow expressions without opt-in.
- Use grammar-guided fuzz, negative syntax corpus, parser crash/timeout tests and precise SyntaxError spans.

**G1 GO:** every canonical grammar production mapped to accepted/rejected cases, no unexplained mandatory syntax differential; fuzz/sanitizer evidence.

## 6. M2 — Python BigInt, numeric model, Unicode (P0)

### M2-A: Native Numeric Semantics & Subtyping (COMPLETED)
- **Boolean Numeric Subtype:** In full conformance with Python 3.15.2, booleans function as an integer subtype (`True + 1 == 2`, `True - True == 0`, `False - 1 == -1`, `~True == -2`, `-True == -1`, `+True == 1`) in VM opcode fast paths, runtime helpers (`vm_ops_arith.c`), and compiler expression folding (`compiler_expr.c`), without modifying global `IS_NUMBER` / `AS_NUMBER` macros to protect AI subsystem ABI and avoid uninitialized union punning.
- **Hash Invariants & Dict Key Coalescing:** Normalized float whole numbers to integer hash representation (`hashValue(1.0) == hashValue(1) == hashValue(True)`), enabling slot deduplication in `dictKeyMatches` (`object_core.c`) so that `{True: 'a', 1: 'b', 1.0: 'c'}` coalesces to length 1.
- **Builtin `divmod` Contract:** Resolved duplicate registration collision between `builtin_core.c` and `builtin_reflect.c`. Builtin `divmod` now returns a canonical `ObjTuple*` `(q, r)` with integer floor division, modulo with sign matching divisor, boolean operand support, zero-division error handling, and `INT64_MIN / -1` overflow guard.
- **Small Int Constant Folding & Overflow UB Guards:** Handled negative exponent power folding to float (`2 ** -2 == 0.25`), identity folds ($0^0=1, 1^n=1$), and guarded exponent ranges $\ge 63$ against MSVC undefined behavior casting.
- **Verification:** 139 differential cases executed (113 PASS, 26 FAIL, 0 UNSUPPORTED, 0 TIMEOUT); 18/18 independent native regression tests in `test_m2a_regression.py` PASS; all 226 Rudy native test suites PASS with zero regression.

### M2-B: Arbitrary Precision BigInt Architecture (COMPLETED)
- **Object Representation:** Defined `ObjBigInt` (`OBJ_BIGINT`) containing:
  ```c
  typedef struct {
      Obj obj;
      int sign;          // +1, -1, or 0
      size_t count;      // Number of active 30-bit limbs
      size_t capacity;   // Allocated limb capacity
      uint32_t inline_digits[MP_INLINE_CAP]; // 4 inline limbs (120 bits)
      uint32_t* digits;  // Little-endian base-2^30 limb array
  } ObjBigInt;
  ```
- **Transparent Promotion & Demotion:**
  - 64-bit arithmetic operations in `vm.c` and `vm_ops_arith.c` (`OP_ADD`, `OP_SUBTRACT`, `OP_MULTIPLY`, `OP_SHIFT_LEFT`, `OP_POWER`, `OP_FLOOR_DIVIDE`, `OP_MODULO`) detect signed integer overflow.
  - Upon overflow, automatically promote operands to heap-allocated `ObjBigInt` and complete the operation without truncation.
  - If a BigInt operation produces a result whose magnitude fits within `[INT64_MIN, INT64_MAX]`, automatically demote to `VAL_INT` (small integer unboxing).
- **Arithmetic Algorithms:**
  - Addition / Subtraction: $O(N)$ schoolbook limb addition with carry propagation.
  - Multiplication: Schoolbook multiplication with Karatsuba-compatible representation across 30-bit limbs.
  - Division & Modulo: Knuth-style multi-limb division and modulo (`divModMagnitudes`), matching Python floor division towards $-\infty$ and divisor-sign matching remainder conventions across all sign quadrants.
  - Power: Binary exponentiation by squaring (`bigIntPower`), eliminating floating-point precision loss.
  - Bitwise Logic: Arbitrary-precision two's complement `&`, `|`, `^`, `~` with infinite sign extension and GC protection.
- **Parser & Decimal I/O:**
  - Integrated arbitrary precision literal parsing in `compiler_expr.c` (`number()`): literals with $> 18$ digits or prefixed literals (`0x`, `0o`, `0b`) exceeding `INT64_MAX` parse directly into `ObjBigInt`.
  - Base-10 string formatting: Radix conversion in `bigIntToString()` and `object_print.c` for display and introspection.
- **GC & Lifecycle Integration:**
  - Registered `OBJ_BIGINT` in `memory.c` (`freeObject`, `blackenObject`) and fixed object validation ceiling bounds (`validateObjects`, `freeObjects`) ensuring clean heap teardown.
- **Verification:** 13/13 unit tests in `test_m2b_regression.py` PASS; all 7 BigInt differential fixtures against CPython 3.15.2 oracle PASS.

**G2 GO:** >64-bit integer golden fixtures, math and Unicode differential corpus, GC/overflow/sanitizer tests PASS. No arbitrary size limitation misrepresented as normal Python.

## 7. M3 — Python object model, descriptors, built-in containers (P0)

- type/object model, metaclass preparation, C3 MRO, super, slots, __new__/__init__, descriptors/property, __getattribute__/__getattr__, __set_name__, __class__ and __dict__.
- Full rich comparison, hashing/equality/identity invariants; list/tuple/set/dict methods, insertion ordering, view objects, iteration mutation, frozenset.
- Python 3.15 frozendict and sentinel; weakrefs, finalizers, cyclic GC, correct temporary rooting and object lifetime across calls.
- Separate Python built-in behavior from Rudy extensions.

**G3 GO:** full object and collection differential suite, memory/GC stress and independent lifetime/security audit PASS.

## 8. M4 — Scopes, function calls, exceptions, introspection (P0)

- Positional-only and keyword-only params, defaults, starargs/kwargs, exact binding errors, decorators and closure cell/free variables.
- global/nonlocal, nested class scope, comprehension scope, UnboundLocalError vs NameError and late-binding behavior.
- Exception hierarchy, raise-from, cause/context, notes, ExceptionGroup and except*, with/context manager cleanup, traceback frames.
- eval/exec/compile, globals/locals/vars, inspect and reflection, code/function metadata and associated Python caveats.

**G4 GO:** differential binder, exceptions, nested scope and introspection conformance with no unresolved P0/P1 semantics.

## 9. M5 — Full lazy sync and async iteration (P0)

- Canonical iter/next, __iter__/__next__, StopIteration, generator send/throw/close, yield from, PEP 479.
- Replace eager OP_ITER realization for generator sources in strict mode; preserve exact iterator consumption and side effects.
- Lazy zip, enumerate, map, filter, reversed and itertools; sync loops/comprehensions use same protocol.
- Async __aiter__/__anext__, async generators, StopAsyncIteration, cleanup/cancellation.
- Strong GC/rooting and no fake default on unhandled generator error.

**G5 GO:** infinite sources demonstrate bounded memory; nested generators, early termination, lifecycle, exceptions and side effects match CPython. zip/enumerate are true iterators in strict mode.

## 10. M6 — Imports, modules, execution modes and sys.path (P0)

- Module caching, __spec__, __package__, __path__, __file__, __cached__, sys.modules and importlib finders/loaders.
- Relative imports, namespace packages, packages/__init__.py, circular imports, zip imports, loader hooks and cache invalidation.
- CLI file.py, -m, -c, stdin, sys.argv, sys.path, sys.prefix, startup flags, site, PYTHONPATH, venv activation and __main__.
- No implicit CPython backend when unsupported import encountered.

**G6 GO:** package fixture matrix and CLI differential PASS on declared platforms.

## 11. M7 — Native standard library module coverage (P1)

Track every public module/class/function as native-complete, native-partial, bridge-only, platform-unavailable or unsupported. A successful import is NOT proof of parity.

Parallel clusters:
- Foundation: builtins, sys, types, abc, collections, collections.abc, contextlib, copy, weakref, enum, dataclasses, typing.
- Functional: itertools, functools, operator, heapq, bisect, graphlib, statistics.
- Numeric/text: math, cmath, decimal, fractions, random, re, string, difflib, textwrap, json, csv, struct, base64, codecs, unicodedata.
- Filesystem/OS: io, pathlib, os, os.path, tempfile, shutil, glob, fnmatch, stat, mmap, signal, subprocess.
- Diagnostic: warnings, traceback, logging, inspect, ast, tokenize, dis, pdb, unittest, doctest, pprint.
- Network/crypto: socket, ssl, selectors, urllib, http, email, hashlib, hmac, secrets, ipaddress, uuid, sqlite3.
- Concurrency: asyncio, contextvars, threading, queue, concurrent.futures, multiprocessing, concurrent.interpreters.
- Packaging: importlib, importlib.metadata, pkgutil, runpy, site, venv, zipfile, tarfile.

**G7 GO:** all mandatory APIs individually inventoried/tested, per-OS applicability recorded, skips linked to issues.

## 12. M8 — Asyncio, concurrency, tasks and context (P1)

Implement coroutine object lifecycle, await/async with/async for, task groups, cancellation propagation, timeouts, contextvars, event loop policy, threading primitives, multiprocessing/process isolation and thread-safe GC/exception behavior. Rudy actors are not substitutes for Python APIs unless semantically tested.

**G8 GO:** CPython asyncio/cancellation, thread/process and context differential; race and lifetime tests PASS.

## 13. M9 — Python 3.15 and 3.14 feature delta (P1)

Version-by-version PEP mapping including template strings, comprehension unpacking, lazy imports, frozendict, sentinel, UTF-8 defaults, type features and deprecations. Mark source-visible features separately from CPython implementation-only changes and free-threaded ABI behavior.

**G9 GO:** every applicable 3.15 version change implemented/tested or explicitly excluded with honest scope.

## 14. M10 — Packaging, venv, wheels and pure-Python ecosystem (P1)

- pyproject.toml and build backend specifications, PEP 517/518, wheel/sdist metadata and dependencies, dist-info, entrypoints.
- venv, pip execution semantics, versioned module search, editable installs, offline reproducible packaging.
- Clean-room pinned pure-Python package compatibility with transitive dependency inspection; examples: packaging, attrs, click, six and selected pytest-related modules (classification verified before testing).
- Record hashes, licenses, sandbox execution and exact backend.

**G10 GO:** pinned packages install/import/run natively with actual integration tests and no hidden CPython.

## 15. M11 — CPython bridge, native wheels and C ABI boundary (P1/P2)

Audit dynamic CPython symbols, version checks, refcounts/borrowed refs, PyObject ownership, GIL, thread state, exception translation, buffer protocol, interpreter shutdown/restart, ABI3 and 3.15 ABI3t wheels. Remove the fallback evaluator from strict conformance paths and fail closed.

Implement explicit CPython backend for version-matched wheels. Native C extension binary-ABI emulation inside Rudy is a **separate major initiative** requiring its own object layout, refcount and ABI certifications; a working bridge does not prove native C ABI compatibility.

**G11 GO:** real CPython-backed extension wheels on supported OS, ownership and sanitizer checks, backend visibility.

## 16. M12 — Differential conformance, fuzz, security and CI (P0 continuous)

- Canonical CPython 3.15.2 oracle fixtures and approved portions of Lib/test.
- Negative grammar and fuzz tests, deep recursion, malformed bytes, import cycles, exceptions, stress GC, OOM injection and sanitizers.
- JIT OFF/ON, Debug/Release and Windows x64/Linux x64/macOS ARM64/x64 as available.
- Isolate expensive native GGUF/BitNet suites from quick Python language gates; complete them separately for release.
- Performance comparison measured independently after correctness with pinned hardware.

**G12 GO:** zero unresolved P0/P1 mandatory semantic discrepancies, actual complete end-of-run summary, no silent skip; independent reviewer signs evidence.

## 17. M13 — Developer experience and tooling (P2)

Python-mode doctor, interpreter diagnostics, source maps, LSP/IDE, formatter, typing, debugger, packaging UX, compatibility scanner and migration warnings for Rudy-specific syntax.

**G13 GO:** sample .py projects and documented environments can be set up and debugged without undocumented workarounds.

## 18. M14 — Independent full release audit (P0)

- Repeat all applicable gates against final committed revision.
- Audit safety, licensing, supply chain, GC, ABI bridge and OS matrix.
- Publish source/stdlib/package coverage with limitations, evidence and independent sign-off.
- Maintain Python 3.15 patch updates and versioned future Python compatibility.

**G14 GO:** only then claim native source compatibility for the specifically tested Python 3.15.2 profile and OSs. Unqualified “100% drop-in CPython” or “all C wheels native” remains NO-GO without separate proof.

## 19. Dependency graph

~~~text
M0 Oracle + inventory
 |-- M1 Grammar ----+
 |-- M2 BigInt -----+--> M4 Calls/scopes/exceptions --> M5 Iterators
 |-- M3 Object model+                              |--> M6 Imports
 |                                                |--> M7 Stdlib
 |                                                |--> M8 Async
 M1 --> M9 Python 3.15 deltas
 M6 + M7 --> M10 Pure-Python packaging --> M11 CPython bridge
 M1..M11 --> M12 CI/conformance --> M13 tooling --> M14 independent release
~~~

Critical path: M0 first, then parallel M1/M2/M3 with strict file ownership, then M4/M5/M6. Stdlib/async/version delta can fan out only after the corresponding core semantics are stable.

## 20. First actionable batch (M0, no production runtime edits)

1. Pin CPython 3.15.2 on Windows and Linux; record binary hash, version, flags, license.
2. Build comprehensive token/grammar/opcode/type/builtin/stdlib/API inventory.
3. Implement oracle runner comparing native Rudy and CPython; disable bridge for native scoring.
4. Seed baseline repros: 2**100, modulo/floor negative, bool/int hash keys, generator send/throw/close, infinite-source zip, package import and namespace import, async exception behavior, pure Python syntax vs Rudy extension syntax.
5. Rank failures P0/P1/P2, attach each to Python spec/PEP and source files, generate a machine-readable coverage heatmap.
6. Write independent baseline audit; commit only newly created framework and docs, no R5 or unrelated files.
7. Open design RFCs for BigInt, strict Python dialect, unified lazy iterator protocol and Python exception propagation.

**Next batch:** M1 strict syntax + M2 bigint foundation + M3 object protocols. Do not assign dozens of agents simultaneously before the oracle exists.

## 21. Work tickets, success metrics and exact evidence

Each ticket MUST contain: ID, PEP/spec target, reproducible mismatch, native/bridge backend, source ownership, dependencies, expected code/tests, edge/exception/GC cases, OS applicability, risk, pass/fail proof and reviewer signoff.

Track at least:
- grammar productions tested vs canonical grammar and negative tests;
- native semantic PASS / actually executed oracle cases;
- builtins complete / Python 3.15.2 API inventory;
- stdlib module/function tested complete vs target inventory;
- pure Python packages that install/import/run fully natively;
- wheel/extension test results with exact CPython bridge/ABI/OS;
- security and memory stress / failures / untested cases;
- full Rudy regression ending at final summary, not “223/224 reached.”

Suggested future target: full mandatory language syntax and semantics with **zero unexplained P0/P1 mismatches**, all advertised complete stdlib APIs individually tested, independent full regression and security review. These are **acceptance conditions, not current results**.

## 22. Risks, safeguards and repository hygiene

| Risk | Required mitigation |
|---|---|
| int64_t cannot represent Python huge ints | Tagged small-int + arbitrary precision BigInt, GC/hash/FFI migration |
| Pratt grammar differs from CPython PEG | Versioned strict-mode grammar differential and AST tests |
| OP_ITER eager materialization | True iterator machinery and infinite-stream bounded-memory tests |
| CPython fallback simulator hides gaps | Fail closed in strict/bridge mode, separate BRIDGED_PASS |
| Stdlib platform-specific APIs | Per-OS applicability and per-public-function inventory |
| Native binary extensions assume CPython ABI | Actual CPython backend first; native ABI separate certification |
| Untrusted packages and licensing | Offline checksummed fixtures, SBOM/NOTICE and isolated execution |
| Concurrent R5/AI work and dirty files | One writer per file, preserve changes, in-place no new worktree |
| Long/full inference suite | Separate CI tier, no fake PASS before final summary |
| Performance regression on Rudy-native AI runtime | Strict dialect isolation and JIT ON/OFF correctness |

At plan creation, preexisting tracked change **src/stdlib/builtin_stdlib_io.c**, untracked R4/R5 audits/plans and detached **.kilo/worktrees/spangle-hoverfly** must remain untouched. Never use git clean, reset, stash, force push, new worktree, or broad add. Only scoped commits on master; no push without explicit request.

## 23. Final release checklist

- [ ] M0 pinned oracle, inventory and independent gap audit
- [ ] M1 strict Python 3.15.2 lexer/parser/diagnostics
- [ ] M2 arbitrary precision, Unicode and numeric semantics
- [ ] M3 full data/object/descriptor/container model
- [ ] M4 calls, scopes, exceptions and introspection
- [ ] M5 truly lazy sync/async generator iteration
- [ ] M6 importlib/packages/CLI/venv paths
- [ ] M7 mandatory native stdlib API profile
- [ ] M8 asyncio, cancellation and OS concurrency
- [ ] M9 full Python 3.15 release delta
- [ ] M10 pure Python packaging and package integration
- [ ] M11 explicitly bridged C extensions; native ABI not misrepresented
- [ ] M12 differential, sanitizer, fuzz, OS and final regression PASS
- [ ] M13 tooling and truthful docs
- [ ] M14 independent audit and qualified GO

**Decision: NO-GO until all applicable target gates have real proof. Start with M0, then prioritize BigInt, object semantics, grammar and lazy iteration before additional surface syntax.**


## M0 implementation checkpoint — 2026-11-01

**Status: PARTIAL / NO-GO (M0 gap-closure batch completed; remainder pending G0 remediation).**

- Pinned official CPython 3.15.2 embeddable Windows binary to TEMP without system installation. Archive SHA-256 verified against Python.org: `d012f3aa29cf07436dae8aea1fec0fd195c2612a0b059b1f915ae0afb9ad1f62`.
- Implemented native Rudy vs exact CPython subprocess differential runner with false-PASS defense, crash/signal/assertion detection, output bounds, fail-closed version guard, explicit `mode` and `grammar_rules` linkage, SHA-256 artifact evidence, and honest PASS/FAIL/SKIPPED classification.
- Expanded differential test suite across 131 exact-oracle cases: **100 PASS, 31 FAIL, 0 UNSUPPORTED, 0 TIMEOUT, 0 SKIPPED**.
- Discrepancy triage: **10 P0 blockers, 17 P1 major semantic gaps, 4 P2 diagnostic gaps**.
- Production-level PEG grammar inventory: 278 rules, 686 production alternatives from official v3.15.2 `python.gram` (SHA-256 `36722c947a268326f585c12c1be2b7be62cb8034ad0ccebc85807b41795a30e6`).
- Standard library and builtins inventory: 149 builtins (53 inspectable, 91 non-introspectable with documented limitations); 296 stdlib modules (268 importable, 7,854 public members, 3,309 inspectable signatures, 925 non-introspectable, import side effects safely isolated).
- Framework unit tests: 13 unit tests in `test_framework.py` passing cleanly (0.92s).
- Successfully resolved in native compiler and runtime:
  - Top-level `yield` crash resolved: `SyntaxError: 'yield' outside function` (exit code 65).
  - Function definition parameter ordering resolved: non-default positional following default parameter or following `**kwargs` now yields `SyntaxError: parameter without a default follows parameter with a default`.
  - Strict Python dialect architecture (`--python` and `.py` source file context) rejecting Rudy operators (`??`, `??=`, `?.`, `|>`, `=>`) at compile-time as `SyntaxError` while preserving Rudy `.rdy` execution.
  - Call-site argument ordering diagnostics: positional argument following keyword argument or `**kwargs` unpacking yields canonical compile-time `SyntaxError: positional argument follows keyword argument`.
  - Loop and function boundary control statements: `break`, `continue`, and `return` outside valid blocks now fail with compile-time `SyntaxError`.
- Remaining G0 blockers: arbitrary precision integers (BigInt heap path), booleans as integer subtypes (`True + 1 == 2`), Unicode codepoint indexing and slicing, lazy iterators (`zip`, `enumerate`, `iter`/`next`), and Python 3.15 features (`frozendict`, `sentinel`, `lazy import`).

Next batch after G0 review: M2 arbitrary precision integers (BigInt heap path), boolean integer subtyping, and Unicode codepoint indexing/slicing with direct differential regression proof.

## M3-A direct implementation checkpoint — 2026-11-02

- Native Unicode codepoint len/index/stepped slice and Windows UTF-16 argv to UTF-8 for Python -c implemented.
- Release build exit 0; Python compat unittest 66/66 PASS; pinned CPython 3.15.2 differential 132/153 PASS with 21 FAIL; Modern Expressions PASS.
- 2 P0, 15 P1, 4 P2 failures remain in this fixture suite, and untested grammar/API coverage remains extensive.
- M3-B next: identifiers XID_Start/XID_Continue + NFKC, Unicode escape sequences, casefold, malformed source, and validation of non-ASCII file paths.
- No bridge or simulator used. Full G0 compatibility certificate remains NO-GO.

## M3-B direct implementation checkpoint — 2026-11-02

- Implemented native Unicode XID_Start/XID_Continue, NFKC identifier normalization via existing QuickJS MIT Unicode library, Unicode string escapes, and full Unicode 17.0 casefold.
- Windows Release build exit 0; Python compat unittest 72/72 PASS; CPython 3.15.2 differential 158 PASS / 18 FAIL of 176, zero skips/timeouts; Modern Expressions PASS.
- Known remaining cases: 1 P0 unbound local, 15 P1 data model, grammar, and iteration, 2 P2 diagnostic and exception differences. Full CPython certification G0 NO-GO.
- Follow-on: surrogate representation, f-string escapes, malformed Unicode source errors, Windows non-ASCII file paths, Unicode normalization version parity, plus full native 225-suite regression.
- Next priority: scope UnboundLocalError, lazy iterator builtins, parser grammar and object model. Do not claim complete standard library parity from the small fixture suite.

## M4-A IndentationError diagnostics checkpoint — 2026-11-02

- Native diagnostic category IndentationError implemented; missing block indentation, unexpected indent and unindent are classified separately from generic SyntaxError.
- Release build PASS; Python compatibility unit tests 73/73 PASS; CPython 3.15.2 strict differential **162 PASS / 17 FAIL** of 179 cases. No skips/timeouts.
- 1 P0 remaining: unbound local assignment/reads; 15 P1 missing grammar, data model and iteration; 1 P2 exception AttributeError handling.
- Next priority independently verify scope analysis for UnboundLocalError, then complete lazy iter/next/enumerate/zip and class protocol. Full G0 NO-GO.

## M7-A direct implementation checkpoint — 2026-11-02

- Implemented strict Python predeclared locals with UNBOUND sentinel and correct UnboundLocalError, preserving None and explicit globals. Missing attributes now raise catchable AttributeError in verified native paths.
- Windows Release native build PASS; CPython3.15.2 differential 172/187 PASS (15 FAIL, zero skipped/timeout); 75/75 Python compatibility tests PASS; Modern Expressions PASS.
- 0 P0/P2 failing fixtures in this LIMITED differential set, 15 P1 remain. G0 NO-GO pending broader runtime, JIT, full native test suite and Python 3.15 stdlib coverage.
- Next priority M5 lazy iterator protocols: iter, next, zip, enumerate, map/filter, StopIteration.

## M6/M8 Native repr and set-list checkpoint — 2026-11-02

- Fixed str vs repr dunder method routing for native instances and native set->list conversion, which also restored set comprehension output.
- Pinned CPython 3.15.2 differential **179 PASS / 12 FAIL of 191 cases**; Python compatibility unittest 76/76 PASS; Windows Release build and Modern Expressions PASS.
- 12 remaining test discrepancies are P1: grammar, lazy iterators, identity, class MRO, and Python 3.15 features; wider coverage unverified. Full G0 NO-GO.
- Next relevant milestones M5 lazy iterables, iter/next, enumerate/zip and M8 MRO; no worktree or push.

## M6-B native object identity checkpoint — 2026-11-02

- Implemented native OP_IS/OP_IS_NOT distinct from equality for object references and singleton values. Chained identity comparisons verified against CPython 3.15.2.
- Windows Release build PASS, CPython native differential **184 PASS / 11 FAIL** of 195, Python compatibility unittest 77/77 PASS, Modern Expressions PASS.
- Exact CPython allocation identity for unboxed numeric values is still unsupported and not certified, despite the current mutable-object identity fixtures passing.
- Remaining 11 P1 gaps in current manifest center on grammar, iterators, class MRO and Python 3.15 delta. Full G0 NO-GO.

## M5-A native lazy iterators checkpoint — 2026-11-02

- Added GC-marked ObjIterator with lazy collection/enumerate/zip modes; corrected iter/next/StopIteration/default/Unicode and partial generator support.
- Native CPython3.15.2 differential **204 PASS / 7 FAIL of 211**, 16 new edge fixtures all PASS; Python compat unittest 78/78 PASS; Windows Release build and Modern Expressions PASS.
- Strict limitation: existing compiler for/yield-from uses indexed len/getitem, so OP_ITER temporarily materializes an iterator into a list for finite loop compatibility. M5-B streaming compiler needed for truly lazy for-loops and infinite streams.
- Next: M5-B streaming loop iterator lowering; M5-C lazy map/filter and user iterator protocol; M4 multi-param lambda/type-alias; M8 class MRO; M9 3.15 changes. Full gate G0 NO-GO.

## M4/M5 direct implementation checkpoint — 2026-11-02

- Native lambda default literals, default ordering, lazy map/filter iterator kinds and callback-on-next integration implemented; 79 Python compatibility unit tests PASS.
- Strict CPython 3.15.2 native differential **215 PASS / 5 FAIL of 220**. Native Release build, Modern Expressions PASS.
- 5 open fixture mismatches: type alias, class MRO and three Python 3.15 changes (frozendict/sentinel/lazy import). G0 NO-GO: significant grammar and 296 stdlib modules not certified.
- Remaining follow-up: Python 3.15 new features, streaming for-loop bytecode, multi-source map and iterator/callback GC stress.

## M8 native MRO/tuple checkpoint — 2026-11-02

- Native __mro__ property returns class resolution tuple; general tuple slicing with signed stride implemented.
- Windows Release build PASS, 80/80 compatibility unittests PASS, CPython 3.15.2 differential 219 PASS / 4 FAIL of 223; 3 new edge fixtures PASS.
- CPython 3.15 feature syntax and builtins still pending; full conformance remains G0 NO-GO.

## M9 sentinel/frozendict direct checkpoint — 2026-11-02

- Implemented native named sentinel identity and basic frozen mapping protocol (constructor, type, lookup, repr and immutability), including VM optimized assignment exception crash remediation.
- Native CPython 3.15.2 differential **227 PASS / 2 FAIL of 229**, 6 new cases PASS; 81/81 compatibility unittests PASS; Windows Release build PASS.
- Remaining 2 known fixture mismatches: PEP 695 type aliases and lazy import syntax. Full Python 3.15.2 compatibility G0 NO-GO, broad grammar/API and full native regression not certified.
