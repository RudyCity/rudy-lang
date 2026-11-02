# Rudy Lang CPython 3.15.2 — M12 Expanded Native Certification (2026-11-02)

## Scope and current revision
- Workspace `G:\project\rudy-lang`, branch `master`.
- M10 / M11 / M12 scoped changes committed: `157d525`, `8bce8aa`, `e70bf7f`.
- Test evidence is generated from native `build/Release/rudy.exe` against a pinned official CPython 3.15.2 binary. No Python execution bridge was accepted as a passing result.

## Verified regression evidence
- CPython 3.15.2 differential: **280 PASS / 0 FAIL / 0 UNSUPPORTED / 0 SKIPPED / 0 TIMEOUT / 0 BRIDGED**. Extended 27 M10/M11 edge cases were added to the existing 253-case manifest. Proof: `docs/audits/python-compat-m12-expanded-independent-native-check.json`.
- Python compatibility unittest: **86/86 PASS**. M12 includes 14 case matrix for bare-star lambda keyword-only semantics and f-string debug syntax.
- Rudy `.rdy` Modern Expressions regression: `MODERN_EXPRESSIONS_TEST_PASS`.
- Native C test runner Release build: PASS.
- Native suites 1–50: 50/50 PASS, 51–100: 50/50 PASS, 101–150: 50/50 PASS, 151–200: 50/50 PASS.
- Native suite range 201–223: **22 suites produced PASSED markers**; 223rd was still running a heavy native inference model when the connector command timed out; no completion or success is claimed for suite 223. The process was subsequently confirmed not running.
- Focused native filters `Python` (6), `Gc` (4), `Generator` (1), `Exceptions` (1), `Language` (4), `Syntax` (3), `Jit` (5) all returned success; they overlap the enumerated native suites.
- Expanded **independent** adversarial suite: **13 PASS / 3 FAIL** of 16, evidence `docs/audits/python-compat-expanded-smoke-20261102.json`.

## Three verified incompatibilities and why they remain separate
1. **Surrogate codepoints**. Python allows `'\\ud800'` and represents it internally; Rudy's UTF-8 scalar-only representation rejects it. Correct solution needs explicit surrogate representation (e.g., WTF-8 with carefully defined length/index/repr/encode semantics) and fuzzing; simply allowing invalid UTF-8 bytes could violate security assumptions.
2. **Identity of separately created numeric objects**. Rudy unboxes numeric values, so `int('999') is int('999')` compares value rather than CPython object identity. A boxed numeric allocation strategy with GC/JIT/FFI accounting is required; changing `is` to arbitrary false would break identity aliases.
3. **ExceptionGroup and `except*`**. Requires native exception-group aggregation/splitting, syntax lowering, subgroup semantics, exception propagation and nesting across generator frames. A superficial SyntaxError bypass is not acceptable.

## Additional certification still required
- Full 232-suite native run (particularly model-heavy suites 223–232) is incomplete.
- Large independent syntax, runtime, stdlib and Unicode corpora beyond 280 differential cases; full import/module/package E2E applications.
- GC stress, ASAN/UBSAN on supported host, JIT and Windows/Linux parity after the new ObjFunction field changes.
- Native AI/LFM3 changes are concurrent and were not staged or committed by these Python compatibility commits.

**Gate decision: G0 NO-GO.** A complete CPython 3.15.2 compatibility claim is not supported by the current evidence.
