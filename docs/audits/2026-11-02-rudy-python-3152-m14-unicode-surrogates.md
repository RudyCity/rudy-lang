# Rudy Lang CPython 3.15.2 — M14 Escaped Unicode Surrogate Compatibility (2026-11-02)

## Native remediation

- Strict Python string escape parsing accepts the isolated Unicode surrogate codepoints U+D800..U+DFFF in explicit `\\uXXXX` and `\\UXXXXXXXX` literals, represented internally as a controlled WTF-8 three-byte sequence.
- Strict physical source lexing and the existing `bytes.decode('utf-8')` validator continue to reject malformed/illegal UTF-8 input. The representation is not a general weakening of the external bytes decoder.
- `rudyUtf8Span` recognizes the controlled WTF-8 sequence as one codepoint, so string length, indexing, and slicing preserve CPython semantics for isolated surrogates.
- String `repr()` renders each surrogate as an ASCII `\\uXXXX` escape; invalid UTF-8 is never emitted from the repr path.

## Verified

- Windows native Release Rudy and rudy_test builds: PASS.
- CPython 3.15.2 **318/318 differential PASS**, 0 FAIL, unsupported, skipped, timeout, or bridged. Evidence `docs/audits/python-compat-m14-direct-check.json`.
- Python compatibility unittest **88/88 PASS**, including **12 M14 Unicode parity probes** for high/low surrogates, indexing, slicing, concatenation, comparison, hashing and supplementary non-surrogate codepoints.
- Independent 16-case adversarial smoke pinned to CPython 3.15.2: **15 PASS / 1 FAIL**. Only `ExceptionGroup/except*` fails. Evidence `docs/audits/python-compat-m14-independent-cpython3152.json`.
- Rudy Modern Expressions `.rdy` test: PASS.
- Native Python filter 6/6 PASS; GC filter 4/4 PASS.

## Known limitations

- CPython's PEP 383 surrogateescape codec, surrogatepass codec options, all UTF-16 conversions, OS path semantics, and arbitrary Python string marshaling are not fully certified. This implements explicitly escaped surrogates, not comprehensive Unicode string-object parity.
- The full native 232-suite gate, GC stress, sanitizer, Linux/JIT cross-platform tests and broader Unicode fuzzing remain pending.
- `ExceptionGroup` and full PEP 654 `except*` semantics are still a blocker. G0 for full Python compatibility remains **NO-GO**.
