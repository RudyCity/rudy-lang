# Security Policy

RudyLang is a single-binary language runtime (interpreter, JIT, AI
serving) written from scratch in ANSI C11. This document describes how to
report vulnerabilities, what the project guarantees about its own attack
surface, and how release artifacts are protected.

---

## 1. Supported versions and tiers

Security fixes follow the support tiers defined in
[`SUPPORT.md`](SUPPORT.md):

| Tier | Surface | Security posture |
|---|---|---|
| **T1 — Core** | compiler, VM, JIT, GC, stdlib, tooling (LSP/DAP) | Full support. All severities fixed on the current `master` and patched release branches. |
| **T2 — AI flagship** | `rudy serve`, `.rmdl`/GGUF loaders, training paths | Full support for remotely reachable issues (HTTP/SSE parsing, model loading). Local-only issues fixed best-effort within the normal cadence. |
| **T3 — Best-effort** | web framework, polyglot bridges, extra DB drivers | Fixes only; no proactive hardening unless remotely exploitable through `rudy serve`. |

Only the latest minor release line receives security patches. There are
no LTS branches yet (see `GRAND_PLAN.md` P4-4 for the release-engineering
roadmap).

## 2. Reporting a vulnerability

**Please do not open a public issue for security reports.**

Use one of these private channels, in order of preference:

1. **GitHub private vulnerability reporting** — open the repository on
   GitHub → *Security* tab → *Report a vulnerability*. This keeps the
   report, discussion and fix coordinated privately and credits you on
   publication (unless you prefer otherwise).
2. **Direct contact** — Rudy Hermawan
   <82188919+RudyCity@users.noreply.github.com> with the subject prefix
   `[security]`.

Please include: affected version (`rudy --version` or the commit hash),
a minimal reproducer (script, model file, or HTTP payload), the observed
behavior, and the expected behavior. For memory-safety reports an ASan
build reproducer (`-fsanitize=address`) shortens triage considerably —
the project already keeps the 221-suite ASan-clean, so a sanitizer trace
is usually sufficient.

## 3. Response targets

| Stage | Target |
|---|---|
| Acknowledgement | **48 hours** |
| Triage (severity + affected tiers) | **7 days** |
| Fix or documented mitigation for remotely exploitable T1/T2 issues | **30 days** |
| Coordinated public disclosure | by mutual agreement, default **90 days** |

Severity follows the CVSS spirit: remotely exploitable code execution or
sandbox escape through `rudy serve` or model loading is Critical;
memory-safety issues reachable only by running a hostile *script* are
High (running a script is already "executing code", but crashes/heap
corruption are still bugs worth fixing); parse errors that merely abort
are Low.

## 4. What is trusted, by design

Understanding these boundaries avoids false alarms:

- **Running a `.rdy` script is code execution.** The VM has no memory
  isolation between bytecode and the runtime (see `fuzz/README.md`).
  Feeding hostile bytecode to the VM is not a vulnerability report; it
  is the documented execution model. The fuzzer therefore exercises the
  *compiler* only.
- **`.rmdl` model files are data, never code.** See §6 — the loader
  validates, bounds-checks, and only ever *reads* payload bytes.
- **Native modules and the CPython/QuickJS bridges are trusted
  extensions.** They run with the full privileges of the host process.

## 5. JIT W^X guarantee

The trace JIT (`src/runtime/jit.c`) never leaves writable memory
executable:

1. Machine code is synthesized into a page allocated **read+write**.
2. After the bytes are final, the page is narrowed to
   **read+execute** — `VirtualProtect(..., PAGE_EXECUTE_READ, ...)`
   on Windows, `mprotect(..., PROT_READ | PROT_EXEC)` on POSIX — and
   is page-tracked from then on.
3. Trace recording never allocates and never triggers GC; freed
   functions drop their traces (`freeObject` hook).
4. The whole JIT is behind a kill-switch: `--no-jit` / `-X no-jit`
   disables synthesis entirely, and `RUDY_JIT_DEBUG=1` dumps trace
   diagnostics.

Any change that reintroduces a writable+executable page in the JIT is a
security regression and blocks release.

## 6. Model loader threat model (`.rmdl`)

`.rmdl` files are untrusted input. The loader (`src/ai/ai_model_format.c`,
mmap variant `src/ai/ai_rmdl_mmap.c`) treats every byte of the file as
**data**:

- **Magic and version are validated** — a file without the `RMDL` magic
  or claiming a future format version is refused with a diagnostic
  before any section is read.
- **Section reads are bounded** — metadata, graph, vocabulary and
  weights reads never go past the file or the allocated buffers;
  truncated or oversized-declared sections are either refused with a
  diagnostic or interpreted as (empty) data — never an over-read.
- **No execution path exists from payload bytes**: the loader takes no
  function pointers, never maps model memory executable (the mmap
  window is read-only), and never feeds model bytes to the JIT.
- **Tensors are typed, quantization blocks are fixed-size structs**
  (`RmdlBlockQ4_0`, `RmdlBlockQ1_58_0`, ...), so payload content can
  only ever influence *numeric values*, not control flow.

This contract is pinned by `tests/test_suite_rmdl_noexec.c`: hostile
models (bad magic, future version, truncated header, oversized section
lengths, machine-code-pattern payloads) must be rejected or interpreted
as inert data — never crash, never execute. The same surface is covered
by `fuzz/leak_driver_rmdl.c` (leak/UAF harness).

Roadmap: a byte-level libFuzzer target for the section parser once the
loader gains a pure "buffer in, model out" seam (it currently reads
directly from `FILE*`/mmap).

## 7. Fuzzing cadence and triage

| Target | Cadence | Where |
|---|---|---|
| Differential parity vs CPython (P1-5) | **nightly** (`fuzz.yml`, 18:30 UTC) with parity-baseline regression gate | `.github/workflows/fuzz.yml` |
| Compiler libFuzzer target (`fuzz/compile_fuzzer.c`) | **nightly** structural campaign | `.github/workflows/fuzz.yml` |
| Leak drivers (VM / CLI / `.rmdl`) under LSan | on-demand + release gates | `fuzz/leak_driver*.c` |
| Differential parity (int/string/dict subset, Windows) | per-change gate | `tools/dev/fuzz_parity_p36.py` |

Findings are triaged weekly. Failing twins and crashers are uploaded as
workflow artifacts (30-day retention); anything reproducible becomes a
KNOWN-ISSUES entry or a direct fix with a regression test.

## 8. Verifying release artifacts

Every release ships a `SHA256SUMS.txt` covering all artifacts
(hash-first signing — the tooling-light option chosen for P4-3; a
minisign/signify-style detached signature is the planned follow-up and
will be announced in the CHANGELOG when it lands).

```sh
# verify a downloaded artifact
sha256sum -c SHA256SUMS.txt          # from the directory containing the files
```

`SHA256SUMS.txt` itself is generated inside the release workflow from the
uploaded artifacts (`.github/workflows/release.yml`), so its contents can
be cross-checked against the GitHub release asset listing.

## 9. Runtime hardening switches

- `--no-jit` / `-X no-jit` — disable trace JIT synthesis (§5).
- `rudy doctor` — environment and subsystem sanity checks.
- The reference build keeps `assert()` live in `rudy_test` builds
  (`NDEBUG` is forbidden there) so internal invariants fail loudly.
