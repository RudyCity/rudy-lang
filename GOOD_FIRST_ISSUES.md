# Good First Issues — The Standing Queue

This is the **standing entry queue** for new contributors: ten items, kept
roughly at ten, refreshed by the maintainers
([`MAINTAINERS.md`](MAINTAINERS.md) §5). Each item is scoped to be
landable by someone who has *just* finished [Day 0 of
onboarding](docs/onboarding.md) and is quality-gated by exactly the same
CI as any other PR — no rubber stamps.

**How to claim:** comment `claiming GFI-NN` on the issue if one exists,
otherwise open one titled `GFI-NN: <short title>` — that issue becomes
the tracking surface. One open claim per person; claims without a
linked PR go stale after 14 days and return to the pool. Sizes:
`S` ≤ 1 day, `M` a few days, `L` a week+ (GFI items are S or M by design).

**Hard rule:** security problems never travel through this queue — use
[`SECURITY.md`](SECURITY.md).

---

### GFI-01 — Fix: string literals eat one space before `/*` (area:frontend, tier:T1, size:S)

- **Repro:** a one-line script `print(len("a /* b"))` prints `6`; Python
  prints `7`. The sequence *slash-space-star* inside a string literal
  consumes one space. Verified across both quote styles on a pre-7.257
  binary — pre-existing, documented during the Task 40 block-comment work.
- **Files:** the string-scanning path of `src/frontend/lexer.c`.
- **Definition of done:** `len` exact for `/`, `/*`, `/ *` in strings;
  block comments (`/* */`, Task 40) still lex and nest correctly; add
  string-literal cases to the repro script pattern in `benchmarks/`.
- **Guard rails:** full suite green; differential fuzz parity 100%
  (`python tools/dev/fuzz_parity_p36.py`, no arguments); format
  round-trip still re-executes.

### GFI-02 — Editor grammar: teach the VS Code extension post-7.256.1 syntax (area:editor, tier:T3, size:S)

- **Problem:** the shipped grammar (`editors/vscode/syntaxes/rudy.tmLanguage.json`,
  VSIX 7.256.1) predates three language features:
  nesting `/* */` block comments (Task 40), `=>` fat-arrow lambdas
  (Task 42), and `rudy --check` type-check mode (Task 43).
- **Files:** `editors/vscode/syntaxes/rudy.tmLanguage.json`,
  `editors/vscode/package.json` (add a `--check` task), snippets refresh.
- **Definition of done:** block comments highlight across lines and nest;
  `=>` lambdas highlight as functions; a `rudy --check` build task exists;
  VSIX rebuilds via `tools/dev/make_vsix.py`.
- **Guard rails:** extension loads in VS Code/OSS builds; no C changes —
  suite still green.

### GFI-03 — Release: minisign signing for artifacts (area:release, tier:T2, size:M)

- **Problem:** releases self-verify with SHA256SUMS today (P4-3,
  hash-first). The documented follow-up — a detached minisign signature
  over the manifest — is still open by design.
- **Files:** `.github/workflows/release.yml`, a short section in
  [`docs/versioning.md`](docs/versioning.md) and [`SECURITY.md`](SECURITY.md).
- **Definition of done:** release workflow signs `SHA256SUMS` with a
  minisign secret from repo secrets and publishes `.minisig`; the
  verification command is documented hash-first (verify hashes, then
  signature); dry-runnable on a fork.
- **Guard rails:** YAML parses; release job still passes without secrets
  set (skip-with-warning, never fail-open silently).

### GFI-04 — Fuzzing: HTTP request-parser fuzz target behind a pure parse seam (area:tooling, tier:T3, size:M)

- **Problem:** P4-3 roadmapped an HTTP fuzz target; the parser inside the
  socket-bound server needs a **pure parse seam** (bytes-in → struct-out,
  no sockets) first. Design constraint from Task 38: do not refactor the
  T3 subsystem for its own sake — carve the seam minimally.
- **Files:** the HTTP server source in `src/web/` (expose/reuse the parse
  function), a new target in `fuzz/` following `compile_fuzzer`, and a
  job in `.github/workflows/fuzz.yml` mirroring the libFuzzer pattern.
- **Definition of done:** nightly libFuzzer job runs the target for a
  bounded time; any crash produces a minimized repro file artifact.
- **Guard rails:** the server keeps working without the seam (compile
  gated, not behavior-gated); suite green.

### GFI-05 — CI: bootstrap the coverage floor and flip it to blocking (area:release, tier:T1, size:S)

- **Problem:** the tier-scoped coverage gate (P4-4) reads
  `COVERAGE_FLOOR` but ships unset — advisory forever. An advisory gate
  nobody ratchets is decoration.
- **Files:** `.github/workflows/ci.yml` (set the initial floor from the
  current measured value), [`docs/versioning.md`](docs/versioning.md)
  (ratchet policy: two consecutive green MINOR cycles before blocking).
- **Definition of done:** floor set to a *measured* number (not a wish);
  the gate step's pass/fail behavior documented; the flip-to-blocking
  criteria written down.
- **Guard rails:** a floor set too high must fail visibly in CI, not
  silently pass — test both branches in a fork run.

### GFI-06 — CI: macOS node exercising JIT W^X (MAP_JIT) paths (area:release, tier:T1, size:M)

- **Problem:** risk R4 (W^X JIT vs macOS hardened runtime) is handled
  pattern-wise in `jit.c`'s POSIX branch but never exercised on a macOS
  runner; the mitigation has a documented CI gap.
- **Files:** `.github/workflows/ci.yml` (a macOS job that builds and runs
  the suite **with JIT enabled**, plus a `--no-jit` contrast run),
  [`docs/jit.md`](docs/jit.md) (one paragraph on the MAP_JIT path).
- **Definition of done:** scheduled (not per-push, to respect runner
  quotas) macOS job green, or failing with a clearly attributed cause and
  a follow-up issue.
- **Guard rails:** does not gate per-PR CI initially — advisory job first,
  mirroring the P4-4 ratchet philosophy.

### GFI-07 — Stdlib: build the Python-parity matrix for `str`/`list`/`dict` (area:stdlib, tier:T1, size:M)

- **Problem:** parity is promised, but there is no single view of *which*
  Python methods exist in Rudy and which are missing. Contributors keep
  having to grep `src/stdlib/`.
- **Files:** a parity table appended to [`docs/stdlib.md`](docs/stdlib.md)
  (method × status: implemented / partial / missing, with the C symbol
  name); audit source of truth is `src/stdlib/builtin_methods_str.c` and
  friends.
- **Definition of done:** table covers the CPython `str` method set
  (and the commonly used `list`/`dict` ones), each row verifiable with a
  one-line Rudy script; at least two "missing, trivial" rows promoted to
  *implemented* with tests as part of this item.
- **Guard rails:** suite green; differential fuzz parity 100%; new
  methods documented in the same PR (docs rule: doc wins).

### GFI-08 — Stdlib: harden `sorted(key=)` with adversarial regression tests (area:stdlib, tier:T1, size:S)

- **Problem:** Task 45 landed stable merge sort with `key=`, GC-anchored
  keys and a mutation guard (`ValueError`). The behavior is right; the
  regression surface is thin for a feature this subtle.
- **Files:** extend `tests/sort_key_regression.rdy` (or a sibling script).
- **Definition of done:** covers at least: stability with equal keys;
  key raising mid-decorate; list mutation *after* the guard window;
  key returning mixed numeric types; `sorted()` over a list of tuples
  with `key=`; large-N (≥10k) stability smoke.
- **Guard rails:** suite green; no VM/runtime source changes expected —
  if you find yourself editing C, split that into a separate PR first.

### GFI-09 — Docs: index the examples directory (area:docs, tier:T3, size:S)

- **Problem:** `examples/` has grown past 140 scripts while
  [`AGENTS.md`](AGENTS.md) lists only highlights; nobody can discover
  what is demonstrated where.
- **Files:** new `examples/README.md` (table: file → one-line topic →
  subsystem tags), a pointer added to [`docs/README.md`](docs/README.md).
- **Definition of done:** every `examples/*.rdy` appears exactly once;
  the table was generated and then human-curated (spot-check 10 entries
  actually run: `rudy examples/<file>` exits 0).
- **Guard rails:** docs-only PR; no source changes.

### GFI-10 — Tooling: LSP hover signatures for stdlib builtins (area:tooling, tier:T2, size:M)

- **Problem:** the LSP (P3-3) answers completion/diagnostics; hovering a
  builtin call shows nothing. The data to render already exists in the
  stdlib documentation pipeline.
- **Files:** the LSP server in `src/tooling/` (hover handler), the
  selftest in the LSP selftest suite, a paragraph in
  [`docs/lsp.md`](docs/lsp.md).
- **Definition of done:** hovering `sorted`, `len`, `print` (and method
  calls on annotated receivers, best-effort) shows the signature and
  one-line summary; selftest covers 5+ builtins; protocol behavior
  unchanged when nothing is found (return null, never crash).
- **Guard rails:** LSP selftest green; suite green; keep the hover
  source data-driven (a table), not hardcoded per-name `if` chains.

---

## Maintaining this queue

- Items leave the queue by being **landed** (strike the section, link the
  PR, keep the history) or being **retired** (superseded/unfixable-as-
  scoped) — via ordinary PRs so the reasoning is reviewable.
- New items enter with the same shape: repro/problem, files, definition
  of done, guard rails, area+tier+size. An item that cannot state its
  *definition of done* is not ready to be a GFI.
- Maintainers keep the queue at ~10: when it drops below 8, triage the
  `help wanted` backlog for a candidate; when an area is unrepresented
  for two cycles, prefer a new item from that area.
