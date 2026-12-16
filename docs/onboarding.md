# Maintainer Onboarding — From Zero to First Merge

This is the operational path for new maintainers and area leads. It
complements, and deliberately leans on, the two assets that already make
this project unusually easy to adopt: [`AGENTS.md`](../AGENTS.md) (the
engineering handbook) and the **14 built-in agent skills** (`rudy skills`).
Charter and merge rights live in [`../MAINTAINERS.md`](../MAINTAINERS.md).

---

## Day 0 — build and verify

Prerequisites: a C11 toolchain (MSVC, gcc, or clang), CMake, and — for the
optional CUDA paths — a CUDA toolkit. There are **no external
dependencies**; that is a project invariant, not an accident.

```bash
cmake -B build -DRUDY_WERROR=ON
cmake --build build --config Release
./build/Release/rudy.exe examples/01_hello.rdy
./build/Release/rudy_test          # must print: ALL N TEST SUITES PASSED
```

Notes that save an hour:

- `RUDY_WERROR=ON` is the default review posture: warnings are defects.
- `build/` is the source of truth for binaries. Some dev boxes keep a
  root-level `rudy.exe` copy for convenience — after a build, refresh it
  from `build/Release/` or you will test a stale binary.
- The suite count only ever grows. Compare `N` against the count recorded
  in [`../CHANGELOG.md`](../CHANGELOG.md); a drop is a release blocker.

### Host pitfall: mandatory integrity labels on Windows (observed 2026-12-16)

Windows mandatory integrity control can silently break every write a Rudy
script performs. On one host, the repository root directory carried an
explicit **Low Mandatory Level** label (`S-1-16-4096`) — not applied by any
script in the repo, most likely stamped by an external sandbox/download tool
after checkout. Everything created under that label inherited Low IL
(`(I)(OI)(CI)(NW)`), including every `rudy.exe` and `rudy_test.exe` produced
by the local MSVC build.

Symptoms on a consumer project (verified against a real Cika research app):

- Process runs at Low integrity because its executable image is Low-labeled.
- Every file **write** / directory creation from inside the process fails
  with `[Errno 13] Permission denied` against normal Medium-IL files; reads
  keep working. Inside the `py.exec()` CPython bridge this surfaces as
  `Python exec() execution failed: [Errno 13] ...`, with no ACL, lock or
  antivirus fault at the OS level.
- The token really carries integrity SID `S-1-16-4096` (verifiable with
  `GetTokenInformation(TokenIntegrityLevel)` from inside the process).

Diagnostics that pinpoint it in minutes:

1. `icacls <path-to>\rudy.exe | findstr Mandatory` — a line reading
   `Mandatory Label\Low Mandatory Level` is the smoking gun (a healthy
   install has no Mandatory line, which means Medium).
2. Copy the same `rudy.exe` to a normal user-writable directory, re-label it
   Medium (`icacls <copy> /setintegritylevel M`), and rerun the failing
   script. If it now passes, the label — not the build — is the cause.

Repair notes from this incident (all verified live):

- A Medium-IL process **can** re-label an *explicitly*-labeled directory
  (`icacls <root> /setintegritylevel M` worked on the repo root), but
  **cannot** re-label objects whose label was *inherited* at creation time
  (`/setintegritylevel`, `/reset`, and direct SACL writes all fail with
  access denied; changing a SACL needs `SeSecurityPrivilege`, unavailable
  without elevation). Stale inherited copies are also not refreshed by
  `/reset` after the parent label changes.
- Fix at the source: clear the label on the checkout root, then build in a
  **fresh** build directory — new directories/files inherit the corrected
  parent label. Pre-existing Low-labeled files (old build outputs, stray
  artifacts) cannot be relabeled without elevation; delete-and-regenerate
  them or leave them read-only.
- Prefer the installed Medium-IL `rudy` for consumer-project runs; keep the
  locally built binary for gate sweeps in a clean build dir.
- Post-fix verification (2026-12-16): the fresh `bui-msvc-med` build ran the
  complete `rudy_test` suite — **238/238 suites passed (100% OK)** in
  973.61 s on the host, and the consumer project's evidence chain (21/21)
  plus its runbook/self-checks all pass through the Medium-IL binary. The
  same suite run against the old Low-IL image fails at the first script
  write into a Medium-IL directory, confirming the label as the sole fault.

This label is not stamped by any build script in this repository; treat a
Low-labeled fresh checkout as external tampering/misconfiguration of the
host environment and fix the directory label before trusting any run from
that tree.

## The gate inventory (what CI runs — run it locally before every PR)

| Gate | Command | Expectation |
|---|---|---|
| Test suite | `./build/Release/rudy_test` | ALL N TEST SUITES PASSED, N ≥ CHANGELOG count |
| Differential fuzz parity | `python tools/dev/fuzz_parity_p36.py` | 100% parity vs CPython |
| Format round-trip | `rudy format f.rdy` twice, then run the output | Second pass identical; formatted file still executes |
| LSP selftest | see [lsp.md](lsp.md) | all checks pass |
| DAP selftest | see [debugger.md](debugger.md) | all checks pass |
| Repro scripts | `benchmarks/repro_*.rdy` | every script exits 0 |

Two traps that have bitten every maintainer at least once:

- **Fuzz harness arguments are counts, not seed lists.** The standard
  campaign is `python tools/dev/fuzz_parity_p36.py` with **no arguments**.
  Passing numbers on the argv means "use N seeds × M programs per seed" —
  a careless big pair can queue millions of programs.
- **A `timeout` on your side does not mean the process died.** Long builds
  and fuzz runs outlive interactive shells; check before re-launching, or
  you will race yourself (MSBuild file locks, duplicated work).

## Week 1 — the handbook and the skills

Read [`../AGENTS.md`](../AGENTS.md) end to end; it is short on purpose.
Then skim all fourteen skills — you do not memorize them, you learn what
*exists* so you can load the right one later:

```bash
rudy skills          # list all 14
rudy skill internals # deep-dive: compiler & VM internals
```

Skills most relevant per charter area:

- **stdlib lead:** `rudy-stdlib` (API reference), `rudy-syntax-fundamentals`,
  `rudy-testing-and-benchmarking`, `rudy-perf-engineering`.
- **tooling lead:** `rudy-tooling`, `rudy-testing-and-benchmarking`,
  `rudy-internals` (tooling talks to bytecode/format contracts).

The house C rules (enforced in review, verified by the suite): C11 only,
all heap allocations through `reallocate()` / the `ALLOCATE` macros, GC
anchoring with `push(...)/pop()` around any store of a fresh `Obj*`,
two-space indentation, `camelCase` functions, `PascalCase` types. When in
doubt, the five-dimension sweep in [`../CONTRIBUTING.md`](../CONTRIBUTING.md)
("The 5-dim sweep") tells you what to check before pushing.

## Week 2 — first change

1. Pick an item from [`../GOOD_FIRST_ISSUES.md`](../GOOD_FIRST_ISSUES.md)
   and claim it (`claiming GFI-NN`).
2. Branch, implement, add the test the item's *definition of done* names.
3. Run the full gate inventory above.
4. Commit with a conventional message (`feat:`, `fix:`, `docs:`, `test:`,
   `refactor:`, `perf:`) — the body explains **why**, the diff already
   shows the **what**. The release pipeline derives versions and the
   changelog from these messages ([`versioning.md`](versioning.md)).
5. Add one bullet for user-visible changes under `## [Unreleased]` in
   [`../CHANGELOG.md`](../CHANGELOG.md) (`### Added` / `### Changed` /
   `### Fixed`).
6. Open the PR with the template checklist filled honestly.

Your first PR will be reviewed by the owning area lead
([`../MAINTAINERS.md`](../MAINTAINERS.md) §2). While it is in review,
**shadow-review one other PR** in the same area — reviewing is half of the
job and the fastest way to learn the invariants.

## When you need an RFC

Stop and write an RFC (process: [`../rfcs/README.md`](../rfcs/README.md))
if your change touches any of:

- language **semantics** (what a program *means*),
- **syntax** (grammar, lexer, parser),
- the **stdlib API surface** (signatures, new builtins/methods),
- a **file format** (`.rmdl`, bytecode) — these additionally require the
  "doc wins" reconciliation in `docs/`.

Breaking a T1/T2 compatibility promise needs an RFC **and** a MAJOR bump.
If CI is green but you are unsure whether something is semantic, ask in
the PR before merging — that question is always cheaper than a revert.

## Graduating to area lead

- Three merged PRs in one charter area (any size, quality-gated).
- At least one shadow review whose feedback the author accepted.
- Nomination by the lead maintainer; you confirm the charter in
  [`../MAINTAINERS.md`](../MAINTAINERS.md) §2 (paths, powers, escalation).

## Getting help and escalating

- Build/test questions → open a discussion or a draft PR; a broken CI log
  attached to a draft PR is a perfectly good question.
- Security → [../SECURITY.md](../SECURITY.md) private channel only.
- What is supported at which tier → [../SUPPORT.md](../SUPPORT.md).

## See also

- [`../MAINTAINERS.md`](../MAINTAINERS.md) — charter, merge rights, labels
- [`../GOOD_FIRST_ISSUES.md`](../GOOD_FIRST_ISSUES.md) — the entry queue
- [`../AGENTS.md`](../AGENTS.md) — engineering rules and skill index
- [`docs/versioning.md`](versioning.md) — release pipeline and tier contract
- [`docs/build.md`](build.md) — `rudy build` bundler (runtime, not CMake)
- [`docs/coverage.md`](coverage.md) — coverage gates behind CI
