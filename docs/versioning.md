# Versioning & Release Policy

RudyLang follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
with a compatibility contract scoped by the published support tiers
([SUPPORT.md](../SUPPORT.md)). This document is the authoritative version
policy; the pages that summarize it ([docs/showcase.md](showcase.md),
[AGENTS.md](../AGENTS.md) §0.1) defer to it.

> P4-4 (release engineering) · Last revised: 2026-10-27 · Maintainer:
> Rudy Hermawan

## 1. Version scheme

Every release is `MAJOR.MINOR.PATCH` (`v7.256.1` style tags):

- **MAJOR** — breaking changes to any T1 or T2 compatibility surface
  (see §3). Requires an RFC per the [P4-1 process](../rfcs/README.md).
- **MINOR** — new backwards-compatible features for T1/T2 (new stdlib
  functions, new opcodes behind additive encoding, new serving endpoints,
  new tensor APIs, CLI subcommands).
- **PATCH** — backwards-compatible bug fixes, performance work, docs,
  and tooling fixes that change no observable T1/T2 semantics.

The **single source of truth** for the current version is the
`RUDY_VERSION` macro in [`include/rudy/common.h`](../include/rudy/common.h).
`rudy --version`, `sys.version`, and the HTTP `User-Agent` all read from
it. The README "Key Features of Rudy vX.Y.Z" banner, the CHANGELOG top
entry, and the `version-bump` workflow all derive from it — never edit
those copies by hand; `tools/sync-version.sh` (POSIX) /
`tools/sync-version.ps1` (Windows) reconcile them and
`rudy_version_check` verifies the result.

## 2. Version selection (conventional commits → semver)

Version selection is **computed, not chosen by hand**. Every commit on
`master` follows the Conventional Commits grammar (see AGENTS.md §2 for
the prefix list). The `version-bump` workflow runs
`git cliff --bumped-version` over the commits since the last tag:

| Commits since last tag contain | Suggested bump | Example |
|---|---|---|
| only `fix:` (and docs/chore/test) | PATCH | `v7.256.1 → v7.256.2` |
| at least one `feat:` | MINOR | `v7.256.1 → v7.257.0` |
| a `BREAKING CHANGE:` footer (or `!:`) | MAJOR | `v7.256.1 → v8.0.0` |

The workflow opens/updates an auto-bump PR (RUDY_VERSION + README banner
+ regenerated CHANGELOG section). A human merges it, then pushes the tag.
The cadence: the workflow runs **weekly (Mondays 09:00 UTC) and on every
push to `master`**, so drift never accumulates and a release can be cut
at any time with zero changelog preparation.

A MAJOR suggestion is a signal to stop and check §3 — if the breaking
change is T3-only, downgrade the merge to a MINOR (fix the commit
history or add the footer only to the T1/T2-affecting merge).

## 3. Compatibility contract per tier

The tiers from [SUPPORT.md](../SUPPORT.md) define *which* changes are
breaking and for whom:

| Tier | Compatibility surface | Breaking change requires |
|---|---|---|
| **T1 Core** (frontend, VM, GC, JIT, SIMD, language stdlib, CLI core incl. `rudy pkg`) | language semantics, syntax, bytecode format, observable stdlib behavior, GC/JIT observable contracts, CLI exit/output contracts | **RFC + MAJOR bump** (semantics/syntax/format) — additive APIs may ship in a MINOR |
| **T2 AI flagship** (`torch`/`nn`/autograd, CUDA paths, `.rmdl`/GGUF, `rudy serve`) | tensor semantics, quantization dtypes, `.rmdl`/GGUF format layout, serving API surface (OpenAI-compatible endpoints, SSE framing) | **RFC + MAJOR bump** for semantics/format/API; additive endpoints/dtypes in a MINOR |
| **T3 Best-effort** (web frameworks, React/polyglot bridges, Workers, DB/ORM edges, mobile, WASM) | none guaranteed | internal breaking changes land with T3 temporarily lagging; **T3 does not gate releases** |

Rules that hold at every tier:

- **Format changes are RFC territory.** Bytecode, `.rmdl`, GGUF
  interaction, and the package index/lockfile schema are formats: a
  change requires an RFC with the "doc wins" reconciliation in `docs/`
  (P4-1 process), and readers must keep the version-field enforcement
  story intact (`.rmdl` strict version checks from P2-3).
- **Bug fixes are not breaking.** A fix that changes observable behavior
  where the old behavior was a bug (crash, wrong result, memory-unsafe
  window) ships in a PATCH and is documented in the changelog under
  *Fixed*.
- **T3 must never regress T1/T2 gates** (SUPPORT.md contract) — a T3
  change that turns a T1/T2 CI job red is a T1/T2 breaking change and is
  treated as such.

## 4. The zero-manual-edit changelog pipeline

`CHANGELOG.md` follows Keep a Changelog and is **generated** from commit
history by [git-cliff](https://git-cliff.org) (`cliff.toml` at the repo
root is the format source of truth):

1. Contributors write conventional commits ( enforced in review; the
   differential fuzzer, suites, and benchmarks referenced in the message
   are the review contract, see AGENTS.md).
2. `version-bump` workflow computes the next version
   (`git cliff --bumped-version`), updates `RUDY_VERSION` + README
   banner, and prepends the freshly generated section to `CHANGELOG.md`
   (`git cliff --tag vX.Y.Z --unreleased --strip all`).
3. A human merges the auto-bump PR — the only manual act in the whole
   pipeline — and tags: `git tag -a vX.Y.Z -m "Release X.Y.Z"` and
   `git push origin vX.Y.Z`.
4. `release.yml` fires on the tag: builds Linux/Windows/macOS binaries,
   smoke-tests each, produces the hash-first `SHA256SUMS.txt` manifest
   (P4-3), generates the release notes **from git-cliff for that exact
   tag range**, and publishes the GitHub Release.

Consequently: hand-editing `CHANGELOG.md` is reserved for the historical
(pre-git-cliff) sections only. If a changelog entry is wrong, fix the
commit messages and regenerate — never the generated section. The
acceptance bar for P4-4 is that two consecutive minor releases ship from
this pipeline with **zero manual changelog editing**.

## 5. Stable branches (`release/7.x`)

`master` may carry phase-gated risk (plan §6/§7). Users of a released
version get fixes from stable branches:

- **Cut** `release/7.x` (a single long-lived stable branch for the 7.x
  major, re-pointed by fast-forward) from `master` **immediately after
  each MINOR tag**. The branch tip is always "the latest 7.x release
  plus reviewed fixes".
- **Backports are `fix:` only.** Cherry-pick bug-fix commits from
  `master` to `release/7.x`; no `feat:` lands on stable. A backport that
  would change observable semantics beyond the fix is refused (it needs
  an RFC and the next MINOR instead).
- **PATCH releases are cut from the stable branch** (tag
  `vX.Y.Z+1` on `release/7.x` tip), so `release.yml` builds exactly what
  stable users run. `master` is never tagged directly for a PATCH unless
  it is a fast-forward of the stable tip (true right after a cut).
- **CI runs on stable**: `ci.yml` triggers on `release/**` pushes and
  PRs, so every backport passes the same fast-build gate before the tag.
- **Version-sync guard**: the fast-build job's version-sync step fails
  if `RUDY_VERSION` in the tree disagrees with the last tag — the
  stable branch carries the MINOR's version until the PATCH bump PR is
  merged there.

Single-maintainer reality: if no stable branch exists for the current
major, cutting one is the first step of any user-reported patch release;
do not ship a PATCH straight from `master` (it would drag unreleased
MINOR work into a "fix" release).

## 6. Coverage gate, tier-scoped

The CI `coverage` job (Linux, gcc + lcov) runs the full suite plus smoke
examples and reports coverage **scoped to the T1/T2 source paths**:

- **T1/T2 scope (gate paths):** `src/frontend/`, `src/core/`,
  `src/runtime/`, `src/stdlib/`, `src/tooling/`, `src/ai/`, `src/cuda/`,
  and `include/`.
- **Out of scope (T3, non-gating):** `src/web/`, `src/polyglot/`,
  `src/enterprise/` — coverage there is informational at most and never
  blocks a release.
- The tier-scoped report is extracted as `coverage-t12.info` /
  `coverage-t12.xml` and uploaded to Codecov with the `t1-core`/`t2-ai`
  flags next to the existing full-repo report.
- **Ratchet policy:** the gate starts **advisory** — the job prints the
  T1/T2 line/branch numbers and the would-be verdict, but does not fail.
  After the first run on real code establishes the baseline, set
  `COVERAGE_FLOOR` in `ci.yml`'s gate step to the baseline value (the
  ratchet floor only ever moves *up*; lowering it requires a GRAND_PLAN
  note). With `COVERAGE_FLOOR` set, a job under the floor **fails the
  PR matrix** — that is the blocking gate.

## 7. Release checklist

For a **MINOR release** (the common case):

1. Land the feature work on `master` with conventional commits.
2. Merge the `version-bump` auto-PR (it updates RUDY_VERSION, README
   banner, CHANGELOG) — or run `workflow_dispatch` on the workflow for
   an ad-hoc bump.
3. Run `tools/sync-version.sh` + `rudy_version_check` locally if you
   touched version files by hand (normally unnecessary).
4. `git tag -a vX.Y.Z -m "Release X.Y.Z" && git push origin vX.Y.Z`.
5. `release.yml` builds, hashes, generates notes from git-cliff, and
   publishes the GitHub Release — verify the assets + `SHA256SUMS.txt`
   self-check pass green.
6. Cut/advance `release/7.x` to the release commit (`git push origin
   master:release/7.x` right after the tag if the branch was behind).

For a **PATCH release** (user-reported regression):

1. Land the `fix:` on `master` (so the fix is not lost) and verify
   gates.
2. Cherry-pick the fix commit(s) onto `release/7.x`; open a PR against
   the branch so the `release/**` CI gate runs.
3. Merge the stable-branch auto-bump PR (PATCH), tag on the stable
   branch, push the tag — release pipeline publishes the PATCH.

For a **MAJOR release**: everything above, preceded by the RFC(s) for
every breaking change (§3), a migration section in the generated
changelog (the RFC carries the content; reference it from the release
notes), and an explicit announcement in the release discussion.

## 8. Workflow map

| Workflow | Trigger | Role in this policy |
|---|---|---|
| `ci.yml` | push (`master`, `main`, `release/**`), PRs, dispatch | fast-build + version-sync gate; PR matrix (Win/macOS/ASan/fuzz) gates T1+T2; coverage job carries the tier-scoped gate (§6) |
| `version-bump.yml` | weekly schedule, **push to `master`**, dispatch | computes the next semver from commits, opens the auto-bump PR, regenerates the CHANGELOG section |
| `release.yml` | tag push `v*`, dispatch | three-platform builds, smoke tests, hash-first checksum manifest (P4-3), git-cliff release notes, GitHub Release publish |
| `fuzz.yml` | PRs + nightly schedule | T1 semantic parity vs CPython; nightly structural libFuzzer job (P4-3) |
| `bench.yml` | nightly / manual | perf regression advisory on T1 hot paths (P1-2) |

## 9. History

The `7.x` era predates strict semver enforcement (early tags
`v7.83.0 … v7.256.1` were cut manually and the changelog was
hand-written). From P4-4 (2026-10-27) the pipeline described here is the
only supported release path: `cliff.toml` declares that git-cliff takes
over "from the next release forward", and the historical sections of
`CHANGELOG.md` are frozen as hand-written context.
