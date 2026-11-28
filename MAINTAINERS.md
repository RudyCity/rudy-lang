# Maintainers — RudyLang Co-Maintainership Charter

This document defines how RudyLang is maintained: who owns which area, what
an area lead may merge without asking, what always needs an RFC, and how we
keep the project healthy when any single person is unavailable. It exists
because the project is deliberately front-loading maintainership
infrastructure (grand plan P4-2, risk R6): **state must be recoverable by an
outsider at all times.**

For *how to contribute*, start with [`CONTRIBUTING.md`](CONTRIBUTING.md).
This charter is about *how decisions get made and who can make them*.

**Lead maintainer contact:** [@RudyCity](https://github.com/RudyCity) · <hrudy715@gmail.com>.
For security vulnerabilities, follow the coordinated-disclosure process in
[SECURITY.md](SECURITY.md).

---

## 1. Roles

| Role | Held by | Powers |
|---|---|---|
| **Lead maintainer** | Rudy Hermawan ([@RudyCity](https://github.com/RudyCity)) | Final call on RFC acceptance, release tags, security coordination, and changes to this charter. |
| **Area lead** (max 2 seats initially: *stdlib*, *tooling*) | Nominated per [docs/onboarding.md](docs/onboarding.md) §Graduating | Autonomous merge inside the area charter (below) when all CI gates are green. Reviews every PR touching their area. |
| **Contributor** | Everyone else | Opens issues and PRs per [CONTRIBUTING.md](CONTRIBUTING.md). |

Seats are **chartered, not honorary**: an area lead is expected to land at
least one non-author merge per quarter in their area (quality-gated by the
existing CI — never by rubber stamps). A seat that stays inactive for two
consecutive quarters is reopened; the outgoing lead keeps commit access and
review rights.

## 2. Area charters

Each lead gets a **narrow, well-bounded** charter. Owning an area means:
reviewing PRs that touch it, triaging its bug reports, and keeping its test
surface honest.

### 2.1 `area:stdlib`

| | |
|---|---|
| **Owned paths** | `src/stdlib/`, stdlib declarations under `include/rudy/`, stdlib regression scripts in `tests/` and `benchmarks/repro_*.rdy`. |
| **Reference docs** | [docs/stdlib.md](docs/stdlib.md), [SUPPORT.md](SUPPORT.md) tier T1. |
| **Autonomous powers** | Bug fixes, new builtins/methods that follow the Python-parity promise, new regression tests, performance work that preserves semantics. |
| **Must escalate** | Anything that changes call/argument semantics inside `src/runtime/` (e.g. the `vm_call.c` kwargs plumbing), anything in the compiler/frontend, any API that breaks T1 compat. |
| **Extra guard** | The differential fuzzer (P1-5) is the parity contract with CPython. Stdlib PRs run it locally (`python tools/dev/fuzz_parity_p36.py` — **no arguments**) and must keep it at 100%. |

### 2.2 `area:tooling`

| | |
|---|---|
| **Owned paths** | `src/tooling/`, the `rudy pkg` implementation ([docs/package-manager.md](docs/package-manager.md)), LSP ([docs/lsp.md](docs/lsp.md)) and DAP ([docs/debugger.md](docs/debugger.md)) servers, `editors/` (VS Code extension + grammar), `tools/dev/`. |
| **Reference docs** | [docs/tooling.md](docs/tooling.md), [docs/format.md](docs/format.md). |
| **Autonomous powers** | Tooling features and fixes, LSP/DAP protocol coverage, editor grammar/snippets, dev scripts, packaging pipeline improvements. |
| **Must escalate** | Anything that changes the bytecode format, opcode set, or `.rmdl` container (format changes need an RFC with the "doc wins" reconciliation in `docs/`), and any change to CI gate semantics. |

### 2.3 Unchartered areas

`src/frontend/`, `src/core/`, `src/runtime/`, the GC, the JIT, and the CUDA
backend have **no area lead on purpose** (grand plan: Hard-difficulty work
needs design discussion first). PRs there are reviewed by the lead
maintainer; recurring contributors in one of these areas may propose a new
charter via a PR against this file.

## 3. Merge rights and review

1. **Inside a charter, CI is the boss.** An area lead may merge without
   further review when: the full `rudy_test` suite passes, the differential
   fuzz parity is 100%, the pre-PR checks from
   [`CONTRIBUTING.md`](CONTRIBUTING.md) are satisfied, and no non-chartered
   path is touched.
2. **Cross-area PRs** need one approval from *each* owning area whose paths
   are touched.
3. **RFC-required changes** (any semantic, syntax, stdlib-API, or file-format
   change — see [rfcs/README.md](rfcs/README.md)) are merged only after the
   RFC reaches **Accepted**, and the implementation matches it.
4. **Tier contract** ([docs/versioning.md](docs/versioning.md)): breaking a
   T1 or T2 compatibility guarantee requires an RFC **and** a MAJOR bump.
   T3 is best-effort and never gates a release.
5. **Security fixes follow [SECURITY.md](SECURITY.md)** — coordinated
   disclosure first. Never merge a public PR that exposes an unembargoed
   vulnerability; close it and point the author at the private channel.

## 4. Decision making and escalation

- **Lazy consensus, 72 hours.** A proposal (issue, PR, or RFC comment)
  that receives no objection from any maintainer within 72 hours is
  accepted. Silence is consent; objections must give a reason.
- **Deadlock** between area leads is broken by the lead maintainer, with
  the decision and its reasoning recorded in the PR/issue.
- **Charter changes** (this file) need the lead maintainer plus, once the
  seats are filled, both area leads.

## 5. Good-first-issue governance

The standing entry queue lives in
[`GOOD_FIRST_ISSUES.md`](GOOD_FIRST_ISSUES.md) and is kept at roughly ten
items. Rules:

- **Claiming:** comment `claiming GFI-NN` on the issue (or the tracking
  discussion linked from the queue). One open claim per person.
- **Stale claims** (no linked PR within 14 days) are reaped by any
  maintainer; the item returns to the pool without ceremony.
- **Quality gate:** GFI PRs pass exactly the same CI and pre-PR checks as
  any other PR. Nobody "ships" a GFI by fiat.
- **Never** route security problems through the queue — use
  [SECURITY.md](SECURITY.md).
- Maintainers add/retire items via ordinary PRs against
  `GOOD_FIRST_ISSUES.md` so the queue's history stays reviewable.

## 6. Onboarding path (summary)

Day 0: build clean with `-DRUDY_WERROR=ON`, run the suite.
Week 1: read [`AGENTS.md`](AGENTS.md) (the engineering handbook) and tour
the 14 agent skills (`rudy skills`).
Week 2: claim a GFI, land it, shadow-review one PR in your target area.
Three merged PRs in an area makes you eligible for area-lead nomination.

The full path — including the local gate inventory and the traps that are
easy to fall into — is [docs/onboarding.md](docs/onboarding.md).

## 7. Label taxonomy

Labels are defined once in [`.github/labels.yml`](.github/labels.yml) and
kept in sync with the templates (`bug_report`, `feature_request`,
`docs_typo`). Import on a fresh repo with:

```bash
gh label create "good first issue" --color 7057ff --description "Entry-level task from GOOD_FIRST_ISSUES.md"
# ...or loop over .github/labels.yml entries the same way
```

| Label | Meaning |
|---|---|
| `good first issue` | Mapped to a `GFI-NN` item in [`GOOD_FIRST_ISSUES.md`](GOOD_FIRST_ISSUES.md). |
| `help wanted` | Medium-difficulty work, design already settled. |
| `area:stdlib` / `area:tooling` / `area:frontend` / `area:release` / `area:docs` / `area:editor` | Owning area per §2. |
| `tier:T1` / `tier:T2` / `tier:T3` | Support tier affected ([SUPPORT.md](SUPPORT.md)); decides compat contract ([docs/versioning.md](docs/versioning.md)). |
| `size:S` / `size:M` / `size:L` | Rough effort: ≤1 day / a few days / a week+. |
| `rfc-needed` | PR/issue cannot proceed without an accepted RFC ([rfcs/README.md](rfcs/README.md)). |
| `bug` / `docs` / `enhancement` | Kind of change (matches the issue templates). |

## 8. Bus-factor practices

- **Living docs beat memory.** The release checklist
  ([docs/versioning.md](docs/versioning.md)), this charter, and the
  onboarding path are written so a newcomer can reconstruct *what is
  happening and why* without asking anyone.
- **Two-person rule for releases** once a second maintainer is active:
  one cuts the tag, a different one verifies the artifacts (SHA256SUMS
  self-check, per [SECURITY.md](SECURITY.md)).
- **Succession is boring on purpose.** Lead-maintainer handover = update
  the table in §1, transfer tag/signing rights, announce in a release
  note. If it cannot be done in one afternoon, the docs are not done.

## See also

- [`CONTRIBUTING.md`](CONTRIBUTING.md) — how to contribute (60-second guide)
- [`GOOD_FIRST_ISSUES.md`](GOOD_FIRST_ISSUES.md) — the standing entry queue
- [`docs/onboarding.md`](docs/onboarding.md) — maintainer onboarding path
- [`AGENTS.md`](AGENTS.md) — engineering rules and AI agent skills
- [`rfcs/README.md`](rfcs/README.md) — RFC process
- [`docs/versioning.md`](docs/versioning.md) — semver, tiers, release pipeline
- [`SECURITY.md`](SECURITY.md) — disclosure policy and threat model
- [`SUPPORT.md`](SUPPORT.md) — support tiers T1/T2/T3
