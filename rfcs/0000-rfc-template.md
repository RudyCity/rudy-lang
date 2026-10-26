# RFC NNNN — <short title>

- **Status:** Draft (Draft → Accepted → Implemented / Withdrawn / Rejected)
- **Date:** YYYY-MM-DD
- **Scope:** <what surface this touches — semantics / stdlib API / a format / bytecode>
- **Requires "doc wins" reconciliation:** <yes/no — mandatory "yes" for format changes>

## 1. Summary

One paragraph: what is proposed and why, in plain language.

## 2. Motivation & evidence

What problem is real today. Back it with measured evidence: repro scripts
under `benchmarks/`, differential-test diffs vs CPython, benchmarks, or
crash signatures. An RFC without evidence needs a stronger argument.

## 3. Detailed design

The actual proposal: data structures, algorithms, observable behavior
before/after, flag/kill-switch story (if any), and interaction with the
GC, the JIT and the standard library. Include small code examples of the
new behavior.

## 4. Alternatives considered

At least two alternatives (including "do nothing"), and why they lose.

## 5. Drawbacks & risks

Honest costs: memory, CPU, complexity, migration pain, what could break.

## 6. Unresolved questions

Open points that must be settled before `Accepted`.

## 7. Rollout plan

Implementation steps, verification gates (which repros/suites must stay
green), and the doc reconciliation list for format changes (which pages
in `docs/` change, in the same PR or a linked one).

## 8. Implementation record

Filled only when status becomes `Implemented`: commit hashes, landing
date, and any deviations from the accepted design.
