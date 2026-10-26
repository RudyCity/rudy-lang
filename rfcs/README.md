# Rudy RFC Process

An RFC ("Request for Comments") is how **semantic, user-visible design
changes** get reviewed before they land. The process is deliberately
lightweight — one markdown file per proposal, reviewed in a PR.

## When is an RFC required?

An RFC is required for any change that is **observable from Rudy code or
from a stored artifact**:

- Language semantics or syntax (evaluation order, coercion, error types, new statements/expressions)
- Standard-library API changes (signatures, return shapes, new/renamed builtins or modules)
- Format or bytecode changes: `.rmdl`, `rudy.lock` schema, chunk/opcodes, `.rasm`, package manifests
- Performance changes that alter observable behavior under a documented flag

Everything else (bug fixes that restore documented behavior, pure
refactors, docs, internal GC/allocator work that preserves semantics)
does **not** need an RFC.

**Format changes** additionally require the "doc wins" reconciliation:
the matching page under `docs/` (e.g. [docs/rmdl-spec.md](../docs/rmdl-spec.md))
is updated in the same change-set, or the RFC is not merged.

## Lifecycle

```
Draft ──► Accepted ──► Implemented
  │            └────────► Withdrawn
  └──────────────────────► Rejected
```

- **Draft** — under discussion; the PR is open and the file says `Draft`.
- **Accepted** — consensus reached (maintainer decision); implementation may land.
- **Implemented** — the change has landed; the RFC records the commit(s).
- **Withdrawn / Rejected** — proposal abandoned or declined; kept for the record.

Status is a line in the RFC header; keep it current.

## Numbering and files

- Files live in this directory: `rfcs/NNNN-title-slug.md`, starting at `0001`.
- `0000-rfc-template.md` is the template — copy it, do not edit it.
- Numbers are assigned by PR order; never reuse a number.

## How to propose

1. Copy `0000-rfc-template.md` to `rfcs/NNNN-short-title.md`.
2. Fill every section; keep it honest about drawbacks and alternatives.
3. Open a PR. Link evidence: repros under `benchmarks/`, diff-tests vs CPython,
   benchmarks — whatever supports the design.
4. Discuss; the maintainer accepts/rejects by setting the status line.
5. On implementation, update the status to `Implemented` with commit hashes.

## Index

| RFC | Title | Status |
|---|---|---|
| [0001](0001-linear-string-accumulation.md) | Linear String Concatenation (cons-strings, KI-3 / P1-7) | Implemented |
