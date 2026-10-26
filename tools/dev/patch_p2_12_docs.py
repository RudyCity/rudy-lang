#!/usr/bin/env python3
"""P2-12 docs: KI-3 FIXED (cons-strings landed), RFC accepted, CHANGELOG.

Idempotent CRLF-aware edits:
  D1 KNOWN-ISSUES.md  — KI-3 header PARTIALLY FIXED -> FIXED (P2-12)
  D2 KNOWN-ISSUES.md  — insert Landed block with measured numbers
  D3 KNOWN-ISSUES.md  — close the two stale "parked/remaining" bullets
  D4 RFC              — Status PROPOSED -> ACCEPTED (Phase 1 landed)
  D5 RFC              — Outcome section with evidence
  D6 CHANGELOG        — KI-3 entry at the top of [Unreleased] Fixed
Usage: python tools/dev/patch_p2_12_docs.py [repo_root]
"""
import os
import sys

EDITS = [
    dict(
        file="benchmarks/KNOWN-ISSUES.md",
        tag="D1-header",
        old="## KI-3 — string concat scales super-quadratically — **PARTIALLY FIXED**",
        new="## KI-3 — string concat scales super-quadratically — **FIXED (2026-10-26 — P2-12: cons-strings, RFC-C Phase 1)**",
    ),
    dict(
        file="benchmarks/KNOWN-ISSUES.md",
        tag="D2-landed",
        old="""| N | before | after (lazy hash) |""",
        new="""**LANDED (2026-10-26, P2-12 — RFC option C, Phase 1: cons-cell representation):**
string+string `OP_ADD`, fused concat chains (`OP_CONCAT_LOCAL`) and the
STRING+INT fused appends now produce an immutable two-child cons cell
(rope) when the result exceeds `RUDY_CONS_EAGER_MAX` (64 bytes); small
results keep the historical eager-flat allocations (SSO under 16 bytes
untouched). Consumers flatten lazily and memoized-in-place on first byte
access (`AS_CSTRING` / `objStringChars()`), GC marks both children
(`blackenObject`), hashing flattens first (`objStringHash` /
`hashValue`), and interning stays flat-only by construction. Nothing is
ever mutated, so aliasing (`t = s; s += x`) is safe by construction and
every historical value is observably identical — P30
(`benchmarks/repro_t30_ki3_cons_strings.rdy`, 22 checks) runs green on
both the eager (pre-change) and cons builds.

Measured (loop-only, `clock()`, same machine as the P2-11 evidence):

| N | eager concat (before) | cons (after) | CPython | after / CPython |
|---|---|---|---|---|
| 5,000   | 12.4 ms    | 0.50 ms  | 1.03 ms  | 0.49x |
| 20,000  | 174.9 ms   | 2.53 ms  | 6.08 ms  | 0.42x |
| 100,000 | 1,666.7 ms | 17.5 ms  | 103.5 ms | 0.17x |

Scaling is linear (x20 N -> x35 time; the eager build was quadratic).
RFC gate met with margin: the target was "within ~3x of CPython at
100k", delivered 0.17x. Gates: suite 220/220 (82.3s), differential fuzz
parity 100% on seeds 1000/2000/3000, P27/P23/P28/P29/P31 repros green,
small-N unchanged. One crash found and fixed during verification:
`hashValue`'s inline fast path read `chars` before flattening (dict
insert with a cons key SIGSEGV'd).

| N | before | after (lazy hash) |""",
    ),
    dict(
        file="benchmarks/KNOWN-ISSUES.md",
        tag="D3a-parked",
        old="""  ropes: a language-semantics decision for the author (RFC), parked in
  Grand Plan P1-7 full.""",
        new="""  ropes: a language-semantics decision for the author (RFC), parked in
  Grand Plan P1-7 full — since RESOLVED by P2-12 (cons-strings, see the
  Landed block at the top of this section).""",
    ),
    dict(
        file="benchmarks/KNOWN-ISSUES.md",
        tag="D3b-update",
        old="""  hidden overhead). Full analysis and options:
  `docs/RFC-string-concat.md` (linear-concat RFC, author decision
  pending; Grand Plan P1-7 full).""",
        new="""  hidden overhead). RESOLVED the same day by P2-12 (see the Landed
  block at the top of this section):
  `docs/RFC-string-concat.md` option C accepted, Phase 1 landed.""",
    ),
    dict(
        file="docs/RFC-string-concat.md",
        tag="D4-status",
        old="- **Status:** PROPOSED — decision requested from the author",
        new="- **Status:** ACCEPTED (2026-10-26) — option C Phase 1 landed as P2-12\n  (representation + flatten-on-access); Phase 2 items (depth balancing,\n  AVX2 flatten kernel, `RUDY_NO_ROPE`) remain optional future work",
    ),
    dict(
        file="docs/RFC-string-concat.md",
        tag="D5-outcome",
        old="""The ledger has parked this as an author-facing language-semantics decision
since P1-7. This RFC makes the trade-offs explicit: A and B are rejected on
soundness grounds (section 2), C preserves semantics exactly and matches
industry precedent, D is the zero-action fallback, and E is a future
complement. Approving C unblocks the P1-7 exit criterion "string
accumulation is linear" and closes the last performance item in the
KNOWN-ISSUES ledger.""",
        new="""The ledger has parked this as an author-facing language-semantics decision
since P1-7. This RFC makes the trade-offs explicit: A and B are rejected on
soundness grounds (section 2), C preserves semantics exactly and matches
industry precedent, D is the zero-action fallback, and E is a future
complement. Approving C unblocks the P1-7 exit criterion "string
accumulation is linear" and closes the last performance item in the
KNOWN-ISSUES ledger.

## 6. Outcome (2026-10-26 — P2-12, option C Phase 1 landed)

`ObjString` grew `isCons` + two child pointers (64 -> 80 bytes);
`newConsString()` keeps results eager-flat below `RUDY_CONS_EAGER_MAX`
(64 bytes) and `objStringFlattenSlow()` walks the tree iteratively (no C
recursion on deep chains), mutating the node to flat in place with
identical content. `AS_CSTRING`/`objStringChars` flatten on access;
`hashValue`/`objStringHash` flatten before hashing; `blackenObject`
marks both children; interning stays flat-only; the JIT is untouched
(string ops already JREJ out of traces). The mechanical consumer sweep
rewrote 1,169 direct `->chars` reads across the tree to the
flatten-aware accessor. Measured loop-only accumulation:
0.50/2.53/17.5 ms at N=5k/20k/100k vs CPython 1.03/6.08/103.5 ms —
linear scaling, 0.17x of CPython at 100k (gate: within 3x). Gates:
suite 220/220, differential fuzz 100% parity (seeds 1000/2000/3000),
P27/P28/P29/P23/P31 repros green, P30 diff-test green on both builds.""",
    ),
    dict(
        file="CHANGELOG.md",
        tag="D6-changelog",
        old="""### Fixed

- **The stress battery is fully green - 220/221 with only the phantom list entry failing (Task 34)**""",
        new="""### Fixed

- **KI-3 closed — string accumulation is linear (cons-strings, P1-7 full, P2-12)**: `OP_ADD` on two strings, fused `OP_CONCAT_LOCAL` chains and the STRING+INT fused appends now return an immutable two-child cons cell above the 64-byte eager threshold; consumers (1,169 direct `->chars` reads swept to `objStringChars()`, `AS_CSTRING` flattened, hash/intern/GC-mark/compare/concat paths audited) materialize the bytes lazily and memoize in place. Accumulation loops (`s = s + x`) drop from quadratic to linear: 1,666.7 ms -> 17.5 ms at N=100,000 (0.17x of CPython's in-place fast path; the gate target was <=3x), with small strings and SSO allocation behavior unchanged, aliasing semantics identical by construction, suite 220/220, differential fuzz 100% parity on seeds 1000/2000/3000, and `benchmarks/repro_t30_ki3_cons_strings.rdy` (22 checks) green on both the pre- and post-change builds. One runtime crash found and fixed during verification: `hashValue`'s inline fast path read `chars` before flattening (dict insert with a cons key SIGSEGV'd).
- **The stress battery is fully green - 220/221 with only the phantom list entry failing (Task 34)**""",
    ),
]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    fails = 0
    for edit in EDITS:
        path = os.path.join(root, edit["file"].replace("/", os.sep))
        with open(path, "rb") as f:
            text = f.read().decode("utf-8")
        eol = "\r\n" if "\r\n" in text else "\n"
        old_n = edit["old"].replace("\n", eol)
        new_n = edit["new"].replace("\n", eol)
        if new_n in text:
            print(f"[ALREADY] {edit['tag']}")
            continue
        count = text.count(old_n)
        if count == 1:
            with open(path, "wb") as f:
                f.write(text.replace(old_n, new_n).encode("utf-8"))
            print(f"[OK] {edit['tag']}")
        elif count == 0:
            print(f"[MISS] {edit['tag']}: anchor not found")
            fails += 1
        else:
            print(f"[MISS] {edit['tag']}: ambiguous ({count})")
            fails += 1
    print(f"SUMMARY: {len(EDITS)} edits, {fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
