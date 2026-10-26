# RFC 0001 — Linear String Concatenation (KI-3 / Grand Plan P1-7 full)

- **Status:** ACCEPTED (2026-10-26) — option C Phase 1 landed as P2-12
  (representation + flatten-on-access); Phase 2 items (depth balancing,
  AVX2 flatten kernel, `RUDY_NO_ROPE`) remain optional future work
- **Date:** 2026-10-26
- **Evidence session:** Task 29 (tranche P2-11)
- **Scope:** `s = s + x` / `s += x` accumulation in loops; string values only

## 1. Problem statement

Every string concatenation in rudy allocates a fresh immutable buffer and
copies both operands. In an accumulation loop the result is copied again on
the next iteration, so the total copy volume is `N·(N+1)/2` bytes —
quadratic in the final length. The copy path itself is already optimal
(single allocation, two `memcpy`, SSO under 16 bytes, lazy hashing since
P1-7), so no constant-factor work remains; the scaling class itself is the
debt.

Measured on the current Windows/MSVC build (2026-10-26, post-P2-11,
`rudy.exe` vs CPython 3.12.7, identical `for i in range(N): s += "x"` loop,
wall time of the loop body only):

| N | rudy loop | CPython loop | total-time ratio |
|---|---|---|---|
| 5,000 | 12.4 ms | 1.7 ms | 0.7x (startup-dominated) |
| 10,000 | 62.8 ms | 4.7 ms | 0.9x |
| 20,000 | 174.9 ms | 15.1 ms | 1.6x |
| 50,000 | 661.1 ms | 47.3 ms | 5.0x |
| 100,000 | 1,666.7 ms | 144.1 ms | 7.7x |

Two facts stand out. First, at N=100,000 rudy copies ~5.0 GB
(`100000·100001/2` bytes), and the measured 1.67 s corresponds to ~3 GB/s
effective `memcpy` throughput — the loop is purely copy-bound, which
confirms there is no hidden overhead to shave. Second, the historical
"N=100,000 blocks at ~0% CPU" symptom is gone: the case now completes in
~1.7 s. That hang belonged to the heap-lock-deadlock class resolved by the
KI-27 memory tranches (P2-10), and this bench closes the loop on it
quantitatively. The remaining cost is structural, and the ratio to CPython
grows roughly linearly with N because quadratic competes against linear:
extrapolated to N=1,000,000 the copy term alone is ~500 GB of traffic, i.e.
minutes of wall time for what CPython does in ~1.5 s.

## 2. Why CPython's exact trick does not port

CPython keeps `s += x` linear with an in-place fast path: the peephole and
`unicode_concatenate` resize the left operand's buffer when its refcount is
1, falling back to a normal concat otherwise. This is sound because a
refcount of 1 proves no other reference can observe the mutation.

rudy uses a tracing GC. There is no refcount to test, and a *sound*
uniqueness check at append time would require proving that no other root or
heap object references the accumulator — a full reachability query, O(heap),
on every append. That defeats the purpose entirely.

Heuristic uniqueness ("this string was born from the previous append, so
mutate it") is unsound under aliasing. `t = s; s += x` must leave `t`
unmutated — CPython prints the old value for `t`, and the differential
fuzzer generates aliasing patterns (list stores, variable copies, argument
passing) routinely. Any mutation of a possibly-shared buffer would be a
semantic divergence caught by parity fuzzing, and rightly so.

## 3. Options considered

**A. Refcounted strings (hybrid ownership).** Rejected. It introduces a
second ownership discipline alongside the tracing GC, invites cycles
(string graphs are cyclic via containers), and touches every string site in
a 100+ file runtime for the benefit of one loop shape.

**B. Compiler-linear accumulator (`OP_STR_APPEND <slot>`).** The compiler
rewrites `s = s + e` where `s` is a local into an append op that grows the
buffer in place. Sound only if the runtime can prove the slot's string is
unaliased — which reduces to option 2's reachability problem the moment the
value escapes (container store, closure capture, call argument). Unsound
variants fail fuzz parity. Rejected for this reason, not for effort.

**C. Cons-strings / ropes.** RECOMMENDED. `OP_ADD` on two strings returns
an immutable cons node (`left`, `right`, cached `length`); nothing is ever
mutated, so aliasing is safe by construction and every historical value
stays observably identical. Consumers that need bytes (interning, hash,
compare, index/slice, print, bridges, FFI) flatten lazily on first access.
Precedent: V8's `ConsString` with flattening on access, the JVM's deferred
concat lowering. Depth balancing (flatten when depth exceeds a constant)
keeps trees shallow; interning flattens before entering `vm.strings` so the
intern table stays flat-only, and the hot `AS_CSTRING` boundary becomes the
single audit surface. Effort is a mechanical consumer sweep comparable to
the KI-11 compact-dict change (one representation change, N call sites,
fuzz-verified).

**D. Do nothing, document the escape hatch.** Keep quadratic scaling;
teach accumulation via list-then-join. Zero risk, but the debt stays on the
ledger and every new user rediscovers it. Recorded as the fallback if the
author prefers to defer.

**E. Trace-JIT escape analysis (future).** The trace JIT could prove, per
loop trace, that the accumulator never escapes (no container stores, no
calls with the accumulator live) and emit a private growable buffer for the
trace with a side-exit on any escaping op. Powerful — it is the only option
that can beat ropes by avoiding flattening entirely — but it is XL work and
only helps JIT-eligible loops. Complements option C rather than competing
with it.

## 4. Recommendation and landing plan

Land **C (cons-strings)** in two phases, each independently revertible:

1. **Phase 1 — representation.** Add `OBJ_STRING_CONS` (or a tag inside
   `ObjString`); produce cons nodes only from the string+string `OP_ADD`
   branch; flatten at a consumer set established by an `AS_CSTRING` /
   `->chars` audit (the same exactly-once idempotent-patch methodology as
   P2-8/P2-11). Debug builds assert flatness at the boundary so any missed
   consumer surfaces immediately instead of reading garbage.
2. **Phase 2 — policy.** Depth balancing, flatten-before-intern,
   flatten-on-hash caching, an AVX2 flatten kernel for large trees, and a
   `RUDY_NO_ROPE` escape hatch for A/B debugging.

Gates before either phase lands: full 220-suite battery, differential fuzz
on at least three seeds, the string-heavy P27 repro, a fresh KI-3 bench
showing the loop time flat-to-linear at N=100k (target: within ~3x of
CPython), and no small-N regression (SSO strings under 16 bytes must remain
the common case with cons nodes never formed below that threshold).

## 5. Decision requested

The ledger has parked this as an author-facing language-semantics decision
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
P27/P28/P29/P23/P31 repros green, P30 diff-test green on both builds.
