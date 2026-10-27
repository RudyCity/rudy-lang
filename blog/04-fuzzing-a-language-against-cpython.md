# Fuzzing a Language Against CPython

*Part 4 of "Building a Language and an LLM Runtime in C11" — the differential harness as a reusable technique.*

**Status:** draft, October 2026 · **Reading time:** ~8 min · **Sources:** `tools/dev/fuzz_parity_p36.py`, `benchmarks/repro_*.rdy`, `GRAND_PLAN.md` §6.1 (Task 29 / Task 36 updates)

---

A Python-style language has a documentation problem that no amount of
writing fixes: its real specification is CPython's behavior. The moment
your language shares surface syntax with Python — significant whitespace,
`True`/`False` vs `true`/`false` aside — every divergence users hit is a
bug *in their eyes*, whether or not your docs sanctioned it. You can
either argue with your users or you can adopt the only oracle the world
will accept.

RudyLang does the latter. This post describes the differential fuzzer —
one ~200-line, stdlib-only Python file — and the testing doctrine around
it. The technique generalizes to any language with a reference
implementation, which is most of them.

## The harness in one paragraph

`tools/dev/fuzz_parity_p36.py` generates random programs from the shared
Rudy/Python subset, runs each program on `rudy.exe` and on the local
CPython, normalizes both stdout streams, and demands exact token-for-token
equality. Exit code 0 only when every program agrees. Seeded RNG makes
every run reproducible; the no-argument invocation is the CI gate
(`python tools/dev/fuzz_parity_p36.py`), and the usage line documents it
as the default.

## What it generates — and why the subset is the whole game

The generator emits `n` statements per program from eight kinds:

```python
kind 0: v = a + b * c            # int arithmetic
kind 1: s = "word" * k           # string repetition
kind 2: print(v)                 # variable printing
kind 3: print(len(lst), lst[i])  # list literals + indexing
kind 4: print(d.get("key"))      # dict literals + .get
kind 5: print(a // b, a % b)     # floor division and modulo
kind 6: print(min(a,b), max(a,b), abs(a))
kind 7: s = "x" + "y" + "zz"; print(len(s), s)   # string building
```

The design decisions worth stealing:

**1. Generate only the shared subset — divergence is signal, not noise.**
Every construct in the generator is, *by construction*, something both
runtimes implement with identical intended semantics. The fuzzer never
generates a program that "fails" because one side lacks the feature;
there is no suppression list, no known-diff ledger. When a program
disagrees, it is a real semantic bug — wrong operator precedence, wrong
floor-division sign convention, wrong `min/max` on mixed types — found
by construction rather than by triage.

**2. Deterministic seeds make failures artifacts.** Randomness is only a
generation strategy; every run is replayable from its seed. A failing
case is not a log line, it is a *reproducible program* you can check
into the repo.

**3. Normalize the borders, compare the interior.** The only intended
divergence is `True`/`False` vs `true`/`false`, so the normalizer folds
booleans and compares token streams. Everything else — spacing, sign of
`-7 // 3`, string contents, dict iteration order — must match exactly.
Border normalization keeps the oracle honest about what actually
differs.

**4. No arguments in CI.** The unparameterized run is the gate; arguments
are for debugging sessions. A gate that requires tuning is a gate nobody
runs.

**5. The whole budget is one file.** Zero dependencies, no config, no
server. The cost of maintaining the fuzzer is the entire maintenance
cost, which is what keeps it alive after the enthusiasm phase.

## The track record

The parity harness (plus its predecessors and the repro discipline it
feeds) has caught, among others, all of the following — each now pinned
as a deterministic repro script under `benchmarks/` that prints a
`*_result = PASS/FAIL` line:

| Repro | Bug class caught |
|-------|------------------|
| `repro_p28_ki11_dict_order.rdy` | dictionary iteration/insertion order divergence |
| `repro_p29_ki12_int64_wrap.rdy` | int64 wraparound semantics |
| `repro_ki23_oneline_if.rdy` | one-line `if` parsing |
| `repro_t40_blockcomment.rdy` | block-comment lexing edge |
| `repro_t41_string_slashstar.rdy` | `/*` inside string literals |
| `repro_t42_arrow.rdy` | `->` token handling |
| `repro_p23_range_floordiv.rdy` | range/floor-division interaction |

The harness also guards the JIT: with traces live, the differential run
went **100/100** (Task 29 acceptance), and the sort-with-`key=` rework
(Task 45) landed with the no-args gate at **90/90**. Two recent suites —
221 test suites total — plus this fuzzer are the memory-safety and
semantic-safety story for a C runtime, per part 1's price list.

## The two-layer net: fuzz finds the class, repro freezes the instance

The doctrine that makes this scale is the pairing of the two artifacts:

1. **The fuzzer explores.** It finds, say, that dict ordering diverges
   on some interleaving of inserts and deletes.
2. **The repro freezes.** A minimal deterministic script pins exactly
   that behavior, gets a known-issue number (KI-11), and joins the suite
   permanently — printing `PASS` from then on.

Suites stay small because repros are deduplicated by *root cause*, not
by symptom: fifty fuzzer hits that share one bug become one repro. And
the repros double as documentation — `benchmarks/README.md` tells
contributors exactly when to run each one ("after touching
`src/runtime/vm.c`, run …").

## The recipe box

To clone this for your language with a reference implementation:

1. **Pick the oracle** — the implementation your users treat as the spec.
2. **Define the shared subset** — only constructs both sides *intend* to
   match; keep the known divergences out by construction.
3. **Generate with a seeded RNG** — every failure must be replayable.
4. **Normalize only the documented border** — booleans, numerics
   formatting; never paper over semantics.
5. **Compare token streams, exit non-zero on any divergence.**
6. **Make the no-args run the CI gate**, and pin every caught bug as a
   committed repro with a name a newcomer can grep.

Total effort: an afternoon for the first version. The harness here has
paid for itself many times over — and the same differential philosophy
extends inward, too: the JIT's byte-identical-side-exit contract (part
2) is the same idea applied between a runtime and itself.
