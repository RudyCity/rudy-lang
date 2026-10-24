# fuzz/differential — semantic differential testing vs CPython (P1-5)

Compares Rudy against CPython 3.12.7 on randomly generated twin programs:
ONE seeded AST, rendered twice (.rdy and .py) with identical semantics.
A mismatch is either a Rudy divergence, a crash, or a hang — never an
opinion. Part of the Grand Plan P1-5 safety net for P1-3/P1-4.

## Layout
    probes/     37 hand-written minimal probes (p*.rdy = feature map,
                q*.rdy = campaign-finding repros). Evidence base for what
                the generator may emit.
    gen.py      deterministic generator (seed -> AST -> twin sources).
                Only emits constructs proven identical by probes.
    run.py      orchestrator: generate, run both, classify, report JSON.
    triage.py   compact first-diff / stderr-tail triage of failures.
    out/        reports + kept failing twins (gitignored).

## Usage
    python fuzz/differential/run.py --n 400 --seed 1000
    python fuzz/differential/run.py --n 50 --seed 9000 --keep-all
    python fuzz/differential/triage.py          # after a failing campaign
    python gen.py --selftest 300                # local generator validation

Classification: PASS / OUTPUT_DIFF / RUDY_CRASH (exit != 0) /
RUDY_TIMEOUT / PY_FAIL (generator bug — must stay 0) / PY_TIMEOUT.
Exit code 0 iff parity 100% (CI-ready).

## Compatibility matrix (probes, rudy 7.256.1 vs CPython 3.12.7)

Identical (safe to generate): int arithmetic + - * % // (with caveats below),
bools + and/or/not, chained comparisons, if/elif/else, while, break/continue,
for-in-range (positive step), for-in-list, lists of int/str (append, index,
sort, reverse, pop, `in`, printing), strings (concat, `+=`, len, index,
upper/lower/find/replace, `str * int`), str(int), int(bool), dicts (set/get
existing keys, len, `in`, sum-iteration), functions (default args, nested
calls, recursion templates), classes, closures, `global`, None + `== None`,
tuple assign/swap, print multi-arg, float repr for simple cases (3.4).

Divergences (documented KI-9..KI-17 in benchmarks/KNOWN-ISSUES.md):
`%` negative operands (C-style), `int * str`, dict print order (hash),
int64 overflow -> 0, string `<`/`>` (TypeError), negative-step range (0 iters),
`//` after unary minus (truncates -> PATH DIVERGENCE), for-in over str-list
(crash exit 70), one untriaged TypeError (seed 1279), and 3 hang cases
(alive ~10 MB / 0% CPU — KI-3 family).

## Campaign log
- 2026-10-24: first campaign, 400 cases, parity 97.5% (390 PASS).
  5 OUTPUT_DIFF (all KI-15), 3 RUDY_CRASH (KI-16, KI-17), 2+1 RUDY_TIMEOUT
  (KI-3 family). Generator selftest: 1043/1043 programs valid Python.
