
# Known Issues — surfaced by the P1-1 micro-suite

Issues found while bringing up the benchmark harness and executing the first
Grand Plan fixes (2026-10-23, rudy 7.256.x, Windows x64, RTX 3070 Ti). Each
item is reproducible with a script under 10 lines. Statuses are updated as
fixes land; re-verify on engine changes.

## KI-1 — tensor matmul silently returned zeros for N >= 64 — **FIXED**

- Symptom: `(A @ B).sum()` was `0` for N=64/96/128 (correct for N<=32), even
  for a single matmul, no error raised.
- Root cause chain: `autogradMatMul()` routes `M*K*N >= 131072` to
  `cudaLinearForward()`; the kernel computed correctly into GPU memory, but
  the host mirror `out->data` was never refreshed, and
  `tensorGetDataOrDequant()` short-circuits on `t->data != NULL` — so every
  consumer read the stale pre-kernel zeros.
- Fix: `cudaLinearForward()` now copies the finished result D2H into
  `out->data` right after the kernel succeeds (result stays on GPU too).
  Patch: `tools/dev/patch_p1_ki1_p17.py`.
- Verified side-by-side (old vs new binary): N=64 -> 64, N=96 -> 96,
  N=128 -> 128 (mean of all-ones matmul). Regression gate green.

### KI-1b — same pattern in `cudaLinearBackward()` — **FIXED**

- Symptom: after a second `loss.backward()` WITHOUT `zero_grad()` (grad
  accumulation, same semantics as PyTorch), `weight.grad().sum()` returned
  the FIRST backward's value — the GPU buffer doubled (`dW += ...` in the
  kernel) but the host mirror stayed stale; reads short-circuit on
  `t->data != NULL` (`tensorGetDataOrDequant()` caches via
  `cudaTensorSyncToHost()` on first read). Additionally `dx`/`dw`/`db` got
  `onGpu = true` forced even when the kernel destination was the host
  buffer (no valid device copy behind the flag).
- Repro: `benchmarks/repro_ki1b.rdy` — CPU-free, deterministic ratio check
  (same layer/inputs => accumulated grad must exactly double).
- Before: gw2/gw1 = 1.0 (`STALE_MIRROR`); after: 2.0 (`PASS`).
- Fix: `cudaAutogradMirrorBackwardOutput()` refreshes the host mirror when
  the GPU buffer was the kernel destination and no longer forces `onGpu`
  for host-written outputs. Patch: `tools/dev/patch_p1_ki1b.py`.
- Regression: `examples/140_gpu_autograd_neural_engine.rdy` converges
  (initial 4.57 -> final 0.15), full bench gate green.

## KI-2 — "tensor scalar-multiply ignores the scalar" — **RETRACTED**

Tester arithmetic error during bring-up: 128x128 ones = 16,384 elements, so
`sum(A * 2.0)` = 32,768 is CORRECT (I wrongly expected 65,536). The engine
was right; `autogradScalarMul` is fine.

## KI-3 — string concat scales super-quadratically — **FIXED (2026-10-26 — P2-12: cons-strings, RFC-C Phase 1)**

**LANDED (2026-10-26, P2-12 — RFC option C, Phase 1: cons-cell representation):**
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

| N | before | after (lazy hash) |
|---|---|---|
| 10,000 | ~1,720 ms | ~270 ms (6.4x faster) |

- First fix landed (P1-7 step 1): dynamic strings no longer hash eagerly on
  every concatenation (`takeDynamicString`/`copyDynamicString` now hash
  lazily via `objStringHash()`; `hashValue()` resolves on first use). This
  removed the O(n^2) hash term.
- GC cadence investigated and VALIDATED AS CORRECT (2026-10-23): with
  `RUDY_GC_DEBUG=1` instrumentation, the 10k-iteration concat loop fires
  ~1,312 minor + ~55 major collections (~one per 7 concats). Counter-
  intuitively this is the FAST configuration: the heap is tiny (live set is
  just the accumulator string), so each minor GC is cheap and incremental
  cleanup keeps the working set small. Raising the GC floors
  (nextGC 4->16MB, nextMinor 1->4MB) or exempting large realloc growth from
  nursery accounting REDUCED collections ~10x but INCREASED wall time
  ~1.7x — more garbage alive => worse locality. Experiments kept as
  `tools/dev/patch_p1_gc.py` (stages: instrument / policy / floors); do not
  land without a workload sweep.
- Allocator block-cache experiment also measured a LOSS: parking freed
  large blocks in pow2 size classes (with fresh allocations rounded up so
  parking stays honest) went 271ms -> ~820ms; bisected to the pow2
  ROUNDING itself (exact-size mallocs pack/reuse better under the Windows
  heap; `RUDY_BLOCK_NOPARK` knob isolated it). Patch kept as
  `tools/dev/patch_p1_alloc.py` for reference; not landed.
- Remaining cost is the O(n^2) copy from immutable concat (CPython's
  `s = s + x` fast-path reuses the left operand's buffer when its refcount
  is 1 — a tracing GC cannot know uniqueness, so the equivalent fix needs
  either refcounted strings, a compiler-linear accumulator pattern, or
  ropes: a language-semantics decision for the author (RFC), parked in
  Grand Plan P1-7 full — since RESOLVED by P2-12 (cons-strings, see the
  Landed block at the top of this section).
- UPDATE (2026-10-26, P2-11 session): the N=100,000 case completes in
  ~1.7 s on the current build — the old 0%-CPU signature was the P2-10
  heap-lock deadlock class, eliminated by the KI-27 memory tranches. The
  remaining cost is the O(n^2) copy itself: loop times 12.4/62.8/174.9/
  661.1/1666.7 ms at N=5k/10k/20k/50k/100k vs CPython's in-place fast
  path at 1.7/4.7/15.1/47.3/144.1 ms (at 100k rudy memcpy-walks ~5.0 GB,
  matching ~3 GB/s effective throughput — the loop is copy-bound, no
  hidden overhead). RESOLVED the same day by P2-12 (see the Landed
  block at the top of this section):
  `rfcs/0001-linear-string-accumulation.md` option C accepted, Phase 1 landed.

## KI-4 — tensor scalar rendering is inconsistent — **FIXED (2026-10-26 — P2-11)**

- `print(t)` shows the value (`tensor([16])`), `str(t)` shows a placeholder
  (`<tensor 1 elements>`), large values render in scientific notation.
- Consequence: benchmark correctness tokens cannot rely on tensor output
  strings; the harness registry uses `expected=None` for tensor benches.
- FIXED (P2-11): `str(t)` and `print(t)` now share one renderer
  (`tensorToStringAlloc` in object_print.c), byte-identical to the
  historical printObject output, so stored tokens and expectations are
  unchanged. All four branches unified: 1-D values, 2-D multiline,
  ndim>2 shape form, quantized placeholder. The element format (%.4g) is
  intentionally unchanged. Repro:
  `benchmarks/repro_p31_ki4_tensor_str.rdy` (4/4; was 1/4 pre-fix).

## KI-5 — (from P1-0) stdlib tempfile leaks into CWD — **FIXED (2026-10-26 — P2-11)**

`src/stdlib/builtin_stdlib_io.c:622` `tempfileNamedFileNative()` writes
`rudy_tmp_<clock>.tmp` into the current working directory and never unlinks
it — a per-run leak. Deviates from Python's
`NamedTemporaryFile(delete=True, dir=gettempdir())`. Fix belongs in the
stdlib module; `tools/dev/clean_ws.py` mitigates the symptom.
- FIXED (P2-11): `tempfile.NamedTemporaryFile()` now creates its file in
  the system temp dir (gettempdir semantics: `GetTempPathA` on Windows,
  `TMPDIR`/`/tmp` elsewhere) with a collision-resistant clock+pid+seq
  name, and removes it on `close()`, `__exit__` and the GC free path via
  the new `ObjFile.deleteOnClose` flag. No `rudy_tmp_*.tmp` is left in
  the CWD. Repro: `benchmarks/repro_p31_ki5_tempfile.rdy` + host-level
  FS assertions (KI5-CLEAN: True; pre-fix the CWD leak was visible as
  `cwd-files: ['rudy_tmp_47.tmp']`).

## KI-6 — lazy hashes must be resolved by every hash reader — **FIXED** (lesson)

Found during P1-7 verification: after dynamic strings started hashing
lazily, `hashValue()` still read the stored `->hash` (0), so every dict/set
probe degenerated to index 0 — O(n) per lookup, dict_churn appeared to hang.
Fixed centrally in the `hashValue()` inline (`include/rudy/core/object.h`):
strings resolve their hash on first use. Rule going forward: never read
`ObjString->hash` directly for probing/comparison — use `objStringHash()` or
`hashValue()` so lazily-hashed strings resolve.

## KI-7 — stale-mirror / forced-`onGpu` pattern is systemic in GPU autograd wrappers — **FIXED**

`cudaLinearBackward()` was the first member of this family with a repro and a
landed fix (KI-1b); the audit then confirmed the same shape across every
remaining wrapper in `src/ai/cuda_autograd.c` — 18 sites in two classes:

- **Class A (backward/optimizer outputs)** — kernel writes the tensor's GPU
  buffer, host mirror never refreshed, and `x->onGpu = true` claimed
  unconditionally even for host-written destinations: RMSNorm backward
  (`dx`/`dgamma`), LayerNorm backward (`dx`/`dgamma`/`dbeta`), embedding
  backward (`dw`), activation backward, cross-entropy backward, Huber
  backward, AdamW state (`p`/`m`/`v`), SGD state (`p`/`v`).
- **Class B (forward destinations)** — `cudaTensorEnsureGpuBuffer(out)` plus a
  GPU write with no mirror refresh: transpose, RMSNorm, embedding,
  LayerNorm, activation, RoPE, SDPA, Huber, elem-math, elem-binary forwards
  (the KI-1 shape, one CPU read away from silent zeros).

Fix: one sweep, `tools/dev/patch_p1_ki7.py` (idempotent, 20 edits, +96/−17):
every site now routes through the audited `cudaAutogradMirrorBackwardOutput()`
helper — GPU-written outputs get their host mirror refreshed, host-written
outputs no longer claim `onGpu`. No kernel or dispatch changes.

Deterministic repro `benchmarks/repro_ki7.rdy` (RMSNorm forward read + grad
accumulation ratio, AdamW step visibility, embedding forward read + grad
accumulation ratio), pre-fix vs post-fix on the same machine:

| check          | pre-fix | post-fix |
|----------------|---------|----------|
| rms_fwd_sum    | 0.0     | 127.9999 |
| rms_grad_ratio | 1.0     | 2.0      |
| adamw_delta    | 0.0     | 3.1998   |
| emb_fwd_sum    | 0.0     | 1.6655   |
| emb_grad_ratio | 1.0     | 2.0      |

Regression: `repro_ki1b.rdy` still PASS, `examples/140` GPU training loop
converges (4.42 -> 0.31), full benchmark gate PASS. The remaining policy
question (a per-forward D2H costs bandwidth on training-heavy workloads) is
deferred to Grand Plan P2-2 (GPU engine policy) — coherence first, tuning
later.

## KI-8 — benchmark harness silently measured the wrong binary — **FIXED** (harness)

`benchmarks/run.py` `find_rudy()` preferred `ROOT/rudy.exe` (the author's
released binary, dated Oct 22, pre-everything) over `build/Release/rudy.exe`.
Any gate/benchmark invocation without an explicit `--rudy` therefore measured
the stale root binary against a baseline captured with the fixed build — a
gate run reported `string_build +504.6% REGRESSED` purely from binary
selection; the same tree measured 274 ms once the right binary was pinned.
Fix: candidate order now prefers `build/Release/rudy.exe` (the artifact under
development), then `build/rudy.exe`, then the root binaries, then PATH
(`tools/dev/patch_runpy_findrudy.py`). Nightly/gate wrappers should still pin
`--rudy` explicitly; `tools/dev/nightly_bench.py` does.

---

## P1-5 Differential campaign findings (rudy 7.256.1 vs CPython 3.12.7, 2026-10-24)

Source: fuzz/differential/ harness (400 seeded random twin programs, seeds
1000-1399) + 30 feature probes (probes/p*.rdy, q*.rdy). Parity 97.5%
(390/400 PASS). Every item below has a deterministic repro under
fuzz/differential/out/fail_s<seed>.rdy or fuzz/differential/probes/.

### KI-9 — `%` uses C-style truncated remainder for negative operands (FIXED 2026-10-25 — P1-8)
- **Resolution (P1-8, commit 0bf702c):** runtime OP_MODULO now uses
  sign-of-divisor remainder with an INT64_MIN/-1 guard; jit.c OP_MODULO
  side-exits to the interpreter for negative operands. Covered by
  benchmarks/repro_p23_range_floordiv.rdy and fuzz parity 100%.
- Rudy: `-7 % 3` = -1, `7 % -3` = 1, `(0-7) % 3` = -1 (sign follows DIVIDEND, C99)
- Python: 2 / -2 / 2 (sign follows DIVISOR)
- Note: `//` floors (-7 // 3 = -3, matches Python) but the pair is then
  mathematically inconsistent: a == (a // b) * b + a % b does NOT hold
  (-7 == (-3)*3 + (-1) is false). Python satisfies it by construction.
- Repro: probes/p16_negmod.rdy, probes/q03_mod_runtime.rdy

### KI-10 — `int * str` order unsupported (FIXED 2026-10-26 — P2-7)
- `"ab" * 3` works (matches Python); `3 * "ab"` raises TypeError E0201.
- Python allows both orders. Repro: probes/p17_strmul.rdy
- FIXED (P2-7): vmExecuteMultiply handles IS_INT(a) && IS_STRING(b)
  (mirrored repeat path; both orders share an INT_MAX overflow guard -
  oversized repeats now raise a clean runtimeError instead of silent
  UB). Repro: benchmarks/repro_p27_ki10_ki13_string_ops.rdy

### KI-11 — dict printing/iteration is hash-ordered, not insertion-ordered (FIXED 2026-10-26 — P2-8)
- `print(d)` after a,b,c inserts -> `{'c': 3, 'a': 1, 'b': 2}` (hash order)
- Python 3.7+: insertion order. Breaks any diff-test that prints dicts and
  any user code relying on deterministic dict order.
- Repro: benchmarks/repro_p28_ki11_dict_order.rdy (replaces the
  stale probes/p18_printdict.rdy path, which no longer exists)
- FIXED (P2-8): compact insertion-ordered dict (CPython 3.7+ layout).
  entries is a dense array in insertion order (holes compacted on
  rehash), a separate power-of-2 indices table serves hash lookup,
  and dictRehash preserves order by walking the old dense array.
  All iteration sites (print, json, keys/values/items, list(),
  update, polyglot bridges) walk the dense array, so order is
  insertion order everywhere: overwrite keeps the original
  position, delete preserves relative order, reinsertion appends
  at the end. Repro green on the MSVC build with full regression
  (suite 220, P23, P2E, fuzz parity) before landing.

### KI-12 — int64 overflow silently produces 0, no bignum (RESOLVED 2026-10-26 — P2-9: wrap-around by design)
- `x = 2 ** 40; y = x * x` -> y prints `0` (expected 1208925819614629174706176).
- Silent wrap-to-zero is worse than an overflow error.
- Repro: benchmarks/repro_p29_ki12_int64_wrap.rdy (replaces the
  stale probes/p19_bigint.rdy path, which no longer exists)
- RESOLVED (P2-9) — design decision: rudy ints are int64 and
  overflow WRAPS two's-complement style (C/Go/Java mainstream
  semantics); it never follows C's undefined-behavior rules.
  Every formerly-UB site now defines the wrap explicitly:
  OP_ADD/SUBTRACT/MULTIPLY inline fast paths, OP_NEGATE,
  OP_ADD_INT_1 / OP_SUB_INT_1 / OP_SUB_INT_2, the int branches in
  vmExecuteSubtract/Multiply, the fused add helper, vmExecutePower's
  square-and-multiply loop, compile-time folding (+,-,*), and
  INT64_MIN // -1 (now INT64_MIN by the wrap rule, in both the
  interpreter fast path and vmExecuteFloorDivide; the fold side was
  already guarded by KI-15). JIT traces wrap in hardware (defined)
  and side-exit floor-div to the interpreter, so traced and
  untraced results agree bit-for-bit. Bignum and an opt-in checked
  mode remain future options; abs(INT64_MIN) in the stdlib is
  noted as a related minor follow-up.

### KI-13 — relational comparison of strings raises TypeError (FIXED 2026-10-26 — P2-7)
- `"abc" < "abd"` -> TypeError E0201 "Operands must be numbers".
- Python compares lexicographically. Equality `==` on strings works.
- Repro: probes/p20_strcmp.rdy
- FIXED (P2-7): vmExecute{Greater,GreaterEqual,Less,LessEqual} compare
  strings with strcmp (UTF-8 byte order preserves code-point order).
  The fused condition-jump opcodes (FUSED_JUMP_OP) needed the same fix:
  their valuesEqual fallback judged every non-equal non-number pair
  "condition false" (e.g. `if "a" > "":` always took the else branch).
  The JIT trace simulator already rejects non-numeric compares, so
  compiled traces are unaffected. Repro:
  benchmarks/repro_p27_ki10_ki13_string_ops.rdy

### KI-14 — `range()` with negative step iterates zero times (FIXED 2026-10-25 — P1-8)
- **Resolution (P1-8, commit 0bf702c):** 3-arg for-range now picks the
  comparison direction from the step sign ((step<0) ? var>stop : var<stop),
  emitted from existing opcodes (JIT-safe, stack-balanced). Covered by
  benchmarks/repro_p23_range_floordiv.rdy.
- `for i in range(5, 0, -1)` runs 0 iterations (sum 0 vs Python 15).
- Repro: probes/p29_negrange.rdy

### KI-15 — `//` truncates toward zero when the dividend passes through unary
minus (FIXED 2026-10-25 — P1-8)
- **Resolution (P1-8, commit 0bf702c):** tryFoldBinary now floors `//` and
  `%` correctly (matching the runtime path) with an INT64_MIN/-1 guard; the
  old doc note that the literal path was correct was wrong - both paths
  truncated before the fix. Covered by benchmarks/repro_p23_range_floordiv.rdy.
- `(5 + -(30)) // 2` -> Rudy -12, Python -13 (floor).
- Constant/literal and binary-subtraction paths floor CORRECTLY:
  `-25 // 2` = -13, `b = 0 - 25; b // 2` = -13. Only the unary-minus result
  truncates: `-(6) // 9` = 0 (Python -1), `-(8) // 7` = -1 (Python -2),
  `-(15) // 8` = -1 (Python -2).
- Consequence: SILENT EXECUTION-PATH DIVERGENCE. In seed 1085 the condition
  `(-(8) // 7) == v18` is True under Rudy, False under CPython -> the two
  runtimes take different branches of the same program.
- Organic hits: 4/5 OUTPUT_DIFF cases (1021, 1154, 1171, 1380) reduce to
  exactly this pattern. Likely a neg-result type/tag feeding a C-style div.
- Repro: probes/q02_floordiv_runtime.rdy, out/fail_s1171.rdy line 75,
  out/fail_s1380.rdy line 79, out/fail_s1021.rdy line 64,
  out/fail_s1085.rdy line 40 (path divergence).

### KI-16 — `for-in` over a list of strings crashes (FIXED 2026-10-25 — Task 24, root cause)
- **Root cause (Task 24):** `emitConditionJump()` fused a trailing
  comparison by sniffing the LAST BYTE of the chunk. When an if-condition
  folded to a constant (`not (32 >= 31)` -> `[OP_CONSTANT <False>]`) and
  the constant's pool index numerically equaled a comparison opcode
  (False interned at index 45 == OP_EQUAL), the fusion rewrote the INDEX
  byte into OP_JUMP_IF_NOT_EQUAL + 0xff 0xff. The stream corrupted: the
  branch lost its condition, DEAD CODE executed at runtime (leaking its
  expression temporaries, +2 stack), and every later local slot shifted -
  the next for-in read garbage slots (`no method 'len'`, SIGSEGV, or
  hangs depending on freed-memory reuse). The def+bigif+v17 preamble in
  the minimized repro merely tuned the constant pool so False landed at
  index 45. Flaky in normal builds (pool layout shifts with tiny source
  changes); 100% deterministic under DEBUG_STRESS_GC.
- **Fix (tools/dev/patch_t24_ki16_condition_fusion.py):** the fusion is
  now offset-guarded (`current->lastCmpOffset`), set only immediately
  after a raw comparison is emitted and fused only while it is still the
  last byte. regen_s1122/t23_ki16_min: 20/20 clean (was 17x exit 70 +
  3x SIGSEGV); differential fuzz parity 100%; 220/220 suites green.
- seed 1122, exit code 70 (unhandled exception), line 128: `for v50 in v49`
  where v49 is a 1-element list of strings built via str concat.
- Python iterates fine. Repro: out/fail_s1122.rdy (line 123-131)

### KI-17 — TypeError crash (exit 70) in valid program near a range-loop (FIXED 2026-10-25 — Task 24, same root as KI-16)
- **Resolution (Task 24):** same emitConditionJump() constant-index/opcode
  collision as KI-16. regen_s1279.rdy now runs clean (rc 0) on the fixed
  binary; no separate fix needed.
- seed 1279, exit 70, "[0] line 178": `for v58 in range(1, 2, 2)` region,
  AI-Remediation hints operand-type error; twin program is valid CPython.
- Needs a minimal repro (reduce from out/fail_s1279.rdy). Feed P2-1.

### KI-3 UPDATE — the 0%-CPU mystery (RESOLVED 2026-10-26 — P2-10: unreproducible post memory tranches)
- Three campaign cases (1140, 1300, 1334) HANG rudy on programs CPython
  completes. Live diagnosis on 1334: rudy.exe stays ALIVE at ~10 MB RSS,
  0% CPU -> a genuine BLOCK/deadlock, NOT a crash dialog and NOT OOM.
- 1334 also organically rebuilds the KI-3 trigger: lines 116-119 double a
  string in a loop up to ~141k chars (`v48 += (v48 * 2).lower()` x4) — the
  same size zone where KI-3 first appeared (N=100k). Rudy printed output
  up to the near-end of the program, then froze in a silent tail region.
- Action: bisect out/fail_s1334.rdy / 1140 / 1300 to a minimal hang repro;
  check for a blocking syscall/GC interaction (10 MB flat, 0% CPU).
- RESOLVED (P2-10, 2026-10-26): could not reproduce on the current
  build. The organic trigger (v48 doubling to ~141k chars via
  `v48 += (v48 * 2).lower()` x4, then a >64KB stdout region) completes
  in 1.2 s with exit 0 on every sink tested (file, /dev/null, pipe);
  the old fail_s1140/1300/1334 case files no longer exist; two fresh
  fuzz campaigns (seed 2000 n100, seed 3000 n60, --timeout 30) ran
  160 programs with ZERO timeouts and 100% CPython parity. Diagnosis:
  the alive / 0%-CPU / flat-RSS signature matches a Windows heap-lock
  deadlock, the classic downstream symptom of the double-free/UAF
  class the KI-27 memory tranches eliminated (dictSet:586 x13,
  adjustDictCapacity x9, interning, container rooting: T26 71e63d8,
  T33 e1c9ed9, T34 238fca9, plus the P2-8 compact dict). KI-3's
  separate super-quadratic concat scaling stays PARTIALLY FIXED as
  documented above (lazy hashing, P1-7). Kept probe:
  benchmarks/repro_p30_ki3_hang_probe.rdy. Observation protocol for
  future sessions: run large-output programs with stdout redirected
  to a file, never through an interactive tool-capture pipe, before
  declaring a hang.

### KI-18 — stale method caches after class monkey-patching (NEW, FIXED in P1-3)
- The shared 1-entry `lastGetProp*` memo and the 4-slot `picTable` were never
  invalidated when a class method table mutated (`OP_METHOD`, `A.m = f`,
  reflect `setattr`, inheritance `tableAddAll`). Repro (pre-fix): call
  `a.m()` once, then `A.m = m2`, then `a.m()` again -> Rudy silently returned
  the OLD method's result (printed `1 1`; Python prints `1 2`).
- Also latent-GC-unsafe: memo/PIC values were never rooted in `markRoots()`.
- FIXED in P1-3: all method resolution now routes through a generation-guarded
  monomorphic cache (`MicMethodEntry vm.micMethods[512]`, key = (class,
  interned name), valid iff `entry.gen == vm.methodGen`); every mutation site
  bumps the generation (`defineMethod`, SET-property on a class, inherit,
  reflect setattr). The same repro now re-resolves the rebound method
  deterministically — it then surfaces the KI-19 arity convention error
  (consistent with the cold path) instead of a silent stale value.
- GC hardening included: `markRoots()` now roots micMethods plus the legacy
  memo/PIC entries.

### KI-19 — functions assigned to class attributes don't get the method-calling convention — FIXED (P2-2f)
- Rudy compiles class-body `def m(self)` with arity 0 (implicit receiver in
  frame slot 0) but a top-level `def m2(self)` with arity 1 (self is a normal
  parameter). A callable assigned to a class attribute (`B.m = m2` /
  `setattr(B, "m", m2)`) keeps the function convention, so:
  - `b.m()`   -> invoke passes 0 args -> "Expected at least 1 arguments but
    got 0" (exit 70).
  - `f = b.m; f()` -> GET does return a bound method (`print(b.m)` shows
    `<bound method m2 of <B object>>`) and explicit `m2(b)` works, but the
    bound call lands in `vmCall(m2, 0)` -> same arity error.
- Python: `B.m = m2; b.m()` -> 2. Repro: `benchmarks/repro_ki19.rdy`
  (FIXED in P2-2f: the script now runs to completion and prints
  `ki19_result = PASS`; it still exits 70 on builds older than the fix).
- Fix (P2-2f): `ObjFunction` gained an `includesSelf` flag (false only for
  TYPE_METHOD/TYPE_INITIALIZER, so class-body methods are untouched).
  Every dispatch site that reaches a plain function through an instance —
  the bound-method case of `callValue`, `invoke()` field scan / MIC / MRO,
  `invokeFromClass`, MIC dispatch, the varargs path, and
  `vmInvokeCallable` — pushes the receiver one extra time so it becomes
  the formal self parameter (`argCount + 1`; slots[0] stays the callee
  slot). Instance-attribute GET stays unbound (Python parity). Known
  limit: keyword-calling a plain function through an instance
  (`b.m(x=1)`) is not yet adapted (kw path untouched).

## KI-20 — copy/deepcopy silently dropped attributes beyond the 4th field — **FIXED**

- Symptom: `copy.deepcopy(obj)` on an instance with more than 4 fields
  returned a copy missing every table-mode field. The define path routed
  fields 5+ into `instance->fields` (the inline fast path capped at 4), but
  the copy/deepcopy loops only carried the inline array — attributes 5..N
  vanished without an error. Same silent loss in `copy.copy`.
- Repro: 10-field instance -> deepcopy -> read field 5..10 (see
  `_smoke` history in the P1-4 session; now covered by the
  `attribute_wide`/`instance_create` bench correctness tokens plus the
  07/09/25/41 OOP examples).
- Fix: landed together with P1-4 — the copy loops go through
  `instanceDefineField()` (exact-fit storage) and the new
  `copyInstanceTableFields()` carries table-mode overflow entries across.
  Patches: `tools/dev/patch_p1_4_shapes.py`, `tools/dev/fix_p1_4_tableset.py`.

## P1-4 — hidden-classes-lite for instance attributes — **LANDED (step 1)**

- What changed: `ObjInstance` embedded a fixed `fieldKeys[64]` +
  `fieldVals[64]` blob (~1.6KB per instance) plus a hash table, while the
  define path only ever used the first 4 slots. Storage is now exact-fit
  heap arrays (`fieldKeys`/`fieldVals`/`fieldCap`) grown on demand through
  the new `instanceDefineField()`; the inline threshold rose 4 -> 64 and the
  hash table remains as dictionary mode beyond that. The Namespace
  kwargs/dict constructor paths route through the same helper (they used to
  SILENTLY DROP attributes past 64 — now they fall back to the table).
- Numbers (RTX 3070 Ti, commit b649fdb5): `attribute_wide` (10-field hot
  get/set) 11.7 ms vs CPython 27.6 ms (**Rudy 2.36x**) — pre-P1-4 those
  accesses hit the hash table. `instance_create` ~51 ms vs CPython ~49 ms
  (near parity; the Oct-22 root binary measured ~54-55 ms, but that binary
  also predates P1-3 MIC, so the isolated representation win is smaller
  than the delta). Headline is memory: a 2-field instance now costs ~80B of
  field storage instead of ~1.6KB (20x less). `attribute_heavy`
  (2 fields) unchanged, as expected — the scan it relies on is untouched.
- Descope note (transition tree / per-site property IC): full V8-style
  hidden classes were deliberately NOT implemented. Rudy's stated parity
  target is CPython, which itself uses shared key layouts rather than
  transition trees; the exact-fit layout preserves every member name, so
  all 13 files touching instance fields compile unchanged, and per-site
  shape-guarded ICs stay available as a P2 follow-up on top of the P1-3 MIC
  infrastructure. Semantics fully preserved: differential fuzz parity
  unchanged (98.0% on seeds 1000 and 5000, failures = pre-existing KI-15
  class only), OOP examples 07/09/25/41 green, GPU repros ki1b/ki7 PASS,
  example 140 "ALL MODULES VERIFIED".
- GC safety: grow relies on the collect-before-realloc ordering (the
  instance keeps pointing at the old, reachable arrays until the new
  pointers are stored); deepcopy roots freshly deep-copied values on the VM
  stack across the grow; the instance free path releases both arrays;
  `nightly_bench.py` gate PASS on the new binary.

## P1-6 (LeakSanitizer) — coordination session (2026-10-24)

- Author-side infra now owns the LSR story permanently: `fuzz/build_leak.sh`
  + `fuzz/leak_driver.c` / `leak_driver_cli.c` / `leak_driver_rmdl.c`
  (deterministic one-process-per-snippet probes), `fuzz/lsan.supp`
  (2 measured rules), and the ci.yml `asan` job running the full 219-suite
  with `detect_leaks=1`.
- Static ownership audit of the companion-vocab class at this HEAD
  (0425984): every primary path is correct - engine eager ctx keeps
  `ctx->vocab` and `rmdlTransformerFree` releases it (ai_rmdl_engine.c:781);
  the `to_gguf` / `to_mlx` export paths free their `rmdlVocabLoad` result
  with no early return in between; `rmdlTransformerCreate` tracks every ctx
  in the VM registry and both `initVM()` and `freeVM()` drain it via
  `closeVmResources()`; `rmdlVocabFree` covers id_to_token + entries +
  merges.
- One real leak found & fixed in this session: the GGUF->RMDL converter
  (`src/ai/ai_gguf_converter.c`) parsed the companion vocab via
  `rmdlVocabParseFromGguf` (~line 420) but only freed it on the happy path
  after serialization - the conversion-buffer allocation-failure exit
  (~line 554) stranded it (LSan-visible orphan, same suppression class).
  Patch: `rmdlVocabFree(vocab)` on that exit path (+4 lines). Build
  Release OK; `testModelExportAndInferenceSuite` (10.8s) and
  `testDistillRetrainSuite` PASS on the rebuilt binary.
- The `leak:rmdlVocabParseFromGguf` suppression is NOT removed: live LSan
  verification is still required before the rule can go.
- CI BLOCKER (found while trying to verify live): GitHub Actions billing
  failed ("recent account payments have failed or your spending limit
  needs to be increased") - no workflow on this repo has started since
  2026-10-24 ~06:41Z, including the ASan/LSan suite, the bench nightly
  gate (P1-2) and the differential fuzz nightly (P1-5). Owner action
  needed in Settings > Billing & plans before the P1 exit gate ("LSR
  permanently green") can be re-verified in CI.
- Suppression-removal recipe (when CI is back): trigger the asan job; if
  the ~1.9KB / 5-object rmdl orphan class is gone, delete the TEMPORARY
  rule from `fuzz/lsan.supp`; if it survives, the LSan stack in the job
  log names the exact owner context to pin next.


## KI-21 — elem-math on a `.to("cuda")` tensor with freed host buffer segfaults — **FIXED** (found 2026-10-25, fixed same day in P2-2e)

- Symptom: `q = torch.randn([2, 4, 8]).to("cuda"); r = q * 0.3` (or any
  elementwise mul/add) crashes with SIGSEGV when the host mirror was
  freed by the device move; ops fed through wrappers with a KI-7 mirror
  refresh (norm/linear/sdpa) are unaffected.
- Workaround: materialize once after the move — `w = q.sum().item()` —
  which re-allocates the host buffer (`cudaTensorSyncToHost`).
- Found while writing `repro_p22d_residency_budget.rdy`; reproducible on
  HEAD (85a7f01+P2-2d) with residency DISABLED, so it is not a P2-2d
  regression. Fix direction: elem-math native should dispatch on
  `onGpu && gpuPointer` without dereferencing `data`.
- **Fixed in P2-2e:** autograd scalar/binary elementwise ops now dispatch
  to `cudaElemMathForward`/`cudaElemBinaryForward` when inputs are device
  tensors (new kernel op codes: 13-18 scalar add/sub/mul/div/rsub/rdiv,
  8-11 binary arithmetic); the CPU fallback materializes a freed host
  mirror via `cudaTensorSyncToHost` first. Broadcast-shaped binary ops
  stay on the CPU path (device broadcast kernels are not provided).
- Repro: `repro_p22e_ki21_ki22_device_ops.rdy`.

## KI-22 — `F.flash_attention_2` native segfaults on device tensors — **FIXED** (found 2026-10-25, fixed same day in P2-2e)

- Symptom: `F.flash_attention_2(q, k, v)` (2D or 3D, with or without an
  explicit `is_causal`) crashes with SIGSEGV in the native wrapper;
  `F.sdpa` with identical tensors works and is bit-stable.
- The crash is independent of P2-2d (residency disabled). The C-level
  `cudaFlashAttention2Forward` delegation to `cudaSDPAForward` is
  unaffected — only the script-facing native entry crashes.
- **Root cause (P2-2e):** the native read `q/k/v->data` unconditionally.
  On tensors moved with `.to("cuda")` the host mirror is freed, so the
  "every call" crash actually happened only for device tensors — host
  tensor calls were always fine (verified by variant battery on HEAD).
- **Fixed in P2-2e:** shape validation (q/k/v must match; a mismatch is
  now a clean runtimeError instead of a silent OOB read for short k/v)
  and a device route through `cudaSDPAForward` when any input is on the
  GPU (covers the P2-2d auto-pin path too).
- Repro: `repro_p22e_ki21_ki22_device_ops.rdy`.

## KI-23 — one-line `if` with a false condition silently skips the rest of the script — **FIXED** (found 2026-10-25 during P2-2e verification)

- Symptom: `if 1 == 2: print("no")` followed by any statements — the
  statements after the one-line if were never executed and the script
  ended with exit code 0 (no error). One-line if with a TRUE condition
  worked, which masked the bug in earlier ad-hoc tests.
- Root cause: `block()`'s one-line suite loop relied on
  `check(TOKEN_NEWLINE)` to stop, but `expressionStatement()` consumes
  the line's trailing NEWLINE — so after the first suite statement the
  loop kept compiling the FOLLOWING lines' statements into the
  then-branch (confirmed by `--disassemble`: the trailing statement sat
  between the false-jump and the else-jump). A false condition jumped
  past all of them.
- **Fixed in P2-2e:** the one-line suite stops as soon as the parser
  crosses to another source line (`parser.current.line` guard);
  same-line ';'-separated statements still belong to the suite. The
  indented-block path is untouched.
- Repro: `repro_ki23_oneline_if.rdy` (pre-fix: silent exit 0 with no
  output; post-fix: `KI23-ALL-PASS`).

### KI-24 — byte literals compare unequal to strings and report type "object" (FIXED 2026-10-25 — Task 28)

- Symptom: `b1 = b"hello world"; b1 == "hello world"` -> False and
  `type(b1)` prints `object` (not `bytes`), so the byte-literal section of
  `tests/test_suite_syntax_ext.c` (#43) raises "FAIL: b1 byte literal" and
  that suite cannot finish green. The `to_bytes` / `bit_length` /
  `encode` / `decode` checks in the same section all pass.
- Note: CPython also returns False for `b"..." == "..."`, so the
  comparison itself may be correct-by-parity; the missing `bytes` type
  name and the stale test expectation (written expecting string
  coercion) are the real problems. Pre-existing since the byte-literal
  landing (17e8b38); NOT a P1-7/P2-2f regression.
- Fix direction: register the `bytes` type name for `type()`, then
  reconcile test #43 with CPython semantics (`b1 != "hello world"` is
  True; compare via `b1.decode()` instead), and add the full suite to the
  regression gate once green.
- **Resolution (2026-10-25, Task 28):** `type()` now reports `bytes`/
  `bytearray` and `len()` accepts both (`builtin_core.c`). A new
  `OBJ_BYTES` branch in `callObjectMethod` provides `len`/`length` and
  `decode(codec='utf-8')` with strict UTF-8 validation
  (`builtin_methods.c`). `str.encode()` now returns real bytes (it was a
  no-op stub returning the receiver, so the old encode/decode roundtrip
  check was vacuous), and `int.to_bytes()` now returns real bytes (it
  built a raw `ObjString`). Test #43 was rewritten to CPython semantics:
  `b"..." != "..."`, decode-based comparison, `type()`/`len()` checks,
  and a `to_bytes` little-endian content check. Verified: full suite
  219/219 green under ASan+LSan (leaks identical to baseline
  586,119B/482); differential fuzz n=100 seed=1000 unchanged vs baseline
  (only {1021, 1085}, the KI-9 `//`-unary-minus family). Remaining
  known gaps, deliberately out of scope: `str.decode()` is still accepted
  as a no-op on strings (kept for compatibility); bytes indexing and
  iteration are not implemented.

## KI-25: DEBUG_STRESS_GC build segfaults at startup (FIXED 2026-10-25 - Task 30)

Root cause (proven by an ASan+stress build): the builtin-registration pass -
`registerBuiltinOsSys`'s "name"/"sep" family and every other `registerBuiltin*` -
builds its table keys and values as plain C locals:
`tableSet(&mod->globals, copyString("name", 4), ...)`. No GC root covers those
objects until the owning table stores them, so the forced collection inside
`tableSet`'s `adjustCapacity` swept the in-flight key (heap-use-after-free in
`findEntry`, then SIGSEGV while the VM was still "idle or pre-initialization").
Normal builds never trip this: `nextGC`'s 4MB floor keeps major GCs out of the
boot phase - only the DEBUG_STRESS_GC hook fires there. The hook predates the
v7.181.1 source reshuffle, but the mode was never built, so the hazard slept.

Fix (`tools/dev/patch_t30_ki25.py` + `_v2`): a depth-counted suppression
window for the stress hook - `rudySuppressStressGc()` at `initVM()` entry,
re-armed by the first `interpret()` call, the single entry for user code
(script files, -c/-e, REPL lines, init scripts, suite programs). The window
covers the whole C-side boot (builtin registration, `setupSysModule`'s
sys.argv / sys.orig_argv / sys.path construction, cli_init, argument
staging); all pre-interpret staging was audited to be plain-C or GC-rooted,
so the boundary is safe for repeated programs. Normal builds are unaffected
(the guarded call only exists under DEBUG_STRESS_GC).

Gates: stress builds boot and run - trivial script, the 400k-iteration
stress_a program, the r1-r10 trace matrix and the r10 GC-churn coexistence
all byte-identical; `testTraceJitSuite` 100% PASS under native-stress with
the JIT live AND under ASan+stress+LSan (the GRAND_PLAN 6.1 stress-GC
acceptance is now met by the real gate, no substitution needed).

## KI-27: Runtime construction windows hold unrooted C temporaries (CLOSED 2026-10-26 - Tasks 33-34: stress battery 220/221, phantom only; tranches 1-5 landed)

With KI-25 fixed, DEBUG_STRESS_GC runs - and immediately earns its keep.
Several runtime paths create an object, link it into `vm.objects`, and only
root it later - or build fresh table/dict keys as C locals and pass them
straight into `tableSet`/`dictSet`, whose growth or write-barrier can force a
GC that sweeps the not-yet-stored argument. One class, many call sites:

- `exceptions.c baseExceptionInit` - the "args"/"message"/"__notes__"/
  "__cause__"/"__context__" keys (and the message value) were unrooted; every
  raised exception with a message hit this under stress, and the trace-jit
  T4 div-by-zero scenario failed silently (res=0: the raise lost the
  exception mid-propagation). FIXED (Task 30, v3+v4).
- `exceptions.c vmRecordTraceback` - per-frame "file"/"line"/"name" dict
  keys/values and the final "__traceback__" key. FIXED (Task 30, v4).
- `vm_core.c raiseException` - the incoming exception from
  `newExceptionInstance` was unrooted while `vmRecordTraceback` allocated the
  traceback; the forced GC inside the first `dictSet` freed the exception
  itself (native: silently lost; ASan: heap-use-after-free in `hashValue`).
  FIXED (Task 30, v4 - push at raise entry; both exit paths reset the stack,
  so no balanced pop is needed).
- `object_core.c newClass` - `klass->mro` is allocated after the class is
  linked into `vm.objects` but before any root reaches it; a forced GC there
  sweeps the half-built class (suite 184 under stress). FIXED (Task 30, v3).
- `ai_model_format.c` - 62 `dictSet` call sites passed fresh `keyStr`/
  `copyCString` keys and values. This class bites NORMAL builds too through
  plain GC timing: `testModelExportAndInferenceSuite` was red on the pre-fix
  control build (heap-use-after-free in `gcWriteBarrierSlow` via
  `parseModelMetadata`, identical without any Task-30 change). FIXED (Task
  30, v5+v6): a `dictSetRooted` helper for single-fresh sites and a
  `DICT_SET_SS` macro (create-push the key FIRST, then build the value) for
  the 20 double-fresh sites where C's argument evaluation order left the
  first key unrooted during the second `keyStr`'s interning `tableSet`. The
  suite is green again under normal ASan.

### Task 31 (2026-10-25): the systematic audit ran; the class is real, wide,
and now largely paid down

A static sweep (tools/dev/sweep_t31_ki27.py, kept as a dev tool) enumerated
the whole surface: 919 both-fresh `dictSet` call sites (key AND value
expressions allocate), 1317 fresh-key-only sites, and 469+ unrooted C-local
construction windows across src/. Layers landed (all uncommitted for review,
`tools/dev/patch_t31_ki27_layer*.py`):

- **Central rooting (the systemic fix)**: `dictSet`/`tableSet`/`setSet`/
  `listAppend`/`listInsert`/`writeValueArray` now root their key/value around
  exactly the growth reallocation, and `gcWriteBarrierSlow` brackets its
  remembered-set-overflow `collectGarbage()` - zero steady-state cost (the
  pushes only run on the amortized-rare growth path). Covers every
  fresh-key-only site without touching call sites, and makes string
  interning (`copyString`'s internal `tableSet`) self-safe.
- **`allocateObject` fresh-path zeroing**: the freelist path always
  `memset(0)`ed recycled objects but the fresh path did not - breaking the
  zeroed-object invariant every push-early constructor relies on. This was
  the REAL root cause of the suite-184 "wild pointer seeded upstream"
  mystery: `newClass` (tranche 1) pushed the class before assigning
  `mro`/`mroCount`/`initializer`, and a GC in the mro allocation blackened
  the half-built class with recycled-heap garbage - nondeterministic by heap
  history, which is why it dodged every bisect. `newClass` now also assigns
  all fields before the push.
- **856 both-fresh `dictSet` sites converted** to the already-proven
  `dictSetByCString` (literal keys) across 79 files (mechanical transform,
  `patch_t31_ki27_layer2.py`), plus key-first rooting for the 7
  variable-key sites (ai_training state_dict, FSDP sharding/schedule,
  enterprise JSON parser, node process.env).
- **Proven-path windows**: `nnBatchNorm1dNative`/Dropout/BatchNorm forward
  tensor rooting; `vmExecuteInherit` installs the (bases, baseCount) pair
  atomically (the old order assigned the count first, so a GC in the bases
  allocation blackened `(bases=NULL, baseCount=N>0)` - SEGV at address
  zero) and `calculateMRO` shrinks the count before swapping the pointer;
  the generator call path copies the slot window into raw memory BEFORE
  creating+rooting the generator (the old order wrote `gen->frameSlots`
  into a swept generator); `callValue`'s `__call__`/`forward` lookup keys;
  `vmExecuteImport`'s synthetic parent name and the `__file__` key;
  `vmExecuteCallKw` parks the popped kwargs dict in a VM-slot root
  (`vm.kwCallDict`, marked unconditionally like `lastTraceback`, bounded
  retention of the most recent dict); and the multi-allocation constructors
  `newRegexMatch`/`allocateBytes`/`allocateByteArray`/`newRecordDef`/
  `newRecord`/`newRingBuffer` bracket their payload allocations.

Measured (ASan+stress, per-suite battery, identical protocol):

- Pre-T31 control (`rudy30_stress_asan`): **0/220 suites pass** - every
  suite in the corpus crashed under stress; the two known evidence sites
  were just the tip.
- T31 tree: **169/220 pass**, including the two evidence suites (184 green
  x8 runs, model-export green). 51 suites still fail; **zero regressions**
  (every remaining failure also fails on the control; normal-mode battery
  unchanged at 220/220 functional, fuzz n=100 at 100/100 parity, JIT
  bench 112ms = baseline).

Remaining long tail (deterministic per-suite windows, evidence captured in
`build/zai/t31_s3_<suite>.log`): constructor-style natives holding fresh
tensors/objects in C locals across later allocations - the same shapes fixed
above, in `nn_extra.c`/`nn.c` (the `nnBatchNorm1dNative` siblings),
`autograd_ops.c`, `torch_*_ops.c`, `object_tensor.c` callers, the web/
enterprise/polyglot module builders, and a `builtinNext` iterator path.
The fix discipline is established and mechanical (root each fresh local /
convert to `dictSetByCString`); the sweep tool enumerates the candidate
sites per file. Expected effort: one focused session with the
stress-battery loop as the oracle.

### Task 25 (2026-10-25): tranche 3 - the six ASan-evidenced failure suites fixed; battery 169 -> 180/220

Full-battery rerun (same protocol, `build/zai/t25_b_<suite>.log`):

- `newNative` roots the ObjNative across its name interning (`copyString`
  allocates -> GC may run). This one fix also freed suites 51/147/148/152/160
  (stdlib-registration paths one GC tick away from the same UAF).
- `optimAdamNative` roots the fresh exp_avg/exp_avg_sq tensors across the
  paired allocations (suite 207; `optimAdamWNative` delegates to it).
- `blackenObject`'s ring-buffer case skips a NULL buffer (`newRingBuffer`
  sets capacity before allocating the buffer; a GC inside that allocation
  used to mark `NULL[i]` - SEGV at zero page, suite 209).
- LSan suppression `leak:libpython3` via `__lsan_default_suppressions()`
  in the test runner: the python-bridge suites' ~580 KB "leaks" are
  CPython's own immortal interned-string/module-dict caches, not rudy
  allocations (suites 80/90/212).

Result: **180/220 suites clean under ASan+stress** (was 169/220); the
failure set strictly shrank (no suite regressed - the T25 ASan set is a
strict subset of T31's). Remaining tail: 38 suites with memory-error
windows (markRoots UAF family, `vmExecuteUnpackEx` SEGV,
`gcWriteBarrierSlow` UAF, `isObjType` UAF, ...) plus 2 assertion failures
(26, 77) - evidence per suite in `build/zai/t25_b_<suite>.log`, same fix
discipline.

### Task 32 (2026-10-26): tail tranche via evidence-driven remote session - 180 -> 202/220

A remote session re-ran the battery evidence extractor over
`build/zai/t25_b_*.log`, classified all 38 failing suites by freed-by /
allocated-by stacks, and landed rooting fixes at 30+ sites across 21 files
(`tools/dev/patch_t32_round1*.py`, `round2*.py`, `round3.py`):

- Push/pop VM-stack windows for fresh C locals spanning later allocations:
  `jsEvalJsx` (attrName/tagStr), `sqliteExecuteInternal` row shapes,
  `webAppFetch` finalResponse, `webContextDispatchMethod` json/text/html res,
  web_handlers jwt payload/varsDict, `reactHydratePageNative`
  htmlVal/jsonProps, `rnCreateDimensions` window/screen dims,
  `nnBitLinearNative` weight, `createReactNativeModule` API dicts,
  `ggufLoadNative` model, `OP_RAISE_FROM` instance+cause+key,
  `qjsBootstrapNodeEnv` module dicts, and the autograd chains
  (LatentWorldModel concat/h/delta, ComplexLinear matmul temps,
  MultiheadAttention Q/K/V/Kt/scores/attn/context).
- `dictSetByCString` conversions for both-fresh fresh-key sites:
  `qjsValueToRudy`, `parseHttpHeadersString`, `urlDecodeQueryNative` (x4),
  `prologQueryNative`, `wrapTestResponse`, `getOrCreateVarsDict`,
  semantic_ast_embed sStr pairs, and the `rStr`/`eStr` macro families in
  react_engine / audit_auto_heal / ai_autoheal_engine / e2e_runner
  (92 mechanical lines), react_server_actions action_id, web status/deny.
- `parsePathComponents` keeps its four results rooted until the caller
  pushes them; `rnCreateDimensions` holds its dims dicts until stored.

Measured (same battery protocol, per-suite `build/zai/t32_s_<suite>.log`,
full-battery `t32_fs_<suite>.log`):

- Stress-GC battery: **202/220 pass** (was 180/220; 22 suites fixed, zero
  regressions - every remaining failure also fails pre-T32; suites 26/77
  are flaky-LSan reports present in both the pre and post runs).
- Normal battery 220/220; differential fuzz n=100 seed=1000 at 100/100
  parity; no new LSan sources.
- Remaining 18-suite hard core: the SEGV trio (23 `vmExecuteUnpackEx`,
  46/48 `blackenObject:452`) plus cross-function windows (24 sqlite query
  result items, 85 pathlib caller, 128 intern-table key lifetime,
  162 webAppFetch sibling, 174/182 web jwt chain, 192 llama context,
  193/194 latent/complex forwards, 199 server-action registry probe,
  200 autoheal SEGV, 203 bpe/rmdl context, 210 generator yield
  double-free). These need full-dump per-suite analysis (freed-object
  allocation sites several frames deep); one more focused session with the
  battery as the oracle.

### Task 33 (2026-10-26): the hard tail closed - stress battery 219/221 (flaky pair + phantom only)

A second remote session (web agent over the MCP tunnel, concurrent with the
Superagent's tranche 4) picked up the 12-suite hard core with fresh per-suite
ASan evidence on the tranche-4 build (`build/zai/t33_r_<suite>.log`) and
closed it in six evidence-driven rounds (`tools/dev/patch_t33_ki27_4{b..g}.py`):

- **Central hole: the T31 container brackets rooted key/value but not the
  container itself.** A dict/list/set being built in a C local was swept by
  its own growth collection - UAF at `adjustDictCapacity:446`, or, when the
  freed object was recycled through the freelist, a silently orphaned
  320-byte entries array (the leak signature suites 162/174/182 carried).
  `dictSet`, `setSet` and `listAppend` now root the container across the
  growth path.
- Suite 23: `vmExecuteUnpackEx` roots the popped unpacked value across the
  `newList()`/`listAppend()` windows (the SEGV read a freelist-recycled list).
- Suite 85: `parsePathComponents` roots `*outName` (allocated first, never
  pushed - the only unrooted one of the four components).
- Suite 24: the sqlite SELECT/DELETE loops root each row value across
  `valueToStringAlloc`; the INSERT branch roots rowDict + tNameStr and
  builds each key first (C argument-evaluation window); the DELETE branch
  roots tNameStr across its whole WHERE loop (it was stored dangling into
  db->tables and crashed the next markTable walk).
- Suite 128: the tombstone test's raw C-side `Table` is invisible to the GC -
  its 40 fresh keys were swept by the next copyString and the resize walked
  freed keys. The test now keeps its keys alive for the table's lifetime.
- Suites 162/174/182: `appAddRouteWithMiddlewares` roots the fresh
  `_static_routes` dict across key interning (plus the central container fix).
- Suite 199: `reactDispatchActionNative` roots the `callRudyFunction` result
  across the response construction; the C-static `serverActionRegistry` is
  now traced from `markRoots` via a getter (pattern:
  `getHttpServerRouter`) so registered ids/closures cannot dangle.
- Suites 192/203: `modelDispatchGenerate` caches the default tokenizer in
  the (rooted) model dict - rooting it across the generate window and a
  perf win; the speculative runner roots its fresh prompt string; the
  export/assembly/serving test call sites root their fresh native args
  (evidence walked :796 -> :900 -> :944 -> test_request).
- Suite 210: `builtinNext` roots the generator across `run()` (OP_YIELD's
  `GROW_ARRAY` freed frameSlots mid-realloc); `builtinList` roots the
  iterator between `builtinNext` calls; the itertools constructors root
  fresh `instanceDefineField` keys and values (6 mechanical sites).
- Suite 200: `reactRunSelfHealingCycleNative` held its first/second-pass
  results in unrooted C locals across `rStr` windows - under stress the
  freelist recycled the dict silently (no ASan signal) and the convergence
  report ended with final_health_score < 100. Rooted; the onion then
  surfaced test_request's own window, fixed by:
- **react_reconciler.c carried 16 both-fresh `dictSet(rStr, rStr)` sites** -
  the one react file T32's rStr/eStr conversion missed (`rStr` is a plain
  `copyCString` alias). All converted key-first.

Measured (final tree, `build/zai/t33f_f_<suite>.log` / `t33n_<suite>.log`):

- Stress-GC battery: **219/221 pass** - the fail list is the flaky-LSan 26
  plus the phantom 221; every real suite is green (was 206/221 after
  tranche 4, 202/220 after Task 32).
- Normal battery **220/221** (phantom only); differential fuzz n=100
  seed=1000 100/100 parity; no new LSan sources.
- Bookkeeping: `loop10m --no-jit` measures 480-545 ms again (the T24
  per-op fprintf debug is gone from the tree; JIT 115-131 ms) - the no-JIT
  benchmark is meaningful again. CI runs still do not start jobs (account
  billing).

### Task 34 (2026-10-26): the battery is fully green - stress 220/221 with the phantom as the only fail

The last stress reds fell in one remote session, and one of them was not even a
source bug:

- **Suite 26 (`testBase64AndCsv`) - stack-overflow in `printCollectionValue`
  (`src/core/object_print.c:17`), output `['Bob', ['Bob', ['Bob', ...` to
  exhaustion.** `csvReaderNative` (`src/stdlib/builtin_text.c`) built the `rows`
  list and each `row` list as unrooted C locals across many allocation windows
  (`newList` per row, `copyString` per field). Under `DEBUG_STRESS_GC` every one
  of those allocations collects, so the containers were swept mid-build and the
  freelist recycled their slots - `row` aliased `rows`, the printed CSV became a
  self-containing list, and the recursive printer exhausted the C stack. The fix
  roots `rows` for the whole build and each `row` per iteration with the file's
  own proven push/pop pattern (4 anchors, CRLF-aware byte patch, idempotent:
  `tools/dev/patch_t34_ki27_text.py`). Deterministic green x6; the paired
  suite 77 (`testPolymorphicInlineCache`) re-verified green x6.
- **Suite 200 (`testFullstackReactUltimate`) - a stale-object ghost, not a
  regression.** The failing assertion was `final_health_score == 100.0` with no
  ASan/LSan signal (the Task 33 "silent freelist corruption" signature), but
  `react.self_heal` called from RUDY was correct while only the C-to-C call
  through `run_self_healing_cycle` corrupted - and recompiling
  `audit_auto_heal.c` made the bug vanish (heisenbug). The real cause: the
  staged stress binary still carried **pre-Task-33 objects** for
  `src/runtime/vm.c`, `src/tooling/audit_auto_heal.c` and
  `src/web/react_reconciler.c` (sources had moved on without recompiles; the
  ASan build held 6 more stale objects: `builtin_core`, `memory`,
  `vm_ops_collections`, `ai_generation`, `builtin_stdlib_itertools`,
  `react_reconciler`). An object-freshness sweep (`cmp` of a fresh compile
  against every staged `.o`) found them; after rebuild+relink suite 200 is
  deterministically green. **Gate-discipline lesson: incremental gate builds
  must verify object freshness, or a stale binary will burn a session on
  phantom regressions.**
- **Re-verified full gates on the cleaned binaries**: stress battery 220/221
  (fail list: the phantom 221 list entry only - the first battery in which
  every real suite 1..220 is green), normal battery 220/221 (phantom only),
  differential fuzz n=100 seed=1000 = 100/100 parity 100% (CLI rebuilt with the
  patched `builtin_text.c`).

Evidence: `build/zai/t34_f_*.log` (stress per-suite), `build/zai/t34_n_*.log`
(normal per-suite), `build/zai/t34_post_*.log`, `build/zai/t34_s200_*.log` /
`t34_c200_*.log` / `t34_r192.log` (isolation + control runs), harness +
instrumented probes in `build/zai/t34_*.sh`. KI-27 tranches 1-5 complete; the
only remaining battery noise is the pre-existing phantom 221 list entry.

## KI-26: testDoctorDiagnostics suite run hangs in the current environment (FIXED 2026-10-25 — Task 24, not environmental)

Both the pre-P3-1 control binary (build/zai/asan28, which passed 219/219 at
Task 28) and any new build hang in `testDoctorDiagnostics` while spamming
"Can't use 'continue' outside of a loop" - i.e. the hang predates the trace
JIT and is not reproducible from code state alone (same binary + same
examples/ tree passed 24h earlier). Full-suite results in this window are
therefore reported as "178 suites PASSED, 0 FAILED, parity identical with
control" rather than as a whole-suite pass. Repro: `rudy_test
testDoctorDiagnostics` (WSL); investigate the doctor's toolchain probes and
the frontend WIP state.
- **Resolution (Task 24, commit 9f4d311 + the KI-16 session):** the hang
  was NOT environmental. `rudy doctor`'s project audit compiles every
  .rdy under the repo (depth<=4, untracked fuzz artifacts included); one
  untracked Task-23 ddmin artifact (fuzz/differential/out/t23_dd.rdy,
  a stray top-level `continue`) hit a parser non-progress loop:
  statement() dispatches break/continue via check(), the outside-a-loop
  error path returned WITHOUT consuming the token, and synchronize()
  bailed instantly on previous==DEDENT - the same token re-dispatched
  forever, printing ~6.8M identical diagnostics (GB-scale logs).
  Fixed in 9f4d311 (advance() in both error paths); the doctor suite
  and the full 220-suite run are green since. The ddmin artifact has
  since become the KI-16 regression input.

## KI-28 — compiler attributes `def` statements to the line after their body — **FIXED** (Task 37)

- Disassembling `def f():\n    return 5\nx = f()\nprint(x)\n` showed the module chunk's `OP_CLOSURE <f>` tagged line 3 (the next statement's line), not line 1: the def-statement emit happens after the nested function body was compiled, so the parser's current token had advanced. Consequences: breakpoints on the `def` line bound to the following statement's chunk position, DAP stack frames inside module code reported the shifted line, and error positions for hoisted definitions were offset.
- Repro: `rudy --disassemble _probe.rdy` on the 4-line file above (first STEP_IN stop was line 3, documented in docs/debugger.md).
- Fix (Task 37): explicit-line emit variants `emitByteAtLine` / `emitConstOpAtLine` (compiler_core.c, declared in compiler_internal.h; writeChunk keeps one line int per byte so out-of-order lines are safe). `function()` and `lambdaExpression()` capture the def/lambda keyword line at entry (parser.previous is the name/keyword token on every call path) and stamp `OP_CLOSURE` + its upvalue bytes with it; the three class-body method paths and the kept `method()` helper stamp `OP_METHOD` with the method-name line. `OP_CLASS` was already emitted before the class body (correct). `OP_DEFINE_GLOBAL` after a def keeps the natural post-body line, so call-line arrival timing is unchanged. DAP selftest t5 first STEP_IN stop re-baselined 3 -> 1. Verify oracle: `python tools/dev/verify_t37_ki28.py` (def/method/lambda disasm probes).
