#!/usr/bin/env python3
"""P1-3 docs: opcodes.md MIC note, KNOWN-ISSUES KI-18/KI-19, README refresh,
KI-19 repro file, probe cleanup. Exact-match, idempotent, atomic."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

edits_done = []
misses = []


def read(p):
    with open(p, "rb") as f:
        return f.read()


def write_atomic(p, data):
    tmp = p + ".patchtmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, p)


def sub(path, old, new, label):
    p = os.path.join(ROOT, path)
    data = read(p)
    new_lf = new.encode("utf-8")
    new_crlf = new.replace("\n", "\r\n").encode("utf-8")
    if new_lf in data or new_crlf in data:
        edits_done.append("SKIP (already applied): %s" % label)
        return
    old_lf = old.encode("utf-8")
    if old_lf in data:
        data = data.replace(old_lf, new_lf, 1)
        write_atomic(p, data)
        edits_done.append("OK: %s" % label)
        return
    old_crlf = old.replace("\n", "\r\n").encode("utf-8")
    if old_crlf in data:
        data = data.replace(old_crlf, new_crlf, 1)
        write_atomic(p, data)
        edits_done.append("OK (crlf): %s" % label)
        return
    misses.append("%s: %s" % (path, label))


# ---------------------------------------------------------- opcodes.md ----
sub(
    "docs/opcodes.md",
    """| `OP_CALL_METHOD`  | u8 argc  | `..., obj, name, args... -> ..., result` | Dynamic-dispatch method call. |

## 9. Exceptions""",
    """| `OP_CALL_METHOD`  | u8 argc  | `..., obj, name, args... -> ..., result` | Dynamic-dispatch method call. |

Method dispatch on these opcodes is served by a generation-guarded monomorphic
inline cache (P1-3): `MicMethodEntry vm.micMethods[512]`, keyed by (class,
interned method name), valid while `vm.methodGen` is unchanged. Every
class-method-table mutation (`OP_METHOD`, attribute set on a class,
inheritance, reflect `setattr`) bumps the generation, so redefined methods are
picked up on the very next access. Instance-field access is intentionally NOT
cached: the `ObjInstance` fast array holds at most 4 fields (an inline
pointer-compare scan, already optimal at that size) and overflow fields live
in a hash table.

## 9. Exceptions""",
    "opcodes.md: MIC note",
)

# ----------------------------------------------------- KNOWN-ISSUES.md ----
sub(
    "benchmarks/KNOWN-ISSUES.md",
    """- Action: bisect out/fail_s1334.rdy / 1140 / 1300 to a minimal hang repro;
  check for a blocking syscall/GC interaction (10 MB flat, 0% CPU).""",
    """- Action: bisect out/fail_s1334.rdy / 1140 / 1300 to a minimal hang repro;
  check for a blocking syscall/GC interaction (10 MB flat, 0% CPU).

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

### KI-19 — functions assigned to class attributes don't get the method-calling convention (NEW, OPEN, feed P2-1)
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
  (expected to exit 70 until fixed — the file documents the bug, the last
  line is the failing call).
- Fix direction (P2-1): bind the receiver as the self argument for callables
  reached through instance GET/INVOKE whose function arity expects it
  (descriptor-style adaptation), or normalize the arity convention at method
  definition time. Either way, add the parity case to the P1-5 grammar.""",
    "KNOWN-ISSUES.md: KI-18 + KI-19",
)

# --------------------------------------------------------- README.md ----
sub(
    "benchmarks/README.md",
    """| `method_call` | OOP method dispatch, `self` attribute traffic | `py_method_call.py` |
| `matmul_tensor` | tensor engine GEMM (32x32 x2000; see KNOWN-ISSUES) | `py_matmul_tensor.py` |""",
    """| `method_call` | OOP method dispatch, `self` attribute traffic | `py_method_call.py` |
| `method_call_poly` | 3-class polymorphic dispatch fan-out (P1-3 MIC) | `py_method_call_poly.py` |
| `attribute_heavy` | instance attribute read/write churn, 2 fields | `py_attribute_heavy.py` |
| `matmul_tensor` | tensor engine GEMM (32x32 x2000; see KNOWN-ISSUES) | `py_matmul_tensor.py` |""",
    "README.md: registry rows",
)

sub(
    "benchmarks/README.md",
    """## Baseline (2026-10-23, rudy 7.256.1 post-KI-1/P1-7 build, RTX 3070 Ti)

| Bench | Rudy | CPython | Advantage |
|---|---|---|---|
| `fib27` | 17.3 ms | 27.3 ms | **Rudy 1.58x** |
| `loop10m` | 544.0 ms | 886.1 ms | **Rudy 1.63x** |
| `method_call` | 62.9 ms | 94.2 ms | **Rudy 1.50x** |
| `dict_churn` | 70.6 ms | 34.9 ms | CPython 2.0x |
| `string_build` | 287.6 ms | 31.8 ms | CPython ~11x |
| `matmul_tensor` | 12.9 ms | 6.3 ms | numpy 2.0x |

History: the pre-fix capture (same day) had `string_build` at 1721 ms
(~51x gap) and matmul silently broken at N>=64. Both fixed in the first
Grand Plan execution round — see KNOWN-ISSUES.md for the full record.""",
    """## Baseline (2026-10-24, rudy 7.256.1 post-P1-3 MIC build, RTX 3070 Ti)

| Bench | Rudy | CPython | Advantage |
|---|---|---|---|
| `fib27` | 16.1 ms | 24.5 ms | **Rudy 1.52x** |
| `loop10m` | 431.7 ms | 852.1 ms | **Rudy 1.97x** |
| `method_call` | 53.2 ms | 91.4 ms | **Rudy 1.72x** |
| `method_call_poly` | 37.2 ms | 63.6 ms | **Rudy 1.71x** |
| `attribute_heavy` | 62.0 ms | 129.2 ms | **Rudy 2.08x** |
| `dict_churn` | 74.8 ms | 33.2 ms | CPython 2.3x |
| `string_build` | 280.6 ms | 32.8 ms | CPython ~8.5x |
| `matmul_tensor` | 11.7 ms | 6.2 ms | numpy 1.9x |

History: the pre-fix capture (2026-10-23) had `string_build` at 1721 ms
(~51x gap) and matmul silently broken at N>=64. Both fixed in the first
Grand Plan execution round — see KNOWN-ISSUES.md for the full record.

P1-3 note (method caching): the 2026-10-23 baseline measured `method_call`
at 62.9 ms (1.50x); the generation-guarded MIC + OP_INVOKE fast path brings
it to 53.2 ms (1.72x). On the dedicated fan-out bench the old shared 1-entry
memo thrashed at ~46.8 ms; the hashed MIC runs the same workload at ~37.2 ms
(1.62-1.71x vs CPython). Attribute reads/writes were deliberately left on the
inline scan: the fast array caps at 4 fields, where a pointer-compare scan is
already optimal, and overflow fields live in a hash table — documented
"already optimal" verdict with the code-path evidence above.""",
    "README.md: baseline table + P1-3 note",
)

# ----------------------------------------------------- repro_ki19.rdy ----
repro_path = os.path.join(ROOT, "benchmarks", "repro_ki19.rdy")
repro = (
    "# repro_ki19.rdy - KI-19: functions assigned to class attributes don't get\n"
    "# the method-calling convention (Python: the final line prints 2).\n"
    "# EXPECTED while KI-19 is OPEN: exit 70, \"Expected at least 1 arguments but got 0\"\n"
    "# on the last line (the bound call of an arity-1 function receives no self).\n"
    "class B:\n"
    "    pass\n"
    "\n"
    "def m2(self):\n"
    "    return 2\n"
    "\n"
    "B.m = m2\n"
    "b = B()\n"
    "f = b.m\n"
    "print(\"ki19 f        =\", f)\n"
    "print(\"ki19 explicit =\", m2(b))\n"
    "print(\"ki19 bound    =\", f())\n"
)
if os.path.exists(repro_path):
    edits_done.append("SKIP (exists): benchmarks/repro_ki19.rdy")
else:
    with open(repro_path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(repro)
    edits_done.append("OK: wrote benchmarks/repro_ki19.rdy")

# --------------------------------------------------------- cleanup ----
removed = []
for name in [
    "_probe_mic1.rdy", "_probe_mic2.rdy", "_probe_mic2b.rdy", "_probe_mic2c.rdy",
    "_probe_mic2d.rdy", "_probe_mic2e.rdy", "_probe_mic2f.rdy", "_probe_mic2g.rdy",
    "_probe_mic2h.rdy", "_probe_mic3.rdy",
]:
    p = os.path.join(ROOT, name)
    if os.path.exists(p):
        os.remove(p)
        removed.append(name)
if removed:
    edits_done.append("OK: removed %d probe files" % len(removed))
else:
    edits_done.append("SKIP: no probe files present")

if misses:
    print("DOCS PATCH FAILED - %d miss(es):" % len(misses))
    for m in misses:
        print("  - %s" % m)
    sys.exit(1)

for line in edits_done:
    print(line)
print("DOCS PATCH OK")
