#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 2: convert both-fresh dictSet sites with literal
string keys to dictSetByCString.

After Layer 1 (central rooting inside dictSet/tableSet/listAppend/setSet),
the residual KI-27 hazard at call sites is the C argument-evaluation
window: in `dictSet(d, OBJ_VAL(kStr("a")), OBJ_VAL(kStr("b")))` both
argument expressions are evaluated before the callee runs, so the
allocation of the SECOND fresh value can GC-sweep the FIRST fresh key
while it sits in a caller register (proven by T30 v5->v6).

dictSetByCString(dict, "a", value) is the canonical safe form: it pushes
the value FIRST, then allocates+pushes the key, then stores (object_core.c,
already rooted since long before this task). Converting every both-fresh
literal-key site to it removes the between-args window completely.

Transform (ONLY for sites where the key is a string LITERAL and the value
expression contains an allocation - the minimal-diff rule; key-fresh-only
sites are already safe via Layer 1):

    dictSet(D, OBJ_VAL(kStr("lit")), V)      -> dictSetByCString(D, "lit", V)
    dictSet(D, OBJ_VAL(keyStr("lit")), V)    -> dictSetByCString(D, "lit", V)
    dictSet(D, OBJ_VAL(copyCString("lit")), V) -> dictSetByCString(D, "lit", V)
    dictSet(D, OBJ_VAL(copyString("lit", 3)), V) -> dictSetByCString(D, "lit", V)
                                             (len arg verified == literal length)

Multi-line calls are handled (balanced-paren scan on comment-stripped
text; raw spans copied verbatim). Idempotent by construction: converted
sites no longer match `dictSet(`.

Non-literal both-fresh sites and tableSet both-fresh sites are REPORTED
for manual triage, not converted.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweep_t31_ki27 as S  # share the parsing machinery

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEY_FORM = re.compile(
    r"^\s*OBJ_VAL\s*\(\s*(?:kStr|keyStr|copyCString)\s*\(\s*"
    r'"((?:[^"\\]|\\.)*)"\s*\)\s*\)\s*$')
KEY_FORM_LEN = re.compile(
    r'^\s*OBJ_VAL\s*\(\s*copyString\s*\(\s*"((?:[^"\\]|\\.)*)"\s*,\s*(\d+)\s*\)\s*\)\s*$')

DANGEROUS_ESCAPES = re.compile(r'\\[^nrt0\'"\\]')


def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    converted = {}
    manual = []
    tableset_both = []
    files = []
    for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, "src")):
        dirnames[:] = [d for d in dirnames if d not in
                       ("quickjs", "third_party", "vendor")]
        for fn in filenames:
            if fn.endswith(".c"):
                files.append(os.path.join(dirpath, fn))

    for path in sorted(files):
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        if only and not any(o in rel for o in only):
            continue
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            raw = f.read()
        if "\r\n" in raw:
            nl = "\r\n"
        else:
            nl = "\n"
        raw_nolf = raw.replace("\r\n", "\n")
        stripped = S.strip_comments_strings(raw_nolf)

        repls = []  # (start, end, newtext)
        for m in re.finditer(r"\bdictSet\s*\(", stripped):
            # Skip sites that consume the return value: dictSet returns
            # isNewKey, dictSetByCString returns true on overwrite too.
            pre = stripped[max(0, m.start() - 24):m.start()]
            if re.search(r"[=!(]\s*$", pre) or re.search(
                    r"\b(if|while|return|&&|\|\|)\s*$", pre):
                manual.append((rel, stripped[:m.start()].count("\n") + 1,
                               "return value consumed", "skip"))
                continue
            argtext = S.extract_call_args(stripped, m.end())
            if argtext is None:
                continue
            a_start = m.end()
            args, spans = S.split_args(argtext, with_spans=True)
            if len(args) < 3:
                continue
            key_s, val_s = args[1], args[2]
            if not S.ALLOC_RE.search(val_s):
                continue  # not both-fresh: Layer 1 covers it
            k_abs = (a_start + spans[1][0], a_start + spans[1][1])
            v_abs = (a_start + spans[2][0], a_start + spans[2][1])
            d_abs = (a_start + spans[0][0], a_start + spans[0][1])
            raw_key = raw_nolf[k_abs[0]:k_abs[1]].strip()
            lit = None
            mk = KEY_FORM.match(raw_key)
            if mk:
                lit = mk.group(1)
            else:
                mk2 = KEY_FORM_LEN.match(raw_key)
                if mk2:
                    lit, n = mk2.group(1), int(mk2.group(2))
                    # copyString(str, n): n must equal the true decoded
                    # length, else semantics change -> manual review
                    decoded = (lit.replace("\\\\", "\x00").replace('\\"', '"')
                               .replace("\\n", "\n").replace("\\t", "\t")
                               .replace("\\'", "'").replace("\\0", "\x00"))
                    decoded = decoded.replace("\x00", "")
                    if len(decoded) != n:
                        manual.append((rel, stripped[:m.start()].count("\n") + 1,
                                       raw_key[:50], "copyString len mismatch"))
                        continue
            if lit is None:
                manual.append((rel, stripped[:m.start()].count("\n") + 1,
                               raw_key[:50], "non-literal key, both-fresh"))
                continue
            if DANGEROUS_ESCAPES.search(lit):
                manual.append((rel, stripped[:m.start()].count("\n") + 1,
                               raw_key[:50], "exotic escape in literal"))
                continue
            dict_expr = raw_nolf[d_abs[0]:d_abs[1]].strip()
            val_expr = raw_nolf[v_abs[0]:v_abs[1]].strip()
            end = a_start + len(argtext) + 1  # closing paren
            newcall = 'dictSetByCString(%s, "%s", %s)' % (dict_expr, lit, val_expr)
            repls.append((m.start(), end, newcall))

        # also inventory tableSet both-fresh (report only)
        for m in re.finditer(r"\btableSet\s*\(", stripped):
            argtext = S.extract_call_args(stripped, m.end())
            if argtext is None:
                continue
            args, _ = S.split_args(argtext, with_spans=True)
            if len(args) < 3:
                continue
            if S.ALLOC_RE.search(args[1]) and S.ALLOC_RE.search(args[2]):
                tableset_both.append((rel, stripped[:m.start()].count("\n") + 1))

        if repls:
            repls.sort(key=lambda r: -r[0])
            out = raw_nolf
            for (s0, e0, nt) in repls:
                out = out[:s0] + nt + out[e0:]
            if nl == "\r\n":
                out = out.replace("\n", "\r\n")
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(out)
            converted[rel] = len(repls)

    print("=== Layer 2 conversions ===")
    total = 0
    for rel, n in sorted(converted.items(), key=lambda kv: -kv[1]):
        print("  %-52s %3d" % (rel, n))
        total += n
    print("TOTAL converted: %d in %d files" % (total, len(converted)))
    print()
    print("=== manual-triage sites (NOT converted) ===")
    for (rel, ln, key, why) in manual:
        print("  %-40s L%-5d %-30s %s" % (rel, ln, key, why))
    print("TOTAL manual: %d" % len(manual))
    print()
    print("=== tableSet both-fresh (report only) ===")
    for (rel, ln) in tableset_both:
        print("  %-40s L%d" % (rel, ln))
    print("TOTAL tableSet both-fresh: %d" % len(tableset_both))
    return 0


if __name__ == "__main__":
    sys.exit(main())
