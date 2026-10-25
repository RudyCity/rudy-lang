#!/usr/bin/env python3
"""KI-27 (Task 31) static sweep: un-rooted construction windows.

Part A: classify dictSet/tableSet call sites by whether the key/value
        argument expressions contain allocating calls (fresh heap objects
        that a GC inside the callee - table growth, write barrier - can
        sweep before the entry lands).
        BOTH_FRESH  -> needs call-site fix (DICT_SET_SS / dictSetByCString)
        KEY_FRESH   -> safe once dictSet roots internally (Layer 1)
        VALUE_FRESH -> safe once dictSet roots internally (Layer 1)
Part B: flag C locals that hold a fresh heap object across a SUBSEQUENT
        allocation before the local is pushed on the VM stack
        (the nnBatchNorm1dNative class - bias/runningMean/runningVar held
        unrooted across tensorZeros/tensorOnes/newDict calls).

Heuristic by design: the report drives human triage, not blind patching.
Comments and string/char literals are blanked before scanning.
"""
import os
import re
import sys
from collections import defaultdict

ROOT = (sys.argv[1] if (__name__ == "__main__" and len(sys.argv) > 1)
        else (r"G:\project\rudy-lang" if os.name == "nt"
              else "/mnt/g/project/rudy-lang"))

# Allocating constructor calls (heap objects). Superset is fine: it only
# makes the report more conservative. kStr/keyStr are #define aliases for
# copyCString used across the AI files.
ALLOC_RE = re.compile(
    r"\b(?:new[A-Z]\w*|copy[A-Z]\w*|take[A-Z]\w*|allocate[A-Z]\w*|"
    r"tensor[A-Z]\w*|format[A-Z]\w*|intern[A-Z]\w*|kStr|keyStr|"
    r"stringFormat|numberToString|sprintfValue|buildTraceback|"
    r"vmRecordTraceback)\s*\(")

CONTAINER_RE = re.compile(r"\b(dictSet|tableSet)\s*\(")
LITERAL_KEY_RE = re.compile(
    r"^\s*(?:OBJ_VAL\s*\()?\s*(?:kStr|keyStr|copyCString|copyString)\s*\(\s*"
    r"\"(?:[^\"\\]|\\.)*\"\s*(?:,\s*[^,()]+)?\s*\)\s*\)?\s*$")

PUSH_VAR_RE = re.compile(r"\bpush\s*\(\s*(?:OBJ_VAL\s*\()?\s*([A-Za-z_]\w*)\s*\)?\s*\)")
DECL_ALLOC_RE = re.compile(
    r"^\s*[A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)*\s*\**\s*([A-Za-z_]\w*)\s*=\s*([^;]+);",
    re.M)
ASSIGN_ALLOC_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*([^;]+);", re.M)
RETURN_VAR_RE = re.compile(r"\breturn\s+(?:OBJ_VAL\s*\()?\s*([A-Za-z_]\w*)\s*\)?\s*;")


def strip_comments_strings(text):
    """Blank out //, block comments, string and char literal CONTENTS
    (keeping newlines so offsets stay aligned for line mapping)."""
    out = list(text)
    i, n = 0, len(text)
    mode = None  # None | 'line' | 'block' | 'str' | 'chr'
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if mode is None:
            if c == "/" and nxt == "/":
                mode = "line"; out[i] = " "; out[i + 1] = " "; i += 2; continue
            if c == "/" and nxt == "*":
                mode = "block"; out[i] = " "; out[i + 1] = " "; i += 2; continue
            if c == '"':
                mode = "str"; out[i] = " "; i += 1; continue
            if c == "'":
                mode = "chr"; out[i] = " "; i += 1; continue
            i += 1; continue
        if mode == "line":
            if c == "\n":
                mode = None
            else:
                out[i] = " "
            i += 1; continue
        if mode == "block":
            if c == "*" and nxt == "/":
                out[i] = " "; out[i + 1] = " "; mode = None; i += 2; continue
            if c != "\n":
                out[i] = " "
            i += 1; continue
        # str / chr
        if c == "\\":
            out[i] = " "
            if i + 1 < n and text[i + 1] != "\n":
                out[i + 1] = " "
            i += 2; continue
        if (mode == "str" and c == '"') or (mode == "chr" and c == "'"):
            out[i] = " "; mode = None
        elif c != "\n":
            out[i] = " "
        i += 1
    return "".join(out)


def extract_call_args(text, start):
    """Given text and index just after an opening '(', return the inner
    argument text (balanced). Returns None if unbalanced."""
    depth, i, n = 1, start, len(text)
    while i < n:
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def split_args(argtext, with_spans=False):
    args, cur, starts = [], [], []
    depth, cur_start = 0, 0
    for i, c in enumerate(argtext):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            args.append("".join(cur)); starts.append((cur_start, i)); cur = []; cur_start = i + 1
        else:
            cur.append(c)
    if cur:
        args.append("".join(cur)); starts.append((cur_start, len(argtext)))
    if with_spans:
        return args, starts
    return args


def line_of(offsets, pos):
    lo, hi = 0, len(offsets) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if offsets[mid] <= pos:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1  # 1-based


def function_spans(stripped):
    """Approximate top-level function bodies: regions at brace depth 1."""
    spans = []
    depth = 0
    body_start = None
    header_start = None
    for i, c in enumerate(stripped):
        if c == "{":
            depth += 1
            if depth == 1:
                body_start = i
                # header: back to last ';' or '}' or start
                j = i - 1
                while j >= 0 and stripped[j] not in ";}{":
                    j -= 1
                header_start = j + 1
                header = stripped[header_start:i]
                # looks like a function header if it has '(' and ')' and
                # is not a control keyword
                if "(" in header and ")" in header and not re.search(
                        r"\b(if|for|while|switch|else|do)\s*\($", header.strip()[-12:] + "("):
                    pass  # candidate; keep
                else:
                    body_start = None  # not a fn (struct init etc.)
        elif c == "}":
            if depth == 1 and body_start is not None:
                spans.append((header_start, body_start, i))
                body_start = None
            depth = max(0, depth - 1)
    return spans


def main():
    report = defaultdict(lambda: {"both": [], "key": [], "value": [],
                                  "windows": []})
    totals = defaultdict(int)
    files_scanned = 0

    for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, "src")):
        dirnames[:] = [d for d in dirnames if d not in
                       ("quickjs", "third_party", "vendor")]
        for fn in filenames:
            if not fn.endswith(".c"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            files_scanned += 1
            with open(path, encoding="utf-8", errors="replace") as f:
                raw = f.read()
            stripped = strip_comments_strings(raw)
            offsets = [0]
            for m in re.finditer(r"\n", stripped):
                offsets.append(m.end())

            # ---- Part A: dictSet / tableSet call sites ----
            for m in CONTAINER_RE.finditer(stripped):
                name = m.group(1)
                argtext = extract_call_args(stripped, m.end())
                if argtext is None:
                    continue
                a_start = m.end()
                a_end = a_start + len(argtext)
                args, spans = split_args(argtext, with_spans=True)
                if len(args) < 3:
                    continue
                key, value = args[1], args[2]
                kfresh = bool(ALLOC_RE.search(key))
                vfresh = bool(ALLOC_RE.search(value))
                # single-line only for classification; multi-line args
                # still classify correctly since we scan the full text
                ln = line_of(offsets, m.start())
                # literal-key test must run on RAW text (the stripper blanks
                # string literal contents, which carry the quotes we match)
                raw_key = raw[a_start + spans[1][0]:a_start + spans[1][1]]
                lit = bool(LITERAL_KEY_RE.match(raw_key.replace("\n", " ")))
                entry = (ln, key.strip()[:60], value.strip()[:60], lit)
                if kfresh and vfresh:
                    report[rel]["both"].append(entry)
                    totals["both"] += 1
                elif kfresh:
                    report[rel]["key"].append(entry)
                    totals["key"] += 1
                elif vfresh:
                    report[rel]["value"].append(entry)
                    totals["value"] += 1
                else:
                    totals["none"] += 1

            # ---- Part B: un-rooted local windows ----
            for (hstart, bstart, bend) in function_spans(stripped):
                body = stripped[bstart:bend]
                if not ALLOC_RE.search(body):
                    continue
                header = stripped[hstart:bstart].replace("\n", " ").strip()
                pushes = {}  # var -> line-in-body of first push
                for pm in PUSH_VAR_RE.finditer(body):
                    pushes.setdefault(pm.group(1), pm.end())
                returns = set()
                for rm in RETURN_VAR_RE.finditer(body):
                    returns.add(rm.group(1))
                # collect alloc events in order
                events = []  # (pos, kind, var)
                for dm in DECL_ALLOC_RE.finditer(body):
                    var, rhs = dm.group(1), dm.group(2)
                    if ALLOC_RE.search(rhs):
                        events.append((dm.start(), "decl", var))
                for am in ASSIGN_ALLOC_RE.finditer(body):
                    var, rhs = am.group(1), am.group(2)
                    if ALLOC_RE.search(rhs):
                        events.append((am.start(), "decl", var))
                for am in ALLOC_RE.finditer(body):
                    events.append((am.start(), "alloc", None))
                events.sort()
                for idx, (pos, kind, var) in enumerate(events):
                    if kind != "decl":
                        continue
                    decl_end = body.find(";", pos)
                    decl_end = decl_end if decl_end >= 0 else pos
                    push_pos = pushes.get(var)
                    if push_pos is not None and push_pos > pos:
                        # pushed later; window = allocs between decl and push
                        window = [e for e in events[idx + 1:]
                                  if e[0] < push_pos and e[1] == "alloc"
                                  and e[0] > decl_end]
                        if window:
                            report[rel]["windows"].append(
                                (header[-70:], var, line_of(offsets, bstart + pos),
                                 line_of(offsets, bstart + window[0][0]),
                                 line_of(offsets, bstart + push_pos)))
                            totals["windows"] += 1
                    elif push_pos is None:
                        # never pushed: any later alloc before a return of var
                        window = [e for e in events[idx + 1:] if e[1] == "alloc"
                                  and e[0] > decl_end]
                        if window and var not in returns:
                            report[rel]["windows"].append(
                                (header[-70:], var, line_of(offsets, bstart + pos),
                                 line_of(offsets, bstart + window[0][0]), -1))
                            totals["windows"] += 1
                        elif window and var in returns:
                            # returned while unrooted across another alloc
                            report[rel]["windows"].append(
                                (header[-70:] + " [ret]", var,
                                 line_of(offsets, bstart + pos),
                                 line_of(offsets, bstart + window[0][0]), -2))
                            totals["windows_ret"] += 1

    print("=" * 78)
    print("KI-27 SWEEP REPORT  (%d files)" % files_scanned)
    print("=" * 78)
    print("TOTALS: both_fresh=%d key_fresh=%d value_fresh=%d none=%d "
          "windows=%d windows_ret=%d" % (
              totals["both"], totals["key"], totals["value"], totals["none"],
              totals["windows"], totals["windows_ret"]))
    print()
    order = sorted(report.items(),
                   key=lambda kv: -(len(kv[1]["both"]) * 3 +
                                    len(kv[1]["windows"]) * 2 +
                                    len(kv[1]["value"])))
    for rel, data in order:
        if not (data["both"] or data["windows"]):
            continue
        nlit = sum(1 for e in data["both"] if e[3])
        print("--- %s  (both=%d literal-key=%d key=%d value=%d windows=%d)" % (
            rel, len(data["both"]), nlit, len(data["key"]),
            len(data["value"]), len(data["windows"])))
        for (ln, k, v, lit) in data["both"]:
            print("  BOTH  L%-5d key=%s%s" % (ln, k, "  [LITERAL]" if lit else ""))
            print("        val=%s" % v)
        for (hdr, var, l1, l2, lp) in data["windows"][:40]:
            print("  WINDOW %s :: %s  alloc@L%d swept-by@L%d push@L%s" % (
                hdr, var, l1, l2, lp))
        if len(data["windows"]) > 40:
            print("  ... +%d more windows" % (len(data["windows"]) - 40))
    print()
    print("--- files with value_fresh only (auto-safe after Layer 1):")
    for rel, data in sorted(report.items()):
        if data["value"] and not (data["both"] or data["windows"]):
            print("  %s: %d value-fresh sites" % (rel, len(data["value"])))


if __name__ == "__main__":
    main()
