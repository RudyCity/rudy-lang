#!/usr/bin/env python3
"""Task 34 / KI-27 tail: root csvReaderNative containers (builtin_text.c).

Evidence: suite 26 (testBase64AndCsv) stack-overflow in printCollectionValue -
'CSV parsed rows: ['Bob', ['Bob', ...' infinite self-similar list. Under
DEBUG_STRESS_GC every allocation (newList/copyString) triggers collectGarbage;
rows/row are unrooted C-locals across those windows -> swept -> freelist
recycles the slot -> row aliases rows -> self-containing list -> printer
recursion blows the stack.

Fix mirrors the in-file proven pattern (difflib/shlex use push()/pop()):
root rows for the whole build, root each row per iteration, pop balanced.
CRLF-aware byte patch, idempotent (skips if T34 marker present).
"""
import sys

PATH = "src/stdlib/builtin_text.c"

def main():
    with open(PATH, "rb") as f:
        data = f.read()

    fn_start = data.find(b"static Value csvReaderNative")
    fn_end = data.find(b"static Value csvWriterNative")
    if fn_start < 0 or fn_end < 0 or fn_end <= fn_start:
        print("PATCH_FAIL: function boundaries not found")
        sys.exit(1)
    region = data[fn_start:fn_end]

    if b"KI-27 (T34)" in region:
        print("SKIP: already patched (T34 marker present)")
        return

    nl = b"\r\n"
    edits = 0

    # 1) root rows right after creation
    a1 = b"ObjList* rows = newList();" + nl + b"    const char* p = input;"
    n1 = (b"ObjList* rows = newList();" + nl +
          b"    push(OBJ_VAL(rows)); /* KI-27 (T34): rows spans many allocation" + nl +
          b"                          * windows (newList/copyString per field); under" + nl +
          b"                          * stress-GC an unrooted C-local is swept and the" + nl +
          b"                          * recycled slot aliases row into a cyclic list */" + nl +
          b"    const char* p = input;")
    if a1 in region:
        region = region.replace(a1, n1, 1); edits += 1

    # 2) root each row right after creation
    a2 = b"ObjList* row = newList();" + nl + b"        while"
    n2 = (b"ObjList* row = newList();" + nl +
          b"        push(OBJ_VAL(row)); /* KI-27 (T34): same window for the row list */" + nl +
          b"        while")
    if a2 in region:
        region = region.replace(a2, n2, 1); edits += 1

    # 3) pop row root before next iteration
    a3 = (b"        }" + nl +
          b"        if (*p == '\\n') p++;")
    n3 = (b"        }" + nl +
          b"        pop(); /* KI-27 (T34): release the row root before next row */" + nl +
          b"        if (*p == '\\n') p++;")
    if a3 in region:
        region = region.replace(a3, n3, 1); edits += 1

    # 4) pop rows root before return
    a4 = b"    if (rawData) free(rawData);" + nl + b"    return OBJ_VAL(rows);"
    n4 = (b"    if (rawData) free(rawData);" + nl +
          b"    pop(); /* KI-27 (T34): release the rows root; return re-roots via caller */" + nl +
          b"    return OBJ_VAL(rows);")
    if a4 in region:
        region = region.replace(a4, n4, 1); edits += 1

    if edits != 4:
        print(f"PATCH_FAIL: only {edits}/4 anchors matched - aborting, file NOT modified")
        sys.exit(2)

    data = data[:fn_start] + region + data[fn_end:]
    with open(PATH, "wb") as f:
        f.write(data)
    print(f"PATCH_OK: 4/4 edits applied to {PATH}")

if __name__ == "__main__":
    main()
