#!/usr/bin/env python3
"""Task 30 / KI-3 (P1-7 full): cons-string representation — surgical edits.

RFC-string-concat Option C Phase 1 (representation):
  E1 object.h  — ObjString gains isCons + consLeft/consRight
  E2 object.h  — RUDY_CONS_EAGER_MAX threshold
  E3 object.h  — AS_CSTRING macro -> flatten-on-access; inline helpers
  E4 object.h  — newConsString declaration
  E5 object_core.c — objStringFlattenSlow + newConsString
  E6 object_core.c — objStringHash flattens first
  E7 memory.c  — blackenObject marks cons children (GC SOUNDNESS)
  E9 vm_ops_arith.c — vmExecuteAdd string+string -> newConsString
  E10 vm.c x2  — OP_INCR_LOCAL / OP_ADD_INT_1 cons fast append
  E11 vm_ops_arith.c — vmExecuteConcatLocal linear cons fold

CRLF-aware, idempotent: run 1 applies (OK), run 2 reports ALREADY.
Usage: python tools/dev/patch_t30_cons.py [repo_root]
"""
import os
import re
import sys

TAG = "KI-3 (P1-7 full)"

EDITS = [
    # ---------------- E1: struct ----------------
    dict(
        file="include/rudy/core/object.h",
        tag="E1-struct",
        old="""struct ObjString {
    Obj obj;
    int length;
    uint32_t hash;
    char* chars;
    void* cachedGlobalEntry;
    uint32_t cachedGlobalVersion;
    bool isInterned;
    char ssoBuffer[16];
};""",
        new="""struct ObjString {
    Obj obj;
    int length;
    uint32_t hash;
    char* chars;
    /* KI-3 (P1-7 full): cons-cell (rope) representation. A string produced by
       string+string accumulation may be an immutable two-child node whose
       bytes are materialized lazily by objStringFlattenSlow() on first byte
       access. Flat strings keep chars != NULL; cons cells keep chars == NULL
       (a raw dereference crashes loudly instead of reading garbage). */
    ObjString* consLeft;   /* valid only when isCons */
    ObjString* consRight;  /* valid only when isCons */
    void* cachedGlobalEntry;
    uint32_t cachedGlobalVersion;
    bool isInterned;
    bool isCons;           /* false = flat: chars is the byte buffer */
    char ssoBuffer[16];
};""",
    ),
    # ---------------- E2: threshold ----------------
    dict(
        file="include/rudy/core/object.h",
        tag="E2-threshold",
        old="""#define RUDY_SSO_MAX 15""",
        new="""#define RUDY_SSO_MAX 15
/* KI-3 (P1-7 full): concat results at or below this size are materialized
   eagerly (flat); larger results become cons cells. Keeps SSO and small
   strings allocation-flat while accumulation loops go linear. */
#define RUDY_CONS_EAGER_MAX 64""",
    ),
    # ---------------- E3: AS_CSTRING macro ----------------
    dict(
        file="include/rudy/core/object.h",
        tag="E3-ascstring",
        old="""#define AS_CSTRING(value)        (((ObjString*)AS_OBJ(value))->chars)""",
        new="""/* KI-3 (P1-7 full): AS_CSTRING materializes cons cells on demand; for flat
   strings it compiles to the same field load as before. */
ObjString* objStringFlattenSlow(ObjString* string);
static inline ObjString* objStringFlatten(ObjString* string) {
    return string->isCons ? objStringFlattenSlow(string) : string;
}
static inline char* objStringChars(ObjString* string) {
    return string->isCons ? objStringFlattenSlow(string)->chars : string->chars;
}
#define AS_CSTRING(value)        (objStringFlatten(AS_STRING(value))->chars)""",
    ),
    # ---------------- E4: declaration ----------------
    dict(
        file="include/rudy/core/object.h",
        tag="E4-decl",
        old="""ObjString* copyString(const char* chars, int length);""",
        new="""ObjString* copyString(const char* chars, int length);
ObjString* newConsString(ObjString* left, ObjString* right); /* KI-3 (P1-7 full) */""",
    ),
    # ---------------- E5: flatten + cons factory ----------------
    dict(
        file="src/core/object_core.c",
        tag="E5-flatten",
        old="""/* P1-7: lazily compute and cache a string's hash. Dynamic (non-interned)""",
        new="""/* KI-3 (P1-7 full): materialize a cons cell's bytes in place. Iterative
   left-spine walk with an explicit right-subtree stack, so accumulation
   chains tens of thousands of nodes deep cannot overflow the C stack.
   The node mutates from cons to flat with identical content and length;
   children are simply unlinked and become collectable once no other
   reference keeps them alive. Never called during GC: flattening allocates. */
ObjString* objStringFlattenSlow(ObjString* s) {
    int total = s->length;
    int off = 0;
    char* buf;
    size_t cap = 64;
    size_t n = 0;
    ObjString** pending;
    ObjString* cur = s;

    if (total <= RUDY_SSO_MAX) {
        buf = s->ssoBuffer;
    } else {
        buf = ALLOCATE(char, (size_t)total + 1);
    }
    pending = ALLOCATE(ObjString*, cap);
    while (cur != NULL) {
        while (cur->isCons) {
            if (n == cap) {
                cap *= 2;
                pending = reallocate(pending, cap / 2 * sizeof(ObjString*),
                                     cap * sizeof(ObjString*));
            }
            pending[n++] = cur->consRight;
            cur = cur->consLeft;
        }
        /* cur is a flat leaf here (guaranteed: cons nodes are expanded above) */
        if (cur->length > 0) memcpy(buf + off, cur->chars, (size_t)cur->length);
        off += cur->length;
        cur = (n > 0) ? pending[--n] : NULL;
    }
    FREE_ARRAY(ObjString*, pending, (int)cap);

    s->consLeft = NULL;
    s->consRight = NULL;
    s->isCons = false;
    s->chars = buf;
    buf[total] = '\\0';
    return s;
}

/* KI-3 (P1-7 full): string+string production point. Small results stay
   eager-flat (identical allocation behavior to the historical code); larger
   results become an immutable cons cell. Callers must keep left and right
   reachable across the allocations inside (VM stack slots do). Returns NULL
   if the combined length would overflow the int length field. */
ObjString* newConsString(ObjString* left, ObjString* right) {
    int64_t total64 = (int64_t)left->length + (int64_t)right->length;
    int total;
    ObjString* node;

    if (total64 > 2147483647LL) return NULL;
    total = (int)total64;

    if (!left->isCons && !right->isCons && total <= RUDY_CONS_EAGER_MAX) {
        if (total <= RUDY_SSO_MAX) {
            char ssoBuf[16];
            if (left->length > 0) memcpy(ssoBuf, left->chars, (size_t)left->length);
            if (right->length > 0) memcpy(ssoBuf + left->length, right->chars, (size_t)right->length);
            ssoBuf[total] = '\\0';
            return copyDynamicString(ssoBuf, total);
        }
        {
            char* chars = ALLOCATE(char, (size_t)total + 1);
            if (left->length > 0) memcpy(chars, left->chars, (size_t)left->length);
            if (right->length > 0) memcpy(chars + left->length, right->chars, (size_t)right->length);
            chars[total] = '\\0';
            return takeDynamicString(chars, total);
        }
    }

    node = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    node->length = total;
    node->hash = 0;
    node->chars = NULL;
    node->consLeft = left;
    node->consRight = right;
    node->cachedGlobalEntry = NULL;
    node->cachedGlobalVersion = 0;
    node->isInterned = false;
    node->isCons = true;
    return node;
}

/* P1-7: lazily compute and cache a string's hash. Dynamic (non-interned)""",
    ),
    # ---------------- E6: objStringHash ----------------
    dict(
        file="src/core/object_core.c",
        tag="E6-hash",
        old="""uint32_t objStringHash(ObjString* string) {
    if (string == NULL) return 0;
    if (string->hash == 0) {""",
        new="""uint32_t objStringHash(ObjString* string) {
    if (string == NULL) return 0;
    if (string->isCons) string = objStringFlattenSlow(string); /* KI-3 (P1-7 full) */
    if (string->hash == 0) {""",
    ),
    # ---------------- E7: GC marking ----------------
    dict(
        file="src/core/memory.c",
        tag="E7-mark",
        old="""        case OBJ_BYTES:
        case OBJ_BYTEARRAY:
        case OBJ_COMPLEX:
        case OBJ_STRING:
            break;""",
        new="""        case OBJ_BYTES:
        case OBJ_BYTEARRAY:
        case OBJ_COMPLEX:
        case OBJ_STRING: {
            /* KI-3 (P1-7 full): cons cells own two child strings. */
            ObjString* cons = (ObjString*)object;
            if (cons->isCons) {
                markObject((Obj*)cons->consLeft);
                markObject((Obj*)cons->consRight);
            }
            break;
        }""",
    ),
    # ---------------- E9: vmExecuteAdd string+string ----------------
    dict(
        file="src/runtime/vm_ops_arith.c",
        tag="E9-add",
        old="""    } else if (IS_STRING(a) && IS_STRING(b)) {
        ObjString* strA = AS_STRING(a);
        ObjString* strB = AS_STRING(b);
        int length = strA->length + strB->length;
        if (length <= RUDY_SSO_MAX) {
            char ssoBuf[16];
            if (strA->length > 0) memcpy(ssoBuf, strA->chars, strA->length);
            if (strB->length > 0) memcpy(ssoBuf + strA->length, strB->chars, strB->length);
            ssoBuf[length] = '\\0';
            ObjString* result = copyDynamicString(ssoBuf, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        } else {
            char* chars = ALLOCATE(char, length + 1);
            memcpy(chars, strA->chars, strA->length);
            memcpy(chars + strA->length, strB->chars, strB->length);
            chars[length] = '\\0';
            ObjString* result = takeDynamicString(chars, length);
            vm.stackTop--;
            vm.stackTop[-1] = OBJ_VAL(result);
        }
    } else if (IS_STRING(a) && IS_INT(b)) {""",
        new="""    } else if (IS_STRING(a) && IS_STRING(b)) {
        /* KI-3 (P1-7 full): small results materialize eagerly (flat, identical
           to the historical code); larger results become an immutable cons
           cell flattened lazily on first byte access. Observational behavior
           of flat strings is unchanged; aliasing stays safe because nothing
           is ever mutated. strA/strB stay rooted on the VM stack. */
        ObjString* strA = AS_STRING(a);
        ObjString* strB = AS_STRING(b);
        ObjString* result = newConsString(strA, strB);
        if (result == NULL) {
            runtimeError("String result too long.");
            return false;
        }
        vm.stackTop--;
        vm.stackTop[-1] = OBJ_VAL(result);
    } else if (IS_STRING(a) && IS_INT(b)) {""",
    ),
    # ---------------- E10a: OP_INCR_LOCAL ----------------
    dict(
        file="src/runtime/vm.c",
        tag="E10a-incr",
        old="""                else if (IS_STRING(frame->slots[slot])) {
                    /* Align with vmExecuteAdd STRING+INT: "a" += 1 -> "a1". */
                    ObjString* s = AS_STRING(frame->slots[slot]);
                    int len = s->length + 1;""",
        new="""                else if (IS_STRING(frame->slots[slot])) {
                    /* Align with vmExecuteAdd STRING+INT: "a" += 1 -> "a1". */
                    ObjString* s = AS_STRING(frame->slots[slot]);
                    /* KI-3 (P1-7 full): appending to a cons accumulator stays O(1). */
                    if (s->isCons) {
                        ObjString* res = newConsString(s, copyCString("1"));
                        if (res == NULL) RUNTIME_ERROR("String result too long.");
                        frame->slots[slot] = OBJ_VAL(res);
                        break;
                    }
                    int len = s->length + 1;""",
    ),
    # ---------------- E10b: OP_ADD_INT_1 ----------------
    dict(
        file="src/runtime/vm.c",
        tag="E10b-addint1",
        old="""                else if (IS_STRING(vm.stackTop[-1])) {
                    /* Align with vmExecuteAdd STRING+INT: "a" + 1 -> "a1". */
                    ObjString* s = AS_STRING(vm.stackTop[-1]);
                    int len = s->length + 1;""",
        new="""                else if (IS_STRING(vm.stackTop[-1])) {
                    /* Align with vmExecuteAdd STRING+INT: "a" + 1 -> "a1". */
                    ObjString* s = AS_STRING(vm.stackTop[-1]);
                    /* KI-3 (P1-7 full): appending to a cons accumulator stays O(1). */
                    if (s->isCons) {
                        ObjString* res = newConsString(s, copyCString("1"));
                        if (res == NULL) RUNTIME_ERROR("String result too long.");
                        vm.stackTop[-1] = OBJ_VAL(res);
                        break;
                    }
                    int len = s->length + 1;""",
    ),
    # ---------------- E11: vmExecuteConcatLinear fold ----------------
    dict(
        file="src/runtime/vm_ops_arith.c",
        tag="E11-concatlocal",
        old="""        if (total > 2147483647LL) {
            runtimeError("String result too long.");
            return false;
        }

        char* buf = ALLOCATE(char, (size_t)total + 1);""",
        new="""        if (total > 2147483647LL) {
            runtimeError("String result too long.");
            return false;
        }

        /* KI-3 (P1-7 full): linear fold. If the accumulator or any string part
           is a cons cell, or the result exceeds the eager threshold, build an
           immutable cons tree instead of one big buffer. Each step is O(1), so
           repeated concat chains accumulate in linear total time. Every
           intermediate stays rooted on the VM stack across allocations. */
        {
            bool consPath = acc->isCons || total > RUDY_CONS_EAGER_MAX;
            if (!consPath) {
                for (j = 0; j < count; j++) {
                    Value p = parts[j];
                    if (IS_STRING(p) && AS_STRING(p)->isCons) { consPath = true; break; }
                }
            }
            if (consPath) {
                ObjString* head = acc;
                ObjString* part;
                push(OBJ_VAL(head)); /* root the chain head; parts stays valid (fixed stack array) */
                for (j = 0; j < count; j++) {
                    Value p = parts[j];
                    if (IS_STRING(p)) {
                        part = AS_STRING(p);
                    } else if (IS_INT(p)) {
                        char scratch[40];
                        int pLen = fastIntToStr(AS_INT(p), scratch);
                        part = copyDynamicString(scratch, pLen);
                        push(OBJ_VAL(part)); /* root the fresh leaf before the next allocation */
                    } else {
                        part = takeDynamicString(conv[j], (int)strlen(conv[j]));
                        conv[j] = NULL;
                        push(OBJ_VAL(part));
                    }
                    head = newConsString(AS_STRING(vm.stackTop[-2]), part);
                    if (head == NULL) {
                        int k;
                        for (k = 0; k < count; k++) free(conv[k]);
                        runtimeError("String result too long.");
                        return false; /* runtimeError resets the stack */
                    }
                    vm.stackTop[-2] = OBJ_VAL(head); /* replace the stale head slot */
                    vm.stackTop--;                   /* drop the leaf slot */
                }
                vm.stackTop[-1 - count] = vm.stackTop[-1]; /* move head over parts[0] */
                vm.stackTop -= count;
                return true;
            }
        }

        char* buf = ALLOCATE(char, (size_t)total + 1);""",
    ),
    # ---------------- E12: hashValue header inline (cons key crash fix) ----------------
    dict(
        file="include/rudy/core/object.h",
        tag="E12-hashvalue",
        old="""                ObjString* s = (ObjString*)obj;
                if (s->hash == 0) s->hash = hashString(s->chars, s->length);
                return s->hash;""",
        new="""                ObjString* s = (ObjString*)obj;
                /* KI-3 (P1-7 full): cons cells have chars == NULL until
                   flattened; route through the flatten-aware accessor so
                   hashing a rope materializes it instead of dereferencing
                   NULL (this exact bug: dict insert with a cons key). */
                if (s->hash == 0) s->hash = hashString(objStringChars(s), s->length);
                return s->hash;""",
    ),
]


def apply(path, old, new, tag, report):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        report.append(("MISS-IO", tag, path, str(e)))
        return
    text = data.decode("latin-1")
    eol = "\r\n" if "\r\n" in text else "\n"
    old_n = old.replace("\n", eol)
    new_n = new.replace("\n", eol)
    if new_n in text:
        report.append(("ALREADY", tag, path, ""))
        return
    count = text.count(old_n)
    if count == 1:
        text = text.replace(old_n, new_n)
        with open(path, "wb") as f:
            f.write(text.encode("latin-1"))
        report.append(("OK", tag, path, ""))
        return
    if count == 0:
        report.append(("MISS", tag, path, "anchor not found (count=0)"))
        return
    report.append(("MISS", tag, path, f"anchor ambiguous (count={count})"))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    report = []
    for edit in EDITS:
        path = os.path.join(root, edit["file"].replace("/", os.sep))
        apply(path, edit["old"], edit["new"], edit["tag"], report)
    fails = 0
    for status, tag, path, info in report:
        print(f"[{status}] {tag:16s} {path} {info}")
        if status in ("MISS", "MISS-IO"):
            fails += 1
    print(f"SUMMARY: {len(report)} edits, {fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
