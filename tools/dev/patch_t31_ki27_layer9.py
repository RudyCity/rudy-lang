#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 9: final targeted batch.

  1. writeValueArray (value.c): the growth path reallocates while the
     caller's value has not landed - the compiler's makeConstant()
     passes FRESH strings straight in, so every constant-bearing source
     line is a window under stress (jsx suites crashed via dangling
     fn->chunk.constants entries). Central bracket covers all direct
     users (makeConstant, listInsert internals, misc).
  2. newRingBuffer: buffer array allocates after the unrooted object
     (stress crash at object_core.c:959 via callValue).
  3. ormCreateModel: the default fieldsDict is built in a ternary C
     local and swept by the model dict's own allocation before the
     store (gcWriteBarrierSlow<-dictSet family).
  4. nnMultiheadAttentionNative: q_w/k_w/v_w/o_w held unrooted across
     each other and newDict - same shape and fix as nnBatchNorm1dNative
     (Layer 3).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARK = "KI-27 (T31)"


def patch(path, hunks):
    full = os.path.join(ROOT, path)
    with open(full, encoding="utf-8", newline="") as f:
        text = f.read()
    orig = text
    crlf = "\r\n" in text
    for i, (old, new, what) in enumerate(hunks):
        key_lines = [l for l in new.split("\n") if MARK in l]
        if key_lines and all(k in text for k in key_lines):
            print("  [skip] %s (%s)" % (path, what))
            continue
        old_m = old.replace("\n", "\r\n") if crlf else old
        new_m = new.replace("\n", "\r\n") if crlf else new
        n = text.count(old_m)
        assert n == 1, "%s: hunk %d (%s) matched %d times, expected 1" % (
            path, i + 1, what, n)
        text = text.replace(old_m, new_m, 1)
        print("  [ ok ] %s (%s)" % (path, what))
    if text != orig:
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print("  wrote %s" % path)
    else:
        print("  no changes to %s" % path)


H_VALUE = [
    (
        """void writeValueArray(ValueArray* array, Value value) {
    if (array->capacity < array->count + 1) {
        int oldCapacity = array->capacity;
        array->capacity = GROW_CAPACITY(oldCapacity);
        array->values = GROW_ARRAY(Value, array->values, oldCapacity, array->capacity);
    }
""",
        """void writeValueArray(ValueArray* array, Value value) {
    if (array->capacity < array->count + 1) {
        /* KI-27 (T31): the growth reallocates through the GC-aware
         * allocator while the caller's value has not landed yet - the
         * compiler's makeConstant() passes fresh strings straight in
         * (dangling fn->chunk.constants entries crashed the jsx suites
         * under stress). */
        push(value);
        int oldCapacity = array->capacity;
        array->capacity = GROW_CAPACITY(oldCapacity);
        array->values = GROW_ARRAY(Value, array->values, oldCapacity, array->capacity);
        pop();
    }
""",
        "writeValueArray growth bracket",
    ),
]

H_OBJCORE = [
    (
        """ObjRingBuffer* newRingBuffer(int capacity) {
    ObjRingBuffer* rb = ALLOCATE_OBJ(ObjRingBuffer, OBJ_RING_BUFFER);
    rb->capacity = capacity > 0 ? capacity : 16;
""",
        """ObjRingBuffer* newRingBuffer(int capacity) {
    ObjRingBuffer* rb = ALLOCATE_OBJ(ObjRingBuffer, OBJ_RING_BUFFER);
    push(OBJ_VAL(rb)); /* KI-27 (T31): buffer allocates after */
    rb->capacity = capacity > 0 ? capacity : 16;
""",
        "newRingBuffer push",
    ),
    (
        """    rb->buffer = ALLOCATE(Value, rb->capacity);
    for (int i = 0; i < rb->capacity; i++) rb->buffer[i] = NONE_VAL;
    return rb;
}
""",
        """    rb->buffer = ALLOCATE(Value, rb->capacity);
    for (int i = 0; i < rb->capacity; i++) rb->buffer[i] = NONE_VAL;
    pop(); /* KI-27 (T31): ringbuffer */
    return rb;
}
""",
        "newRingBuffer pop",
    ),
]

H_ORM = [
    (
        """    Value fieldsDict = (argCount >= 2 && IS_DICT(args[1])) ? args[1] : OBJ_VAL(newDict());

    ObjDict* model = newDict();
    push(OBJ_VAL(model));
""",
        """    Value fieldsDict = (argCount >= 2 && IS_DICT(args[1])) ? args[1] : OBJ_VAL(newDict());

    ObjDict* model = newDict();
    push(OBJ_VAL(model));
    push(fieldsDict); /* KI-27 (T31): the default dict is a fresh C
                       * local across model's allocations */
""",
        "ormCreateModel fieldsDict root",
    ),
    (
        """    dictSet(model, OBJ_VAL(copyString("fields", 6)), fieldsDict);
""",
        """    dictSet(model, OBJ_VAL(copyString("fields", 6)), fieldsDict);
    pop(); /* KI-27 (T31): fieldsDict */
""",
        "ormCreateModel fieldsDict pop",
    ),
]

H_NNEXTRA = [
    (
        """    int64_t shape[] = {embed_dim, embed_dim};
    ObjTensor* q_w = tensorRandn(2, shape); q_w->requiresGrad = true;
    ObjTensor* k_w = tensorRandn(2, shape); k_w->requiresGrad = true;
    ObjTensor* v_w = tensorRandn(2, shape); v_w->requiresGrad = true;
    ObjTensor* o_w = tensorRandn(2, shape); o_w->requiresGrad = true;
""",
        """    int64_t shape[] = {embed_dim, embed_dim};
    /* KI-27 (T31): root each fresh weight tensor across the later
     * allocations (same shape as nnBatchNorm1dNative, Layer 3). */
    ObjTensor* q_w = tensorRandn(2, shape); push(OBJ_VAL(q_w)); q_w->requiresGrad = true;
    ObjTensor* k_w = tensorRandn(2, shape); push(OBJ_VAL(k_w)); k_w->requiresGrad = true;
    ObjTensor* v_w = tensorRandn(2, shape); push(OBJ_VAL(v_w)); v_w->requiresGrad = true;
    ObjTensor* o_w = tensorRandn(2, shape); push(OBJ_VAL(o_w)); o_w->requiresGrad = true;
""",
        "MHA weight rooting",
    ),
    (
        """    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    return OBJ_VAL(d);
}

Value nnConv2dNative(int argCount, Value* args) {""",
        """    dictSet(d, OBJ_VAL(keyStr("parameters")), OBJ_VAL(p));
    pop(); // p
    pop(); // d
    pop(); /* KI-27 (T31): o_w */
    pop(); /* KI-27 (T31): v_w */
    pop(); /* KI-27 (T31): k_w */
    pop(); /* KI-27 (T31): q_w */
    return OBJ_VAL(d);
}

Value nnConv2dNative(int argCount, Value* args) {""",
        "MHA weight pops",
    ),
]


def main():
    print("patch_t31_ki27_layer9: final targeted batch")
    patch(os.path.join("src", "core", "value.c"), H_VALUE)
    patch(os.path.join("src", "core", "object_core.c"), H_OBJCORE)
    patch(os.path.join("src", "stdlib", "orm.c"), H_ORM)
    patch(os.path.join("src", "ai", "nn_extra.c"), H_NNEXTRA)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
