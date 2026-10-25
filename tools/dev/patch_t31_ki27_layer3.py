#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 3: un-rooted C-local windows on the proven
crasher paths (T30 stress-GC evidence) + the 7 both-fresh sites that
Layer 2's literal-key transform cannot express.

Patterns:
  A. Constructor natives holding fresh tensors as C locals across further
     allocations (nnBatchNorm1dNative: weight/bias/runningMean/runningVar
     - the exact function whose stress run crashed the model suite).
  B. Forward-dispatch results (Dropout / BatchNorm1d `out`) held across
     tensorToGpu / data writes before the *outResult handoff.
  C. Both-fresh dictSet sites with VARIABLE keys -> key-first rooting
     blocks (the DICT_SET_SS pattern from T30 v6, inlined).

Idempotent via the KI-27 (T31): <site> marker comments.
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
    for i, hunk in enumerate(hunks):
        old, new, what = hunk[0], hunk[1], hunk[2]
        optional = len(hunk) > 3 and hunk[3]
        key_lines = [l for l in new.split("\n") if MARK in l and ":" in l]
        if key_lines and all(k in text for k in key_lines):
            print("  [skip] %s (%s)" % (path, what))
            continue
        n = text.count(old)
        if optional and n == 0:
            print("  [n/a ] %s (%s)" % (path, what))
            continue
        assert n == 1, "%s: hunk %d (%s) matched %d times, expected 1" % (
            path, i + 1, what, n)
        text = text.replace(old, new, 1)
        print("  [ ok ] %s (%s)" % (path, what))
    if text != orig:
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print("  wrote %s" % path)
    else:
        print("  no changes to %s" % path)


H_AITRAIN = [
    # A. nnBatchNorm1dNative: root the four fresh tensors
    (
        """    int64_t shape[] = {numFeatures};
    ObjTensor* weight = tensorOnes(1, shape);
    weight->requiresGrad = true;
    ObjTensor* bias = tensorZeros(1, shape);
    bias->requiresGrad = true;

    ObjTensor* runningMean = tensorZeros(1, shape);
    ObjTensor* runningVar = tensorOnes(1, shape);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
""",
        """    int64_t shape[] = {numFeatures};
    /* KI-27 (T31): root each fresh tensor across the later allocations
     * (stress-GC evidence: model suite crashed here in T30). */
    ObjTensor* weight = tensorOnes(1, shape);
    push(OBJ_VAL(weight));
    weight->requiresGrad = true;
    ObjTensor* bias = tensorZeros(1, shape);
    push(OBJ_VAL(bias));
    bias->requiresGrad = true;

    ObjTensor* runningMean = tensorZeros(1, shape);
    push(OBJ_VAL(runningMean));
    ObjTensor* runningVar = tensorOnes(1, shape);
    push(OBJ_VAL(runningVar));

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
""",
        "nnBatchNorm1dNative tensor rooting (head)",
    ),
    (
        """    pop(); // p
    pop(); // d
    return OBJ_VAL(d);
}

Value nnIdentityNative(int argCount, Value* args) {""",
        """    pop(); // p
    pop(); // d
    pop(); /* KI-27 (T31): runningVar */
    pop(); /* KI-27 (T31): runningMean */
    pop(); /* KI-27 (T31): bias */
    pop(); /* KI-27 (T31): weight */
    return OBJ_VAL(d);
}

Value nnIdentityNative(int argCount, Value* args) {""",
        "nnBatchNorm1dNative tensor rooting (tail)",
    ),
    # B1. Dropout forward: root `out` across the fill loop + tensorToGpu
    (
        """        double scale = 1.0 / (1.0 - p);
        ObjTensor* out = newTensor(inT->ndim, inT->shape);
        for (int64_t i = 0; i < inT->totalElements; i++) {""",
        """        double scale = 1.0 / (1.0 - p);
        ObjTensor* out = newTensor(inT->ndim, inT->shape);
        push(OBJ_VAL(out)); /* KI-27 (T31): Dropout out */
        for (int64_t i = 0; i < inT->totalElements; i++) {""",
        "Dropout forward out rooting (head)",
    ),
    (
        """        if (inT->onGpu) tensorToGpu(out);
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "BatchNorm1d") == 0) {""",
        """        if (inT->onGpu) tensorToGpu(out);
        *outResult = OBJ_VAL(out);
        pop(); /* KI-27 (T31): Dropout out */
        return true;
    }

    if (strcmp(typeName, "BatchNorm1d") == 0) {""",
        "Dropout forward out rooting (tail)",
    ),
    # B2. BatchNorm1d forward: root `out` across the column loop
    (
        """        ObjTensor* out = newTensor(2, x->shape);

        for (int64_t c = 0; c < D; c++) {""",
        """        ObjTensor* out = newTensor(2, x->shape);
        push(OBJ_VAL(out)); /* KI-27 (T31): BatchNorm1d fwd out */

        for (int64_t c = 0; c < D; c++) {""",
        "BatchNorm1d forward out rooting (head)",
    ),
    (
        """        if (x->onGpu) tensorToGpu(out);
        *outResult = OBJ_VAL(out);
        return true;
    }

    if (strcmp(typeName, "SmoothL1Loss") == 0 && argCount >= 2) {""",
        """        if (x->onGpu) tensorToGpu(out);
        *outResult = OBJ_VAL(out);
        pop(); /* KI-27 (T31): BatchNorm1d fwd out */
        return true;
    }

    if (strcmp(typeName, "SmoothL1Loss") == 0 && argCount >= 2) {""",
        "BatchNorm1d forward out rooting (tail)",
    ),
    # C. stateDict variable-key both-fresh sites (weight/bias)
    (
        """                if (dictGetByCString(layer, "weight", &wVal) && IS_TENSOR(wVal)) {
                    snprintf(keyName, sizeof(keyName), "%d.weight", i);
                    dictSet(sd, OBJ_VAL(kStr(keyName)), OBJ_VAL(tensorClone(AS_TENSOR(wVal))));
                }
                if (dictGetByCString(layer, "bias", &bVal) && IS_TENSOR(bVal)) {
                    snprintf(keyName, sizeof(keyName), "%d.bias", i);
                    dictSet(sd, OBJ_VAL(kStr(keyName)), OBJ_VAL(tensorClone(AS_TENSOR(bVal))));
                }""",
        """                if (dictGetByCString(layer, "weight", &wVal) && IS_TENSOR(wVal)) {
                    snprintf(keyName, sizeof(keyName), "%d.weight", i);
                    {   /* KI-27 (T31): key-first rooting, variable key */
                        ObjString* kn = kStr(keyName);
                        push(OBJ_VAL(kn));
                        Value tv = OBJ_VAL(tensorClone(AS_TENSOR(wVal)));
                        push(tv);
                        dictSet(sd, OBJ_VAL(kn), tv);
                        pop();
                        pop();
                    }
                }
                if (dictGetByCString(layer, "bias", &bVal) && IS_TENSOR(bVal)) {
                    snprintf(keyName, sizeof(keyName), "%d.bias", i);
                    {   /* KI-27 (T31): key-first rooting, variable key */
                        ObjString* kn = kStr(keyName);
                        push(OBJ_VAL(kn));
                        Value tv = OBJ_VAL(tensorClone(AS_TENSOR(bVal)));
                        push(tv);
                        dictSet(sd, OBJ_VAL(kn), tv);
                        pop();
                        pop();
                    }
                }""",
        "stateDict variable-key key-first rooting",
    ),
]

H_AIDIST = [
    (
        """    dictSet(d, OBJ_VAL(distKeyStr("sharding_strategy")), OBJ_VAL(copyString(strat, (int)strlen(strat))));""",
        """    {   /* KI-27 (T31): key-first rooting, both-fresh */
        ObjString* k = distKeyStr("sharding_strategy");
        push(OBJ_VAL(k));
        Value v = OBJ_VAL(copyString(strat, (int)strlen(strat)));
        push(v);
        dictSet(d, OBJ_VAL(k), v);
        pop();
        pop();
    }""",
        "FSDP sharding_strategy key-first rooting",
    ),
    (
        """    dictSet(d, OBJ_VAL(distKeyStr("schedule")), OBJ_VAL(copyString(sched, (int)strlen(sched))));""",
        """    {   /* KI-27 (T31): key-first rooting, both-fresh: FSDP schedule */
        ObjString* k = distKeyStr("schedule");
        push(OBJ_VAL(k));
        Value v = OBJ_VAL(copyString(sched, (int)strlen(sched)));
        push(v);
        dictSet(d, OBJ_VAL(k), v);
        pop();
        pop();
    }""",
        "FSDP schedule key-first rooting",
    ),
]

H_ENTSEC = [
    (
        """            dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), OBJ_VAL(copyString(valBuf, (int)vLen)));""",
        """            {   /* KI-27 (T31): key-first rooting, both-fresh */
                ObjString* k = copyString(keyBuf, (int)kLen);
                push(OBJ_VAL(k));
                Value v = OBJ_VAL(copyString(valBuf, (int)vLen));
                push(v);
                dictSet(dict, OBJ_VAL(k), v);
                pop();
                pop();
            }""",
        "JSON-ish parser key-first rooting",
    ),
]

H_NODECOMPAT = [
    (
        """            dictSet(envDict, OBJ_VAL(copyString(envKeys[i], (int)strlen(envKeys[i]))), OBJ_VAL(copyString(val, (int)strlen(val))));""",
        """            {   /* KI-27 (T31): key-first rooting, both-fresh */
                ObjString* k = copyString(envKeys[i], (int)strlen(envKeys[i]));
                push(OBJ_VAL(k));
                Value v = OBJ_VAL(copyString(val, (int)strlen(val)));
                push(v);
                dictSet(envDict, OBJ_VAL(k), v);
                pop();
                pop();
            }""",
        "process.env build key-first rooting",
    ),
]


def main():
    print("patch_t31_ki27_layer3: proven-path windows + manual both-fresh")
    patch(os.path.join("src", "ai", "ai_training.c"), H_AITRAIN)
    patch(os.path.join("src", "ai", "ai_distributed.c"), H_AIDIST)
    patch(os.path.join("src", "enterprise", "enterprise_security.c"), H_ENTSEC)
    patch(os.path.join("src", "polyglot", "node_compat.c"), H_NODECOMPAT)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
