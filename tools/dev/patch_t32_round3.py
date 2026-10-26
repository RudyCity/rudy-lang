#!/usr/bin/env python3
"""T32 Round 3 — root the autograd chains in the three tensor-forward sites
(suites 193, 194, 217)."""
import io
import sys

ROOT = r"G:\project\rudy-lang"
fails = []


def rw(path, hunks):
    p = ROOT + "\\" + path.replace("/", "\\")
    data = io.open(p, "rb").read()
    crlf = b"\r\n" in data
    for old, new, expect in hunks:
        ob = old.encode("utf-8")
        nb = new.encode("utf-8")
        if crlf:
            ob = ob.replace(b"\n", b"\r\n")
            nb = nb.replace(b"\n", b"\r\n")
        n = data.count(ob)
        if n == 0 and nb in data:
            continue
        if n != expect:
            fails.append("%s count=%d expect=%d for %r..." % (path, n, expect, old[:60]))
            continue
        data = data.replace(ob, nb)
    io.open(p, "wb").write(data)
    print("PATCHED" if not fails else "PARTIAL", path)


# --------------------------- ai_advanced_arch.c LatentWorldModel (193) ------
rw("src/ai/ai_advanced_arch.c", [(
    "                memcpy(concat_sa->data + s_dim, a->data, (size_t)a_dim * sizeof(double));\n"
    "            }\n"
    "            ObjTensor* h = autogradReLU(autogradMatMul(concat_sa, AS_TENSOR(w1V)));\n"
    "            ObjTensor* delta_s = autogradMatMul(h, AS_TENSOR(w2V));\n"
    "            ObjTensor* next_s = autogradAdd(s, delta_s); // residual transition s_t+1 = s_t + delta\n"
    "            *outResult = OBJ_VAL(next_s);",
    "                memcpy(concat_sa->data + s_dim, a->data, (size_t)a_dim * sizeof(double));\n"
    "            }\n"
    "            push(OBJ_VAL(concat_sa)); /* T32: root across autograd allocations */\n"
    "            ObjTensor* h = autogradReLU(autogradMatMul(concat_sa, AS_TENSOR(w1V)));\n"
    "            push(OBJ_VAL(h)); /* T32 */\n"
    "            ObjTensor* delta_s = autogradMatMul(h, AS_TENSOR(w2V));\n"
    "            push(OBJ_VAL(delta_s)); /* T32 */\n"
    "            ObjTensor* next_s = autogradAdd(s, delta_s); // residual transition s_t+1 = s_t + delta\n"
    "            pop(); pop(); pop(); /* T32: delta_s, h, concat_sa */\n"
    "            *outResult = OBJ_VAL(next_s);", 1)])

# --------------------------- ai_frontier_arch.c ComplexLinear (194) ---------
rw("src/ai/ai_frontier_arch.c", [(
    "            // (Xr Wr - Xi Wi) + i(Xr Wi + Xi Wr)\n"
    "            ObjTensor* yr = autogradSub(autogradMatMul(xr, wr), autogradMatMul(xi, wi));\n"
    "            push(OBJ_VAL(yr));\n"
    "            ObjTensor* yi = autogradAdd(autogradMatMul(xr, wi), autogradMatMul(xi, wr));\n"
    "            push(OBJ_VAL(yi));",
    "            // (Xr Wr - Xi Wi) + i(Xr Wi + Xi Wr)\n"
    "            ObjTensor* t32mmR = autogradMatMul(xr, wr); /* T32: root each temp */\n"
    "            push(OBJ_VAL(t32mmR));\n"
    "            ObjTensor* t32mmI = autogradMatMul(xi, wi);\n"
    "            push(OBJ_VAL(t32mmI));\n"
    "            ObjTensor* yr = autogradSub(t32mmR, t32mmI);\n"
    "            push(OBJ_VAL(yr));\n"
    "            ObjTensor* t32mmR2 = autogradMatMul(xr, wi);\n"
    "            push(OBJ_VAL(t32mmR2));\n"
    "            ObjTensor* t32mmI2 = autogradMatMul(xi, wr);\n"
    "            push(OBJ_VAL(t32mmI2));\n"
    "            ObjTensor* yi = autogradAdd(t32mmR2, t32mmI2);\n"
    "            push(OBJ_VAL(yi));", 1), (
    "            pop(); // yi\n"
    "            pop(); // yr\n"
    "            pop(); // xi\n"
    "            pop(); // xr\n"
    "            *outResult = OBJ_VAL(out);",
    "            pop(); pop(); pop(); pop(); pop(); pop(); /* T32: yi, mmI2, mmR2, yr, mmI, mmR */\n"
    "            pop(); // xi\n"
    "            pop(); // xr\n"
    "            *outResult = OBJ_VAL(out);", 1)])

# --------------------------- nn_extra.c MultiheadAttention (217) ------------
rw("src/ai/nn_extra.c", [(
    "        ObjTensor* Q = autogradMatMul(x, q_w);\n"
    "        ObjTensor* K = autogradMatMul(x, k_w);\n"
    "        ObjTensor* V = autogradMatMul(x, v_w);\n"
    "\n"
    "        ObjTensor* Kt = tensorTranspose(K);\n"
    "        ObjTensor* scores = autogradMatMul(Q, Kt);\n"
    "        double scale = 1.0 / sqrt((double)q_w->shape[1]);\n"
    "        ObjTensor* scaledScores = autogradScalarMul(scores, scale);\n"
    "        ObjTensor* attnWeights = autogradSoftmax(scaledScores, -1);\n"
    "        ObjTensor* context = autogradMatMul(attnWeights, V);\n"
    "        ObjTensor* out = autogradMatMul(context, o_w);\n"
    "\n"
    "        *outResult = OBJ_VAL(out);",
    "        ObjTensor* Q = autogradMatMul(x, q_w);\n"
    "        push(OBJ_VAL(Q)); /* T32: root the attention chain */\n"
    "        ObjTensor* K = autogradMatMul(x, k_w);\n"
    "        push(OBJ_VAL(K)); /* T32 */\n"
    "        ObjTensor* V = autogradMatMul(x, v_w);\n"
    "        push(OBJ_VAL(V)); /* T32 */\n"
    "\n"
    "        ObjTensor* Kt = tensorTranspose(K);\n"
    "        push(OBJ_VAL(Kt)); /* T32 */\n"
    "        ObjTensor* scores = autogradMatMul(Q, Kt);\n"
    "        push(OBJ_VAL(scores)); /* T32 */\n"
    "        double scale = 1.0 / sqrt((double)q_w->shape[1]);\n"
    "        ObjTensor* scaledScores = autogradScalarMul(scores, scale);\n"
    "        push(OBJ_VAL(scaledScores)); /* T32 */\n"
    "        ObjTensor* attnWeights = autogradSoftmax(scaledScores, -1);\n"
    "        push(OBJ_VAL(attnWeights)); /* T32 */\n"
    "        ObjTensor* context = autogradMatMul(attnWeights, V);\n"
    "        push(OBJ_VAL(context)); /* T32 */\n"
    "        ObjTensor* out = autogradMatMul(context, o_w);\n"
    "\n"
    "        pop(); pop(); pop(); pop(); pop(); pop(); pop(); pop(); /* T32: context, attnWeights, scaledScores, scores, Kt, V, K, Q */\n"
    "        *outResult = OBJ_VAL(out);", 1)])

print("---")
if fails:
    for f in fails:
        print("  !!", f)
    sys.exit(1)
print("ROUND3_OK")
