#include "rudy/stdlib/builtin_internal.h"
#include "rudy/runtime/simd_vector.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static Value simdLinearNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    int out_feat = (int)AS_INT(args[2]);
    int in_feat = (int)AS_INT(args[3]);

    if (x->items.count < in_feat || w->items.count < out_feat * in_feat) {
        return OBJ_VAL(newList());
    }

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    for (int c = 0; c < out_feat; c++) {
        int offset = c * in_feat;
        double total = 0.0;
        for (int k = 0; k < in_feat; k++) {
            double xk = IS_NUMBER(x->items.values[k]) ? AS_NUMBER(x->items.values[k]) : 0.0;
            double wk = IS_NUMBER(w->items.values[offset + k]) ? AS_NUMBER(w->items.values[offset + k]) : 0.0;
            total += xk * wk;
        }
        res->items.values[c] = FLOAT_VAL(total);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdBatchLinearNative(int argCount, Value* args) {
    if (argCount < 5 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3]) || !IS_INT(args[4])) {
        return OBJ_VAL(newList());
    }
    ObjList* x_batch = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    int batch_size = (int)AS_INT(args[2]);
    int out_feat = (int)AS_INT(args[3]);
    int in_feat = (int)AS_INT(args[4]);

    if (x_batch->items.count < batch_size * in_feat || w->items.count < out_feat * in_feat) {
        return OBJ_VAL(newList());
    }

    int total_out = batch_size * out_feat;
    ObjList* res = newListWithCapacity(total_out);
    push(OBJ_VAL(res));

    for (int b = 0; b < batch_size; b++) {
        int b_offset = b * in_feat;
        int out_b_offset = b * out_feat;

        for (int c = 0; c < out_feat; c++) {
            int w_offset = c * in_feat;
            double total = 0.0;
            for (int k = 0; k < in_feat; k++) {
                double xk = IS_NUMBER(x_batch->items.values[b_offset + k]) ? AS_NUMBER(x_batch->items.values[b_offset + k]) : 0.0;
                double wk = IS_NUMBER(w->items.values[w_offset + k]) ? AS_NUMBER(w->items.values[w_offset + k]) : 0.0;
                total += xk * wk;
            }
            res->items.values[out_b_offset + c] = FLOAT_VAL(total);
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdCrossEntropyNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_INT(args[1])) return FLOAT_VAL(0.0);
    ObjList* logits = AS_LIST(args[0]);
    int target = (int)AS_INT(args[1]);
    if (logits->items.count == 0 || target < 0 || target >= logits->items.count) return FLOAT_VAL(0.0);

    double maxVal = -1e30, sumExp = 0.0;
    for (int i = 0; i < logits->items.count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        if (v > maxVal) maxVal = v;
    }
    for (int i = 0; i < logits->items.count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        sumExp += exp(v - maxVal);
    }
    double targetVal = IS_NUMBER(logits->items.values[target]) ? AS_NUMBER(logits->items.values[target]) : 0.0;
    return FLOAT_VAL(-((targetVal - maxVal) - log(sumExp)));
}

static Value simdCrossEntropyGradNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_INT(args[1])) return NONE_VAL;
    ObjList* logits = AS_LIST(args[0]);
    int target = (int)AS_INT(args[1]);
    int count = logits->items.count;
    if (count == 0 || target < 0 || target >= count) return NONE_VAL;

    double maxVal = -1e30, sumExp = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        if (v > maxVal) maxVal = v;
    }
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        sumExp += exp(v - maxVal);
    }
    double targetVal = IS_NUMBER(logits->items.values[target]) ? AS_NUMBER(logits->items.values[target]) : 0.0;
    double loss = -((targetVal - maxVal) - log(sumExp));

    ObjList* grads = newListWithCapacity(count);
    push(OBJ_VAL(grads));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(logits->items.values[i]) ? AS_NUMBER(logits->items.values[i]) : 0.0;
        double prob = exp(v - maxVal) / sumExp;
        double g = (i == target) ? (prob - 1.0) : prob;
        grads->items.values[i] = FLOAT_VAL(g);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("loss", 4)), FLOAT_VAL(loss));
    dictSet(res, OBJ_VAL(copyString("grads", 5)), OBJ_VAL(grads));
    pop();
    pop();
    return OBJ_VAL(res);
}

static Value simdAttentionContextNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2])) {
        return OBJ_VAL(newList());
    }
    ObjList* weights = AS_LIST(args[0]);
    ObjList* v_list = AS_LIST(args[1]);
    int dim = (int)AS_INT(args[2]);
    int seq_len = weights->items.count < v_list->items.count ? weights->items.count : v_list->items.count;

    if (seq_len == 0 || dim == 0) return OBJ_VAL(newList());

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    double* acc = (double*)calloc(dim, sizeof(double));
    if (!acc) {
        pop();
        return OBJ_VAL(newList());
    }

    for (int t = 0; t < seq_len; t++) {
        double w = IS_NUMBER(weights->items.values[t]) ? AS_NUMBER(weights->items.values[t]) : 0.0;
        if (fabs(w) < 1e-9 || !IS_LIST(v_list->items.values[t])) continue;
        ObjList* vt = AS_LIST(v_list->items.values[t]);
        int n = vt->items.count < dim ? vt->items.count : dim;

        for (int k = 0; k < n; k++) {
            double vk = IS_NUMBER(vt->items.values[k]) ? AS_NUMBER(vt->items.values[k]) : 0.0;
            acc[k] += w * vk;
        }
    }

    for (int d = 0; d < dim; d++) {
        out->items.values[d] = FLOAT_VAL(acc[d]);
    }
    free(acc);
    pop();
    return OBJ_VAL(out);
}

Value simdRoPENative(int argCount, Value* args) {
    if (argCount < 3 || !IS_LIST(args[0]) || !IS_INT(args[1]) || !IS_INT(args[2])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    int pos = (int)AS_INT(args[1]);
    int dim = (int)AS_INT(args[2]);
    double theta = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 10000.0;

    if (x->items.count < dim || dim % 2 != 0) {
        return OBJ_VAL(x);
    }

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    for (int i = 0; i < dim; i += 2) {
        double x0 = IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0;
        double x1 = IS_NUMBER(x->items.values[i+1]) ? AS_NUMBER(x->items.values[i+1]) : 0.0;
        double freq = 1.0 / pow(theta, (double)i / (double)dim);
        double angle = (double)pos * freq;
        double c = cos(angle);
        double s = sin(angle);
        out->items.values[i] = FLOAT_VAL(x0 * c - x1 * s);
        out->items.values[i+1] = FLOAT_VAL(x0 * s + x1 * c);
    }
    pop();
    return OBJ_VAL(out);
}

Value simdFlashAttentionNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2])) {
        return OBJ_VAL(newList());
    }
    ObjList* q = AS_LIST(args[0]);
    ObjList* k_list = AS_LIST(args[1]);
    ObjList* v_list = AS_LIST(args[2]);
    int dim = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : q->items.count;
    double scale = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : (dim > 0 ? (1.0 / sqrt((double)dim)) : 1.0);

    int seq_len = k_list->items.count < v_list->items.count ? k_list->items.count : v_list->items.count;
    if (seq_len == 0 || dim == 0 || q->items.count < dim) return OBJ_VAL(newList());

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    double* acc = (double*)calloc(dim, sizeof(double));
    if (!acc) {
        pop();
        return OBJ_VAL(newList());
    }

    double m = -1e30;
    double l = 0.0;

    for (int t = 0; t < seq_len; t++) {
        if (!IS_LIST(k_list->items.values[t]) || !IS_LIST(v_list->items.values[t])) continue;
        ObjList* kt = AS_LIST(k_list->items.values[t]);
        ObjList* vt = AS_LIST(v_list->items.values[t]);
        int n = kt->items.count < dim ? kt->items.count : dim;

        double dot_val = 0.0;
        for (int k = 0; k < n; k++) {
            double qk = IS_NUMBER(q->items.values[k]) ? AS_NUMBER(q->items.values[k]) : 0.0;
            double kk = IS_NUMBER(kt->items.values[k]) ? AS_NUMBER(kt->items.values[k]) : 0.0;
            dot_val += qk * kk;
        }
        double s = dot_val * scale;

        double m_new = s > m ? s : m;
        double alpha = exp(m - m_new);
        double beta = exp(s - m_new);
        l = l * alpha + beta;

        int vn = vt->items.count < dim ? vt->items.count : dim;
        for (int d = 0; d < vn; d++) {
            double vd = IS_NUMBER(vt->items.values[d]) ? AS_NUMBER(vt->items.values[d]) : 0.0;
            acc[d] = acc[d] * alpha + beta * vd;
        }
        m = m_new;
    }

    double inv_l = l > 1e-12 ? (1.0 / l) : 1.0;
    for (int d = 0; d < dim; d++) {
        out->items.values[d] = FLOAT_VAL(acc[d] * inv_l);
    }
    free(acc);
    pop();
    return OBJ_VAL(out);
}

void registerBuiltinStdlibSimdNeural(ObjModule* simdMod) {
    defineNativeInTable(&simdMod->globals, "linear", simdLinearNative, 4);
    defineNativeInTable(&simdMod->globals, "batch_linear", simdBatchLinearNative, 5);
    defineNativeInTable(&simdMod->globals, "attention_context", simdAttentionContextNative, 3);
    defineNativeInTable(&simdMod->globals, "rope", simdRoPENative, -1);
    defineNativeInTable(&simdMod->globals, "flash_attention", simdFlashAttentionNative, -1);
    defineNativeInTable(&simdMod->globals, "cross_entropy", simdCrossEntropyNative, 2);
    defineNativeInTable(&simdMod->globals, "cross_entropy_grad", simdCrossEntropyGradNative, 2);
}
