#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/dynlib.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static double g_base3_lut[243][5];
static bool g_base3_lut_inited = false;

static void initBase3Lut(void) {
    if (g_base3_lut_inited) return;
    for (int b = 0; b < 243; b++) {
        int val = b;
        for (int i = 0; i < 5; i++) {
            int rem = val % 3;
            val /= 3;
            g_base3_lut[b][i] = (rem == 0) ? 0.0 : ((rem == 1) ? 1.0 : -1.0);
        }
    }
    g_base3_lut_inited = true;
}

static Value simdTernaryGemmNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    ObjList* packed = AS_LIST(args[1]);
    int out_feat = (int)AS_INT(args[2]);
    int in_feat = (int)AS_INT(args[3]);
    double gamma = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 1.0;

    if (x->items.count < in_feat) return OBJ_VAL(newList());

    initBase3Lut();

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    int byte_idx = 0;

    for (int c = 0; c < out_feat; c++) {
        double acc = 0.0;
        int k = 0;
        while (k < in_feat) {
            int byte_val = (byte_idx < packed->items.count && IS_INT(packed->items.values[byte_idx])) ? (int)AS_INT(packed->items.values[byte_idx]) : 0;
            byte_idx++;
            if (byte_val < 0 || byte_val >= 243) byte_val = 0;
            const double* trits = g_base3_lut[byte_val];
            int trits_to_process = (in_feat - k < 5) ? (in_feat - k) : 5;
            for (int t = 0; t < trits_to_process; t++) {
                double xk = IS_NUMBER(x->items.values[k + t]) ? AS_NUMBER(x->items.values[k + t]) : 0.0;
                acc += xk * trits[t];
            }
            k += trits_to_process;
        }
        res->items.values[c] = FLOAT_VAL(acc * gamma);
    }

    pop();
    return OBJ_VAL(res);
}

static Value simdSpeculativeVerifyNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return NONE_VAL;
    ObjList* draft = AS_LIST(args[0]);
    ObjList* target_logits = AS_LIST(args[1]);

    int K = draft->items.count;
    ObjList* accepted = newList();
    push(OBJ_VAL(accepted));

    int num_acc = 0;
    int bonus_tok = -1;

    for (int i = 0; i < K; i++) {
        int dt = (int)AS_INT(draft->items.values[i]);
        if (i < target_logits->items.count && IS_LIST(target_logits->items.values[i])) {
            ObjList* logits = AS_LIST(target_logits->items.values[i]);
            int best_target = 0;
            double max_logit = -1e30;
            for (int v = 0; v < logits->items.count; v++) {
                double val = IS_NUMBER(logits->items.values[v]) ? AS_NUMBER(logits->items.values[v]) : 0.0;
                if (val > max_logit) {
                    max_logit = val;
                    best_target = v;
                }
            }
            if (dt == best_target) {
                listAppend(accepted, INT_VAL(dt));
                num_acc++;
            } else {
                bonus_tok = best_target;
                break;
            }
        }
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("accepted", 8)), OBJ_VAL(accepted));
    dictSet(res, OBJ_VAL(copyString("num_accepted", 12)), INT_VAL(num_acc));
    dictSet(res, OBJ_VAL(copyString("bonus_token", 11)), INT_VAL(bonus_tok));
    pop();
    pop();
    return OBJ_VAL(res);
}

static Value simdPagedAttentionNative(int argCount, Value* args) {
    if (argCount < 6 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2]) || !IS_LIST(args[3]) || !IS_INT(args[4]) || !IS_INT(args[5])) {
        return OBJ_VAL(newList());
    }
    ObjList* q = AS_LIST(args[0]);
    ObjList* block_table = AS_LIST(args[1]);
    ObjList* k_pool = AS_LIST(args[2]);
    ObjList* v_pool = AS_LIST(args[3]);
    int page_size = (int)AS_INT(args[4]);
    int dim = (int)AS_INT(args[5]);
    double scale = (argCount >= 7 && IS_NUMBER(args[6])) ? AS_NUMBER(args[6]) : (1.0 / sqrt((double)dim));

    int num_blocks = block_table->items.count;
    if (num_blocks == 0 || page_size <= 0 || dim <= 0 || q->items.count < dim) return OBJ_VAL(newList());

    ObjList* out = newListWithCapacity(dim);
    push(OBJ_VAL(out));

    double* acc = (double*)calloc(dim, sizeof(double));
    if (!acc) {
        pop();
        return OBJ_VAL(newList());
    }

    double m = -1e30;
    double l = 0.0;

    for (int b = 0; b < num_blocks; b++) {
        int blk_idx = (int)AS_INT(block_table->items.values[b]);
        if (blk_idx < 0 || blk_idx >= k_pool->items.count || blk_idx >= v_pool->items.count) continue;
        if (!IS_LIST(k_pool->items.values[blk_idx]) || !IS_LIST(v_pool->items.values[blk_idx])) continue;

        ObjList* k_block = AS_LIST(k_pool->items.values[blk_idx]);
        ObjList* v_block = AS_LIST(v_pool->items.values[blk_idx]);
        int tokens_in_block = k_block->items.count < page_size ? k_block->items.count : page_size;

        for (int p = 0; p < tokens_in_block; p++) {
            if (!IS_LIST(k_block->items.values[p]) || !IS_LIST(v_block->items.values[p])) continue;
            ObjList* kt = AS_LIST(k_block->items.values[p]);
            ObjList* vt = AS_LIST(v_block->items.values[p]);
            int n = kt->items.count < dim ? kt->items.count : dim;

            double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
            int k = 0;
            for (; k + 4 <= n; k += 4) {
                double q0 = IS_NUMBER(q->items.values[k+0]) ? AS_NUMBER(q->items.values[k+0]) : 0.0;
                double k0 = IS_NUMBER(kt->items.values[k+0]) ? AS_NUMBER(kt->items.values[k+0]) : 0.0;
                sum0 += q0 * k0;

                double q1 = IS_NUMBER(q->items.values[k+1]) ? AS_NUMBER(q->items.values[k+1]) : 0.0;
                double k1 = IS_NUMBER(kt->items.values[k+1]) ? AS_NUMBER(kt->items.values[k+1]) : 0.0;
                sum1 += q1 * k1;

                double q2 = IS_NUMBER(q->items.values[k+2]) ? AS_NUMBER(q->items.values[k+2]) : 0.0;
                double k2 = IS_NUMBER(kt->items.values[k+2]) ? AS_NUMBER(kt->items.values[k+2]) : 0.0;
                sum2 += q2 * k2;

                double q3 = IS_NUMBER(q->items.values[k+3]) ? AS_NUMBER(q->items.values[k+3]) : 0.0;
                double k3 = IS_NUMBER(kt->items.values[k+3]) ? AS_NUMBER(kt->items.values[k+3]) : 0.0;
                sum3 += q3 * k3;
            }
            double dot_val = sum0 + sum1 + sum2 + sum3;
            for (; k < n; k++) {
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
    }

    double inv_l = l > 1e-12 ? (1.0 / l) : 1.0;
    for (int d = 0; d < dim; d++) {
        out->items.values[d] = FLOAT_VAL(acc[d] * inv_l);
    }
    free(acc);
    pop();
    return OBJ_VAL(out);
}

static Value simdQuantizeKvNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    if (count == 0) return NONE_VAL;

    double max_abs = 0.0;
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? fabs(AS_NUMBER(list->items.values[i])) : 0.0;
        if (v > max_abs) max_abs = v;
    }
    double scale = max_abs > 1e-8 ? (max_abs / 127.0) : 1.0;
    double inv_scale = 1.0 / scale;

    ObjList* int8_list = newListWithCapacity(count);
    push(OBJ_VAL(int8_list));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
        int q = (int)round(v * inv_scale);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        int8_list->items.values[i] = INT_VAL(q);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("int8", 4)), OBJ_VAL(int8_list));
    dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(scale));
    pop();
    pop();
    return OBJ_VAL(res);
}

static Value simdQuantizeAnyBitNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int bits = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8;
    int count = list->items.count;
    if (count == 0) return NONE_VAL;

    if (bits <= 1) {
        double sum_abs = 0.0;
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? fabs(AS_NUMBER(list->items.values[i])) : 0.0;
            sum_abs += v;
        }
        double gamma = count > 0 ? (sum_abs / (double)count) : 1.0;
        if (gamma < 1e-8) gamma = 1.0;
        double threshold = 0.5 * gamma;

        ObjList* qlist = newListWithCapacity(count);
        push(OBJ_VAL(qlist));
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            int q = (v > threshold) ? 1 : ((v < -threshold) ? -1 : 0);
            qlist->items.values[i] = INT_VAL(q);
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("quantized", 9)), OBJ_VAL(qlist));
        dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(gamma));
        dictSet(res, OBJ_VAL(copyString("bits", 4)), INT_VAL(1));
        pop(); pop();
        return OBJ_VAL(res);
    } else if (bits >= 32) {
        ObjList* qlist = newListWithCapacity(count);
        push(OBJ_VAL(qlist));
        for (int i = 0; i < count; i++) {
            qlist->items.values[i] = list->items.values[i];
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("quantized", 9)), OBJ_VAL(qlist));
        dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(1.0));
        dictSet(res, OBJ_VAL(copyString("bits", 4)), INT_VAL(32));
        pop(); pop();
        return OBJ_VAL(res);
    } else {
        int max_val = (1 << (bits - 1)) - 1;
        int min_val = -(1 << (bits - 1));

        double max_abs = 0.0;
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? fabs(AS_NUMBER(list->items.values[i])) : 0.0;
            if (v > max_abs) max_abs = v;
        }
        double scale = max_abs > 1e-8 ? (max_abs / (double)max_val) : 1.0;
        double inv_scale = 1.0 / scale;

        ObjList* qlist = newListWithCapacity(count);
        push(OBJ_VAL(qlist));
        for (int i = 0; i < count; i++) {
            double v = IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0;
            int q = (int)round(v * inv_scale);
            if (q > max_val) q = max_val;
            if (q < min_val) q = min_val;
            qlist->items.values[i] = INT_VAL(q);
        }
        ObjDict* res = newDict();
        push(OBJ_VAL(res));
        dictSet(res, OBJ_VAL(copyString("quantized", 9)), OBJ_VAL(qlist));
        dictSet(res, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(scale));
        dictSet(res, OBJ_VAL(copyString("bits", 4)), INT_VAL(bits));
        pop(); pop();
        return OBJ_VAL(res);
    }
}

static Value simdDequantizeAnyBitNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* qlist = AS_LIST(args[0]);
    double scale = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    int count = qlist->items.count;

    ObjList* out = newListWithCapacity(count);
    push(OBJ_VAL(out));
    for (int i = 0; i < count; i++) {
        double v = IS_NUMBER(qlist->items.values[i]) ? AS_NUMBER(qlist->items.values[i]) : 0.0;
        out->items.values[i] = FLOAT_VAL(v * scale);
    }
    pop();
    return OBJ_VAL(out);
}

static Value simdFlexibleGemmNative(int argCount, Value* args) {
    if (argCount < 6 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[4]) || !IS_INT(args[5])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    double scale = IS_NUMBER(args[2]) ? AS_NUMBER(args[2]) : 1.0;
    int bits = IS_INT(args[3]) ? (int)AS_INT(args[3]) : 8;
    (void)bits;
    int out_feat = (int)AS_INT(args[4]);
    int in_feat = (int)AS_INT(args[5]);

    if (x->items.count < in_feat || w->items.count < out_feat * in_feat) return OBJ_VAL(newList());

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    for (int c = 0; c < out_feat; c++) {
        int w_offset = c * in_feat;
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        int k = 0;
        for (; k + 4 <= in_feat; k += 4) {
            double x0 = IS_NUMBER(x->items.values[k+0]) ? AS_NUMBER(x->items.values[k+0]) : 0.0;
            double w0 = IS_NUMBER(w->items.values[w_offset+k+0]) ? AS_NUMBER(w->items.values[w_offset+k+0]) : 0.0;
            sum0 += x0 * w0;

            double x1 = IS_NUMBER(x->items.values[k+1]) ? AS_NUMBER(x->items.values[k+1]) : 0.0;
            double w1 = IS_NUMBER(w->items.values[w_offset+k+1]) ? AS_NUMBER(w->items.values[w_offset+k+1]) : 0.0;
            sum1 += x1 * w1;

            double x2 = IS_NUMBER(x->items.values[k+2]) ? AS_NUMBER(x->items.values[k+2]) : 0.0;
            double w2 = IS_NUMBER(w->items.values[w_offset+k+2]) ? AS_NUMBER(w->items.values[w_offset+k+2]) : 0.0;
            sum2 += x2 * w2;

            double x3 = IS_NUMBER(x->items.values[k+3]) ? AS_NUMBER(x->items.values[k+3]) : 0.0;
            double w3 = IS_NUMBER(w->items.values[w_offset+k+3]) ? AS_NUMBER(w->items.values[w_offset+k+3]) : 0.0;
            sum3 += x3 * w3;
        }
        double dot_val = sum0 + sum1 + sum2 + sum3;
        for (; k < in_feat; k++) {
            double xk = IS_NUMBER(x->items.values[k]) ? AS_NUMBER(x->items.values[k]) : 0.0;
            double wk = IS_NUMBER(w->items.values[w_offset+k]) ? AS_NUMBER(w->items.values[w_offset+k]) : 0.0;
            dot_val += xk * wk;
        }
        res->items.values[c] = FLOAT_VAL(dot_val * scale);
    }
    pop();
    return OBJ_VAL(res);
}

static inline uint16_t float_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(float));
    uint32_t lsb = (x >> 16) & 1;
    uint32_t rounding_bias = 0x7FFF + lsb;
    x += rounding_bias;
    return (uint16_t)(x >> 16);
}

static inline float bf16_to_float(uint16_t bf) {
    uint32_t x = ((uint32_t)bf) << 16;
    float f;
    memcpy(&f, &x, sizeof(float));
    return f;
}

static Value simdFp32ToBf16Native(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* in = AS_LIST(args[0]);
    int count = in->items.count;

    ObjList* out = newListWithCapacity(count);
    push(OBJ_VAL(out));
    for (int i = 0; i < count; i++) {
        float f = (float)(IS_NUMBER(in->items.values[i]) ? AS_NUMBER(in->items.values[i]) : 0.0);
        uint16_t bf = float_to_bf16(f);
        out->items.values[i] = INT_VAL((int)bf);
    }
    pop();
    return OBJ_VAL(out);
}

static Value simdBf16ToFp32Native(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(newList());
    if (IS_STRING(args[0])) {
        ObjString* str = AS_STRING(args[0]);
        int count = str->length / 2;
        const uint16_t* u16 = (const uint16_t*)objStringChars(str);
        ObjList* out = newListWithCapacity(count);
        push(OBJ_VAL(out));
        for (int i = 0; i < count; i++) {
            out->items.values[i] = FLOAT_VAL((double)bf16_to_float(u16[i]));
        }
        pop();
        return OBJ_VAL(out);
    }
    if (!IS_LIST(args[0])) return OBJ_VAL(newList());
    ObjList* in = AS_LIST(args[0]);
    int count = in->items.count;

    ObjList* out = newListWithCapacity(count);
    push(OBJ_VAL(out));
    for (int i = 0; i < count; i++) {
        uint16_t bf = (uint16_t)(IS_INT(in->items.values[i]) ? AS_INT(in->items.values[i]) : 0);
        float f = bf16_to_float(bf);
        out->items.values[i] = FLOAT_VAL((double)f);
    }
    pop();
    return OBJ_VAL(out);
}

static Value simdBf16GemmNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || (!IS_LIST(args[1]) && !IS_STRING(args[1])) ||
        !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
    ObjList* x = AS_LIST(args[0]);
    int out_feat = (int)AS_INT(args[2]);
    int in_feat = (int)AS_INT(args[3]);
    if (x->items.count < in_feat) return OBJ_VAL(newList());

    bool is_str = IS_STRING(args[1]);
    ObjList* w_list = is_str ? NULL : AS_LIST(args[1]);
    const uint16_t* w_str = is_str ? (const uint16_t*)objStringChars(AS_STRING(args[1])) : NULL;
    if (is_str && AS_STRING(args[1])->length < out_feat * in_feat * 2) return OBJ_VAL(newList());
    if (!is_str && w_list->items.count < out_feat * in_feat) return OBJ_VAL(newList());

    ObjList* res = newListWithCapacity(out_feat);
    push(OBJ_VAL(res));

    for (int c = 0; c < out_feat; c++) {
        int w_offset = c * in_feat;
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        int k = 0;
        for (; k + 4 <= in_feat; k += 4) {
            double x0 = IS_NUMBER(x->items.values[k+0]) ? AS_NUMBER(x->items.values[k+0]) : 0.0;
            uint16_t bf0 = is_str ? w_str[w_offset+k+0] : (uint16_t)(IS_INT(w_list->items.values[w_offset+k+0]) ? AS_INT(w_list->items.values[w_offset+k+0]) : 0);
            sum0 += x0 * (double)bf16_to_float(bf0);

            double x1 = IS_NUMBER(x->items.values[k+1]) ? AS_NUMBER(x->items.values[k+1]) : 0.0;
            uint16_t bf1 = is_str ? w_str[w_offset+k+1] : (uint16_t)(IS_INT(w_list->items.values[w_offset+k+1]) ? AS_INT(w_list->items.values[w_offset+k+1]) : 0);
            sum1 += x1 * (double)bf16_to_float(bf1);

            double x2 = IS_NUMBER(x->items.values[k+2]) ? AS_NUMBER(x->items.values[k+2]) : 0.0;
            uint16_t bf2 = is_str ? w_str[w_offset+k+2] : (uint16_t)(IS_INT(w_list->items.values[w_offset+k+2]) ? AS_INT(w_list->items.values[w_offset+k+2]) : 0);
            sum2 += x2 * (double)bf16_to_float(bf2);

            double x3 = IS_NUMBER(x->items.values[k+3]) ? AS_NUMBER(x->items.values[k+3]) : 0.0;
            uint16_t bf3 = is_str ? w_str[w_offset+k+3] : (uint16_t)(IS_INT(w_list->items.values[w_offset+k+3]) ? AS_INT(w_list->items.values[w_offset+k+3]) : 0);
            sum3 += x3 * (double)bf16_to_float(bf3);
        }
        double dot_val = sum0 + sum1 + sum2 + sum3;
        for (; k < in_feat; k++) {
            double xk = IS_NUMBER(x->items.values[k]) ? AS_NUMBER(x->items.values[k]) : 0.0;
            uint16_t bfk = is_str ? w_str[w_offset+k] : (uint16_t)(IS_INT(w_list->items.values[w_offset+k]) ? AS_INT(w_list->items.values[w_offset+k]) : 0);
            dot_val += xk * (double)bf16_to_float(bfk);
        }
        res->items.values[c] = FLOAT_VAL(dot_val);
    }
    pop();
    return OBJ_VAL(res);
}

static Value simdRingBufferKvNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2]) || !IS_LIST(args[3])) return NONE_VAL;
    ObjList* k_list = AS_LIST(args[0]);
    ObjList* v_list = AS_LIST(args[1]);
    Value new_k = args[2];
    Value new_v = args[3];
    int max_len = (argCount >= 5 && IS_INT(args[4])) ? (int)AS_INT(args[4]) : 2048;
    int sinks = (argCount >= 6 && IS_INT(args[5])) ? (int)AS_INT(args[5]) : 4;

    listAppend(k_list, new_k);
    listAppend(v_list, new_v);

    if (k_list->items.count > max_len && max_len > sinks + 1) {
        int evict_idx = sinks;
        for (int i = evict_idx; i < k_list->items.count - 1; i++) {
            k_list->items.values[i] = k_list->items.values[i + 1];
            v_list->items.values[i] = v_list->items.values[i + 1];
        }
        k_list->items.count--;
        v_list->items.count--;
    }
    return INT_VAL(k_list->items.count);
}

static Value simdSampleTopPNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return INT_VAL(0);
    ObjList* probs = AS_LIST(args[0]);
    double top_p = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.9;
    int n = probs->items.count;
    if (n == 0) return INT_VAL(0);

    double max_p = 0.0;
    int best_tok = 0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p > max_p) {
            max_p = p;
            best_tok = i;
        }
    }
    if (max_p >= top_p) return INT_VAL(best_tok);

    double r = ((double)rand() / (double)RAND_MAX);
    double cum = 0.0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        cum += p;
        if (cum >= r) return INT_VAL(i);
    }
    return INT_VAL(best_tok);
}

static Value simdSampleMinPNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return INT_VAL(0);
    ObjList* probs = AS_LIST(args[0]);
    double min_p = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.05;
    int n = probs->items.count;
    if (n == 0) return INT_VAL(0);

    double max_p = 0.0;
    int best_tok = 0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p > max_p) {
            max_p = p;
            best_tok = i;
        }
    }

    double threshold = min_p * max_p;
    double sum_valid = 0.0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p >= threshold) sum_valid += p;
    }

    if (sum_valid < 1e-8) return INT_VAL(best_tok);

    double r = ((double)rand() / (double)RAND_MAX) * sum_valid;
    double cum = 0.0;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(probs->items.values[i]) ? AS_NUMBER(probs->items.values[i]) : 0.0;
        if (p >= threshold) {
            cum += p;
            if (cum >= r) return INT_VAL(i);
        }
    }
    return INT_VAL(best_tok);
}

static Value simdPrefixCacheMatchNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return INT_VAL(0);
    ObjList* curr = AS_LIST(args[0]);
    ObjList* cached = AS_LIST(args[1]);

    int match_len = 0;
    int max_check = curr->items.count < cached->items.count ? curr->items.count : cached->items.count;

    for (int i = 0; i < max_check; i++) {
        int t0 = IS_INT(curr->items.values[i]) ? (int)AS_INT(curr->items.values[i]) : -1;
        int t1 = IS_INT(cached->items.values[i]) ? (int)AS_INT(cached->items.values[i]) : -2;
        if (t0 == t1) {
            match_len++;
        } else {
            break;
        }
    }
    return INT_VAL(match_len);
}


static Value simdMseLossNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return FLOAT_VAL(0.0);
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int n = a->items.count < b->items.count ? a->items.count : b->items.count;
    if (n == 0) return FLOAT_VAL(0.0);
    double sumSq = 0.0;
    for (int i = 0; i < n; i++) {
        double va = IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0;
        double vb = IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0;
        double diff = va - vb;
        sumSq += diff * diff;
    }
    return FLOAT_VAL(sumSq / (double)n);
}

static Value simdAdamStepNative(int argCount, Value* args) {
    // args: [params_list, grads_list, m_list, v_list, lr, beta1, beta2, eps, step]
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_LIST(args[2]) || !IS_LIST(args[3])) return NONE_VAL;
    ObjList* params = AS_LIST(args[0]);
    ObjList* grads = AS_LIST(args[1]);
    ObjList* m = AS_LIST(args[2]);
    ObjList* v = AS_LIST(args[3]);
    double lr = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 0.001;
    double beta1 = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 0.9;
    double beta2 = (argCount >= 7 && IS_NUMBER(args[6])) ? AS_NUMBER(args[6]) : 0.999;
    double eps = (argCount >= 8 && IS_NUMBER(args[7])) ? AS_NUMBER(args[7]) : 1e-8;
    int step = (argCount >= 9 && IS_INT(args[8])) ? (int)AS_INT(args[8]) : 1;

    double bias1 = 1.0 - pow(beta1, (double)step);
    double bias2 = 1.0 - pow(beta2, (double)step);
    int n = params->items.count;
    for (int i = 0; i < n; i++) {
        double p = IS_NUMBER(params->items.values[i]) ? AS_NUMBER(params->items.values[i]) : 0.0;
        double g = (i < grads->items.count && IS_NUMBER(grads->items.values[i])) ? AS_NUMBER(grads->items.values[i]) : 0.0;
        double mi = (i < m->items.count && IS_NUMBER(m->items.values[i])) ? AS_NUMBER(m->items.values[i]) : 0.0;
        double vi = (i < v->items.count && IS_NUMBER(v->items.values[i])) ? AS_NUMBER(v->items.values[i]) : 0.0;

        mi = beta1 * mi + (1.0 - beta1) * g;
        vi = beta2 * vi + (1.0 - beta2) * g * g;

        if (i < m->items.count) m->items.values[i] = FLOAT_VAL(mi);
        if (i < v->items.count) v->items.values[i] = FLOAT_VAL(vi);

        double mHat = mi / (bias1 > 1e-12 ? bias1 : 1.0);
        double vHat = vi / (bias2 > 1e-12 ? bias2 : 1.0);

        params->items.values[i] = FLOAT_VAL(p - lr * mHat / (sqrt(vHat) + eps));
    }
    return NONE_VAL;
}


// 48. cuda GPU module
#ifdef _WIN32
typedef int (*fn_cuda_is_avail)(void);
typedef const char* (*fn_cuda_get_name)(void);
typedef int (*fn_cuda_matmul)(const float*, const float*, float*, int, int, int);
typedef int (*fn_cuda_rmsnorm)(const float*, float*, int, float);
typedef int (*fn_cuda_swiglu)(const float*, const float*, float*, int);
typedef int (*fn_cuda_gelu)(const float*, float*, int);
typedef int (*fn_cuda_rope)(const float*, float*, int, int, float);
typedef int (*fn_cuda_adam)(float*, const float*, float*, float*, int, float, float, float, float, int);
typedef int (*fn_cuda_ternary_gemm)(const float*, const signed char*, float*, int, int, float);
typedef int (*fn_cuda_ternary_gemm_2bit)(const float*, const unsigned char*, float*, int, int, float);

static HMODULE g_cuda_dll = NULL;
static fn_cuda_is_avail g_cuda_is_avail = NULL;
static fn_cuda_get_name g_cuda_get_name = NULL;
static fn_cuda_matmul g_cuda_matmul = NULL;
static fn_cuda_rmsnorm g_cuda_rmsnorm = NULL;
static fn_cuda_swiglu g_cuda_swiglu = NULL;
static fn_cuda_gelu g_cuda_gelu = NULL;
static fn_cuda_rope g_cuda_rope = NULL;
static fn_cuda_adam g_cuda_adam = NULL;
static fn_cuda_ternary_gemm g_cuda_ternary_gemm = NULL;
static fn_cuda_ternary_gemm_2bit g_cuda_ternary_gemm_2bit = NULL;

static void ensureCudaLoaded(void) {
    if (g_cuda_dll != NULL) return;
    /* B-6: resolve beside the executable instead of letting the CWD supply a
     * bare "rudy_cuda.dll" or the relative build path. */
    g_cuda_dll = rudyLoadLibraryBesideExecutable("rudy_cuda.dll", 0);
    if (g_cuda_dll) {
        g_cuda_is_avail = (fn_cuda_is_avail)GetProcAddress(g_cuda_dll, "rudy_cuda_is_available");
        g_cuda_get_name = (fn_cuda_get_name)GetProcAddress(g_cuda_dll, "rudy_cuda_get_device_name");
        g_cuda_matmul = (fn_cuda_matmul)GetProcAddress(g_cuda_dll, "rudy_cuda_matmul_f32");
        g_cuda_rmsnorm = (fn_cuda_rmsnorm)GetProcAddress(g_cuda_dll, "rudy_cuda_rmsnorm_f32");
        g_cuda_swiglu = (fn_cuda_swiglu)GetProcAddress(g_cuda_dll, "rudy_cuda_swiglu_f32");
        g_cuda_gelu = (fn_cuda_gelu)GetProcAddress(g_cuda_dll, "rudy_cuda_gelu_f32");
        g_cuda_rope = (fn_cuda_rope)GetProcAddress(g_cuda_dll, "rudy_cuda_rope_f32");
        g_cuda_adam = (fn_cuda_adam)GetProcAddress(g_cuda_dll, "rudy_cuda_adam_step_f32");
        g_cuda_ternary_gemm = (fn_cuda_ternary_gemm)GetProcAddress(g_cuda_dll, "rudy_cuda_ternary_gemm_f32");
        g_cuda_ternary_gemm_2bit = (fn_cuda_ternary_gemm_2bit)GetProcAddress(g_cuda_dll, "rudy_cuda_ternary_gemm_2bit_f32");
    }
}
#endif


static Value cudaMatmulNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return OBJ_VAL(newList());
#ifdef _WIN32
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int M = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    int N = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : b->items.count;
    int K = (argCount >= 5 && IS_INT(args[4])) ? (int)AS_INT(args[4]) : a->items.count;
    ensureCudaLoaded();
    if (g_cuda_matmul && a->items.count == M * K && b->items.count == K * N) {
        float* h_A = (float*)malloc(M * K * sizeof(float));
        float* h_B = (float*)malloc(K * N * sizeof(float));
        float* h_C = (float*)malloc(M * N * sizeof(float));
        for (int i = 0; i < M * K; i++) h_A[i] = (float)(IS_NUMBER(a->items.values[i]) ? AS_NUMBER(a->items.values[i]) : 0.0);
        for (int i = 0; i < K * N; i++) h_B[i] = (float)(IS_NUMBER(b->items.values[i]) ? AS_NUMBER(b->items.values[i]) : 0.0);

        if (g_cuda_matmul(h_A, h_B, h_C, M, N, K)) {
            ObjList* res = newListWithCapacity(M * N);
            push(OBJ_VAL(res));
            for (int i = 0; i < M * N; i++) res->items.values[i] = FLOAT_VAL(h_C[i]);
            pop();
            free(h_A); free(h_B); free(h_C);
            return OBJ_VAL(res);
        }
        free(h_A); free(h_B); free(h_C);
    }
#endif
    return simdMatmul2dNative(argCount, args);
}

static Value cudaRmsNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    int count = list->items.count;
    if (count == 0) return OBJ_VAL(newList());
#ifdef _WIN32
    double eps = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-6;
    ensureCudaLoaded();
    if (g_cuda_rmsnorm) {
        float* h_x = (float*)malloc(count * sizeof(float));
        float* h_out = (float*)malloc(count * sizeof(float));
        for (int i = 0; i < count; i++) h_x[i] = (float)(IS_NUMBER(list->items.values[i]) ? AS_NUMBER(list->items.values[i]) : 0.0);

        if (g_cuda_rmsnorm(h_x, h_out, count, (float)eps)) {
            ObjList* res = newListWithCapacity(count);
            push(OBJ_VAL(res));
            for (int i = 0; i < count; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_x); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_x); free(h_out);
    }
#endif
    return simdRmsNormNative(argCount, args);
}

static Value cudaSwigluNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return NONE_VAL;
#ifdef _WIN32
    ObjList* gate = AS_LIST(args[0]);
    ObjList* up = AS_LIST(args[1]);
    int count = gate->items.count < up->items.count ? gate->items.count : up->items.count;
    ensureCudaLoaded();
    if (g_cuda_swiglu) {
        float* h_gate = (float*)malloc(count * sizeof(float));
        float* h_up = (float*)malloc(count * sizeof(float));
        float* h_out = (float*)malloc(count * sizeof(float));
        for (int i = 0; i < count; i++) {
            h_gate[i] = (float)(IS_NUMBER(gate->items.values[i]) ? AS_NUMBER(gate->items.values[i]) : 0.0);
            h_up[i] = (float)(IS_NUMBER(up->items.values[i]) ? AS_NUMBER(up->items.values[i]) : 0.0);
        }

        if (g_cuda_swiglu(h_gate, h_up, h_out, count)) {
            ObjList* res = newListWithCapacity(count);
            push(OBJ_VAL(res));
            for (int i = 0; i < count; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_gate); free(h_up); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_gate); free(h_up); free(h_out);
    }
#endif
    Value siluGate = simdSiluNative(1, args);
    Value mulArgs[2] = { siluGate, args[1] };
    return simdMulNative(2, mulArgs);
}

static Value cudaGeluNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
#ifdef _WIN32
    ObjList* x = AS_LIST(args[0]);
    int N = x->items.count;
    ensureCudaLoaded();
    if (g_cuda_gelu) {
        float* h_in = (float*)malloc(N * sizeof(float));
        float* h_out = (float*)malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) h_in[i] = (float)(IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0);
        if (g_cuda_gelu(h_in, h_out, N)) {
            ObjList* res = newListWithCapacity(N);
            push(OBJ_VAL(res));
            for (int i = 0; i < N; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_in); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_in); free(h_out);
    }
#endif
    return simdGeluNative(argCount, args);
}

static Value cudaRopeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return OBJ_VAL(newList());
#ifdef _WIN32
    ObjList* x = AS_LIST(args[0]);
    int dim = x->items.count;
    int pos = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    if (argCount >= 3 && IS_INT(args[2])) dim = (int)AS_INT(args[2]);
    double theta = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 10000.0;
    ensureCudaLoaded();
    if (g_cuda_rope) {
        float* h_in = (float*)malloc(dim * sizeof(float));
        float* h_out = (float*)malloc(dim * sizeof(float));
        for (int i = 0; i < dim; i++) h_in[i] = (float)(IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0);
        if (g_cuda_rope(h_in, h_out, pos, dim, (float)theta)) {
            ObjList* res = newListWithCapacity(dim);
            push(OBJ_VAL(res));
            for (int i = 0; i < dim; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
            pop();
            free(h_in); free(h_out);
            return OBJ_VAL(res);
        }
        free(h_in); free(h_out);
    }
#endif
    return simdRoPENative(argCount, args);
}

static Value cudaAdamStepNative(int argCount, Value* args) {
#ifdef _WIN32
    ensureCudaLoaded();
    if (g_cuda_adam && argCount >= 9 && IS_LIST(args[0]) && IS_LIST(args[1]) && IS_LIST(args[2]) && IS_LIST(args[3])) {
        ObjList* params = AS_LIST(args[0]);
        ObjList* grads = AS_LIST(args[1]);
        ObjList* m_list = AS_LIST(args[2]);
        ObjList* v_list = AS_LIST(args[3]);
        int count = params->items.count;
        double lr = IS_NUMBER(args[4]) ? AS_NUMBER(args[4]) : 0.001;
        double beta1 = IS_NUMBER(args[5]) ? AS_NUMBER(args[5]) : 0.9;
        double beta2 = IS_NUMBER(args[6]) ? AS_NUMBER(args[6]) : 0.999;
        double eps = IS_NUMBER(args[7]) ? AS_NUMBER(args[7]) : 1e-8;
        int step = (argCount >= 9 && IS_INT(args[8])) ? (int)AS_INT(args[8]) : 1;

        float* h_p = (float*)malloc(count * sizeof(float));
        float* h_g = (float*)malloc(count * sizeof(float));
        float* h_m = (float*)malloc(count * sizeof(float));
        float* h_v = (float*)malloc(count * sizeof(float));
        for (int i = 0; i < count; i++) {
            h_p[i] = (float)(IS_NUMBER(params->items.values[i]) ? AS_NUMBER(params->items.values[i]) : 0.0);
            h_g[i] = (float)(IS_NUMBER(grads->items.values[i]) ? AS_NUMBER(grads->items.values[i]) : 0.0);
            h_m[i] = (float)(IS_NUMBER(m_list->items.values[i]) ? AS_NUMBER(m_list->items.values[i]) : 0.0);
            h_v[i] = (float)(IS_NUMBER(v_list->items.values[i]) ? AS_NUMBER(v_list->items.values[i]) : 0.0);
        }

        if (g_cuda_adam(h_p, h_g, h_m, h_v, count, (float)lr, (float)beta1, (float)beta2, (float)eps, step)) {
            for (int i = 0; i < count; i++) {
                params->items.values[i] = FLOAT_VAL(h_p[i]);
                m_list->items.values[i] = FLOAT_VAL(h_m[i]);
                v_list->items.values[i] = FLOAT_VAL(h_v[i]);
            }
            free(h_p); free(h_g); free(h_m); free(h_v);
            return BOOL_VAL(true);
        }
        free(h_p); free(h_g); free(h_m); free(h_v);
    }
#endif
    return simdAdamStepNative(argCount, args);
}

static Value cudaTernaryGemmNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
#ifdef _WIN32
    ObjList* x = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    int M = (int)AS_INT(args[2]);
    int K = (int)AS_INT(args[3]);
    float gamma = (argCount >= 5 && IS_NUMBER(args[4])) ? (float)AS_NUMBER(args[4]) : 1.0f;
    ensureCudaLoaded();
    if (g_cuda_ternary_gemm && x->items.count >= K && w->items.count >= M * K) {
        float* h_x = (float*)malloc((size_t)K * sizeof(float));
        signed char* h_w = (signed char*)malloc((size_t)M * (size_t)K * sizeof(signed char));
        float* h_out = (float*)malloc((size_t)M * sizeof(float));

        if (h_x && h_w && h_out) {
            for (int i = 0; i < K; i++) {
                h_x[i] = (float)(IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0);
            }
            for (int i = 0; i < M * K; i++) {
                h_w[i] = (signed char)(IS_INT(w->items.values[i]) ? AS_INT(w->items.values[i]) : 0);
            }

            if (g_cuda_ternary_gemm(h_x, h_w, h_out, M, K, gamma)) {
                ObjList* res = newListWithCapacity(M);
                push(OBJ_VAL(res));
                for (int i = 0; i < M; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
                pop();
                free(h_x); free(h_w); free(h_out);
                return OBJ_VAL(res);
            }
        }
        if (h_x) free(h_x);
        if (h_w) free(h_w);
        if (h_out) free(h_out);
    }
#endif
    return simdTernaryGemmNative(argCount, args);
}

static Value cudaTernaryGemm2BitNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_LIST(args[0]) || !IS_LIST(args[1]) || !IS_INT(args[2]) || !IS_INT(args[3])) {
        return OBJ_VAL(newList());
    }
#ifdef _WIN32
    ObjList* x = AS_LIST(args[0]);
    ObjList* w = AS_LIST(args[1]);
    int M = (int)AS_INT(args[2]);
    int K = (int)AS_INT(args[3]);
    float gamma = (argCount >= 5 && IS_NUMBER(args[4])) ? (float)AS_NUMBER(args[4]) : 1.0f;
    ensureCudaLoaded();
    int row_bytes = (K + 3) / 4;
    size_t total_w_bytes = (size_t)M * (size_t)row_bytes;
    if (g_cuda_ternary_gemm_2bit && x->items.count >= K && (size_t)w->items.count >= total_w_bytes) {
        float* h_x = (float*)malloc((size_t)K * sizeof(float));
        unsigned char* h_w = (unsigned char*)malloc(total_w_bytes * sizeof(unsigned char));
        float* h_out = (float*)malloc((size_t)M * sizeof(float));

        if (h_x && h_w && h_out) {
            for (int i = 0; i < K; i++) {
                h_x[i] = (float)(IS_NUMBER(x->items.values[i]) ? AS_NUMBER(x->items.values[i]) : 0.0);
            }
            for (size_t i = 0; i < total_w_bytes; i++) {
                h_w[i] = (unsigned char)(IS_INT(w->items.values[i]) ? (AS_INT(w->items.values[i]) & 0xFF) : 0);
            }

            if (g_cuda_ternary_gemm_2bit(h_x, h_w, h_out, M, K, gamma)) {
                ObjList* res = newListWithCapacity(M);
                push(OBJ_VAL(res));
                for (int i = 0; i < M; i++) res->items.values[i] = FLOAT_VAL(h_out[i]);
                pop();
                free(h_x); free(h_w); free(h_out);
                return OBJ_VAL(res);
            }
        }
        if (h_x) free(h_x);
        if (h_w) free(h_w);
        if (h_out) free(h_out);
    }
#endif
    return OBJ_VAL(newList());
}


void registerBuiltinStdlibQuant(ObjModule* simdMod, ObjModule* cudaMod) {
    defineNativeInTable(&simdMod->globals, "ternary_gemm", simdTernaryGemmNative, -1);
    defineNativeInTable(&simdMod->globals, "speculative_verify", simdSpeculativeVerifyNative, 2);
    defineNativeInTable(&simdMod->globals, "paged_attention", simdPagedAttentionNative, -1);
    defineNativeInTable(&simdMod->globals, "quantize_kv", simdQuantizeKvNative, 1);
    defineNativeInTable(&simdMod->globals, "quantize_any_bit", simdQuantizeAnyBitNative, -1);
    defineNativeInTable(&simdMod->globals, "dequantize_any_bit", simdDequantizeAnyBitNative, -1);
    defineNativeInTable(&simdMod->globals, "flexible_gemm", simdFlexibleGemmNative, 6);
    defineNativeInTable(&simdMod->globals, "fp32_to_bf16", simdFp32ToBf16Native, 1);
    defineNativeInTable(&simdMod->globals, "bf16_to_fp32", simdBf16ToFp32Native, 1);
    defineNativeInTable(&simdMod->globals, "bf16_gemm", simdBf16GemmNative, 4);
    defineNativeInTable(&simdMod->globals, "ring_buffer_kv", simdRingBufferKvNative, -1);
    defineNativeInTable(&simdMod->globals, "sample_top_p", simdSampleTopPNative, -1);
    defineNativeInTable(&simdMod->globals, "sample_min_p", simdSampleMinPNative, -1);
    defineNativeInTable(&simdMod->globals, "prefix_cache_match", simdPrefixCacheMatchNative, 2);
    defineNativeInTable(&simdMod->globals, "mse_loss", simdMseLossNative, 2);
    defineNativeInTable(&simdMod->globals, "adam_step", simdAdamStepNative, -1);

    if (cudaMod != NULL) {
        defineNativeInTable(&cudaMod->globals, "matmul", cudaMatmulNative, -1);
        defineNativeInTable(&cudaMod->globals, "rms_norm", cudaRmsNormNative, -1);
        defineNativeInTable(&cudaMod->globals, "swiglu", cudaSwigluNative, 2);
        defineNativeInTable(&cudaMod->globals, "gelu", cudaGeluNative, 1);
        defineNativeInTable(&cudaMod->globals, "rope", cudaRopeNative, -1);
        defineNativeInTable(&cudaMod->globals, "adam_step", cudaAdamStepNative, -1);
        defineNativeInTable(&cudaMod->globals, "ternary_gemm", cudaTernaryGemmNative, -1);
        defineNativeInTable(&cudaMod->globals, "ternary_gemm_2bit", cudaTernaryGemm2BitNative, -1);
    }
}
