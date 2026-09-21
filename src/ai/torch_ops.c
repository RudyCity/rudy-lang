#include "rudy/ai/torch_ops.h"
#include "rudy/ai/torch_tensor_ops.h"
#include "rudy/ai/nn.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/runtime/simd_vector.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_frontier_arch.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_retrain_distill.h"
#include "rudy/ai/ai_training.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/cuda_autograd.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

Value torchSplitNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_INT(args[1])) {
        runtimeError("torch.split(tensor, split_size, [dim=0]) requires a tensor and split_size.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int64_t splitSize = AS_INT(args[1]);
    if (splitSize <= 0) {
        runtimeError("torch.split() split_size must be positive.");
        return NONE_VAL;
    }

    ObjList* res = newList();
    push(OBJ_VAL(res));

    if (t->ndim == 1) {
        int64_t offset = 0;
        while (offset < t->totalElements) {
            int64_t curSize = t->totalElements - offset;
            if (curSize > splitSize) curSize = splitSize;
            int64_t shape[1] = { curSize };
            ObjTensor* chunk = newTensor(1, shape);
            push(OBJ_VAL(chunk));
            memcpy(chunk->data, t->data + offset, sizeof(double) * (size_t)curSize);
            listAppend(res, OBJ_VAL(chunk));
            pop();
            offset += curSize;
        }
        pop();
        return OBJ_VAL(res);
    }

    runtimeError("torch.split() currently supports 1D tensors.");
    pop();
    return NONE_VAL;
}

Value torchChunkNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_INT(args[1])) {
        runtimeError("torch.chunk(tensor, chunks, [dim=0]) requires a tensor and chunk count.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    int64_t chunks = AS_INT(args[1]);
    if (chunks <= 0) {
        runtimeError("torch.chunk() chunks must be positive.");
        return NONE_VAL;
    }
    int64_t splitSize = (t->totalElements + chunks - 1) / chunks;
    Value splitArgs[2] = { args[0], INT_VAL(splitSize) };
    return torchSplitNative(2, splitArgs);
}

Value torchVarNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.var(input, [unbiased=True]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    bool unbiased = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : true;
    double v = simdVectorVariance(t->data, (size_t)t->totalElements, unbiased);
    return FLOAT_VAL(v);
}

Value torchStdNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.std(input, [unbiased=True]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    bool unbiased = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : true;
    double s = simdVectorStd(t->data, (size_t)t->totalElements, unbiased);
    return FLOAT_VAL(s);
}

Value torchCumsumNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.cumsum(input, [dim=0]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    ObjTensor* res = newTensor(t->ndim, t->shape);
    push(OBJ_VAL(res));
    simdVectorCumsum(t->data, res->data, (size_t)t->totalElements);
    pop();
    return OBJ_VAL(res);
}

Value torchScaledDotProductAttentionNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1]) || !IS_TENSOR(args[2])) {
        runtimeError("torch.nn.functional.scaled_dot_product_attention requires query, key, and value tensors.");
        return NONE_VAL;
    }
    ObjTensor* q = AS_TENSOR(args[0]);
    ObjTensor* k = AS_TENSOR(args[1]);
    ObjTensor* v = AS_TENSOR(args[2]);

    ObjTensor* attn_mask = NULL;
    bool is_causal = false;
    double custom_scale = 0.0;

    for (int i = 3; i < argCount; i++) {
        if (IS_TENSOR(args[i])) {
            attn_mask = AS_TENSOR(args[i]);
        } else if (IS_BOOL(args[i])) {
            is_causal = AS_BOOL(args[i]);
        } else if (IS_NUMBER(args[i])) {
            if (i >= 5 || (argCount == 4 && IS_NUMBER(args[3]))) {
                custom_scale = AS_NUMBER(args[i]);
            }
        }
    }

    int64_t batches = 1;
    int64_t batches_kv = 1;
    int64_t N = 1, M = 1, D = 1, Dv = 1;
    int64_t outShape[8];

    if (q->ndim == 1) {
        D = q->shape[0];
        N = 1;
        M = 1;
        Dv = v->totalElements;
        if (k->totalElements != D) {
            runtimeError("sdpa: key dim %lld must match query dim %lld.", (long long)k->totalElements, (long long)D);
            return NONE_VAL;
        }
        outShape[0] = Dv;
    } else if (q->ndim == 2) {
        N = q->shape[0];
        D = q->shape[1];
        M = k->shape[0];
        Dv = (v->ndim >= 2) ? v->shape[1] : v->totalElements;
        if (k->ndim >= 2 && k->shape[1] != D) {
            runtimeError("sdpa: key dim %lld must match query dim %lld.", (long long)k->shape[1], (long long)D);
            return NONE_VAL;
        }
        outShape[0] = N;
        outShape[1] = Dv;
    } else if (q->ndim == 3) {
        batches = q->shape[0];
        batches_kv = k->shape[0];
        N = q->shape[1];
        D = q->shape[2];
        M = k->shape[1];
        Dv = v->shape[2];
        outShape[0] = batches;
        outShape[1] = N;
        outShape[2] = Dv;
    } else if (q->ndim >= 4) {
        batches = 1;
        batches_kv = 1;
        for (int d = 0; d < q->ndim - 2; d++) {
            batches *= q->shape[d];
            batches_kv *= (d < k->ndim - 2) ? k->shape[d] : 1;
            outShape[d] = q->shape[d];
        }
        N = q->shape[q->ndim - 2];
        D = q->shape[q->ndim - 1];
        M = k->shape[k->ndim - 2];
        Dv = v->shape[v->ndim - 1];
        outShape[q->ndim - 2] = N;
        outShape[q->ndim - 1] = Dv;
    }

    double scale = (custom_scale > 0.0) ? custom_scale : (D > 0 ? (1.0 / sqrt((double)D)) : 1.0);

    ObjTensor* outT = newTensor(q->ndim, outShape);
    push(OBJ_VAL(outT));

    // Direct GPU Scaled Dot-Product Attention (SDPA)
    if (cudaAutogradIsAvailable() && (q->onGpu || k->onGpu || v->onGpu)) {
        if (cudaSDPAForward(q, k, v, attn_mask, outT, scale, is_causal)) {
            pop();
            return OBJ_VAL(outT);
        }
    }

    const double* qData = tensorGetDataOrDequant(q);
    const double* kData = tensorGetDataOrDequant(k);
    const double* vData = tensorGetDataOrDequant(v);
    const double* maskData = attn_mask ? tensorGetDataOrDequant(attn_mask) : NULL;
    double* outData = outT->data;

    double localScores[2048];
    double* scores = (M <= 2048) ? localScores : (double*)malloc(sizeof(double) * (size_t)M);
    if (!scores) {
        pop();
        runtimeError("sdpa: out of memory allocating attention scores buffer.");
        return NONE_VAL;
    }

    for (int64_t b = 0; b < batches; b++) {
        // GQA / MQA: map query head index to KV head index
        int64_t b_kv = (batches_kv > 0 && batches >= batches_kv) ? (b / (batches / batches_kv)) : b;
        for (int64_t i = 0; i < N; i++) {
            const double* q_vec = qData + (b * N + i) * D;
            double maxScore = -1e30;

            int64_t qPos = (M >= N) ? (M - N + i) : i;

            for (int64_t j = 0; j < M; j++) {
                if (is_causal && j > qPos) {
                    scores[j] = -1e9;
                    continue;
                }
                const double* k_vec = kData + (b_kv * M + j) * D;
                double s = simdVectorDot(q_vec, k_vec, (size_t)D) * scale;
                if (maskData) {
                    int64_t maskIdx = (attn_mask->totalElements == N * M) ? (i * M + j) :
                                      ((attn_mask->totalElements == M) ? j : (j % attn_mask->totalElements));
                    s += maskData[maskIdx];
                }
                scores[j] = s;
                if (s > maxScore) maxScore = s;
            }

            // Numerically stable Softmax
            double sumExp = 0.0;
            for (int64_t j = 0; j < M; j++) {
                double expVal = exp(scores[j] - maxScore);
                scores[j] = expVal;
                sumExp += expVal;
            }
            double invSum = (sumExp > 0.0) ? (1.0 / sumExp) : 0.0;
            for (int64_t j = 0; j < M; j++) {
                scores[j] *= invSum;
            }

            // Weighted sum of V
            double* out_vec = outData + (b * N + i) * Dv;
            memset(out_vec, 0, sizeof(double) * (size_t)Dv);
            for (int64_t j = 0; j < M; j++) {
                double weight = scores[j];
                if (weight > 1e-12) {
                    const double* v_vec = vData + (b_kv * M + j) * Dv;
                    for (int64_t d = 0; d < Dv; d++) {
                        out_vec[d] += weight * v_vec[d];
                    }
                }
            }
        }
    }

    if (scores != localScores) free(scores);
    return pop();
}

Value torchQuantGemvNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.quant.gemv(x, w, [scale]) requires input vector x and weight matrix w.");
        return NONE_VAL;
    }
    ObjTensor* x = AS_TENSOR(args[0]);
    ObjTensor* w = AS_TENSOR(args[1]);

    int64_t K = x->totalElements;
    int64_t N = 0;
    bool transposed = false;

    if (w->ndim == 2) {
        if (w->shape[1] == K) {
            N = w->shape[0];
            transposed = true;
        } else if (w->shape[0] == K) {
            N = w->shape[1];
            transposed = false;
        } else {
            runtimeError("torch.quant.gemv: dimension mismatch between x (%lld) and w (%lld x %lld).",
                         (long long)K, (long long)w->shape[0], (long long)w->shape[1]);
            return NONE_VAL;
        }
    } else {
        runtimeError("torch.quant.gemv: weight tensor must be 2D.");
        return NONE_VAL;
    }

    double scale = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) :
                   ((w->scalarParam != 0.0) ? w->scalarParam : 1.0);

    int64_t outShape[2] = {1, N};
    ObjTensor* outT = (x->ndim == 2) ? newTensor(2, outShape) : newTensor(1, &N);
    push(OBJ_VAL(outT));

    const double* xData = tensorGetDataOrDequant(x);
    double* yData = outT->data;

    // Fused Quantized GEMV without FP64 expansion
    if (w->gpuPointer != NULL && w->intParam1 != 0) {
        uint32_t flags = (uint32_t)w->intParam1;
        const uint8_t* raw = (const uint8_t*)w->gpuPointer;

        if ((flags & RMDL_FLAG_INT8) && transposed) {
            const int8_t* sraw = (const int8_t*)raw;
            for (int64_t j = 0; j < N; j++) {
                const int8_t* row = sraw + j * K;
                double acc = 0.0;
                for (int64_t i = 0; i < K; i++) {
                    acc += xData[i] * (double)row[i];
                }
                yData[j] = acc * scale;
            }
            return pop();
        } else if ((flags & RMDL_FLAG_INT4) && transposed) {
            int64_t bytesPerRow = (K + 1) / 2;
            for (int64_t j = 0; j < N; j++) {
                const uint8_t* rowBytes = raw + j * bytesPerRow;
                double acc = 0.0;
                for (int64_t i = 0; i < K; i++) {
                    uint8_t byte = rowBytes[i / 2];
                    int q = (i % 2 == 0) ? (int)(byte & 0x0F) : (int)((byte >> 4) & 0x0F);
                    if (q >= 8) q -= 16;
                    acc += xData[i] * (double)q;
                }
                yData[j] = acc * scale;
            }
            return pop();
        } else if ((flags & RMDL_FLAG_BIT1) && transposed) {
            int64_t bytesPerRow = (K + 7) / 8;
            for (int64_t j = 0; j < N; j++) {
                const uint8_t* rowBytes = raw + j * bytesPerRow;
                double acc = 0.0;
                for (int64_t i = 0; i < K; i++) {
                    uint8_t byte = rowBytes[i / 8];
                    double sign = (byte & (1 << (i % 8))) ? 1.0 : -1.0;
                    acc += xData[i] * sign;
                }
                yData[j] = acc * scale;
            }
            return pop();
        }
    }

    // SIMD Float GEMV
    const double* wData = tensorGetDataOrDequant(w);
    if (transposed) {
        for (int64_t j = 0; j < N; j++) {
            yData[j] = simdVectorDot(xData, wData + j * K, (size_t)K) * scale;
        }
    } else {
        simdVectorMatMul(xData, wData, yData, 1, (size_t)K, (size_t)N);
        if (scale != 1.0) {
            simdVectorScale(yData, scale, yData, (size_t)N);
        }
    }

    return pop();
}

Value torchQuantDequantizeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.quant.dequantize(tensor) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* src = AS_TENSOR(args[0]);
    ObjTensor* res = newTensor(src->ndim, src->shape);
    push(OBJ_VAL(res));

    const double* data = tensorGetDataOrDequant(src);
    if (data) {
        memcpy(res->data, data, sizeof(double) * (size_t)src->totalElements);
    }
    return pop();
}

typedef struct {
    double score;
    int64_t token;
} SampleCandidate;

static void sampleHeapSiftDown(SampleCandidate* heap, int count, int i) {
    while (2 * i + 1 < count) {
        int left = 2 * i + 1;
        int right = 2 * i + 2;
        int smallest = i;
        if (heap[left].score < heap[smallest].score) smallest = left;
        if (right < count && heap[right].score < heap[smallest].score) smallest = right;
        if (smallest == i) break;
        SampleCandidate tmp = heap[i];
        heap[i] = heap[smallest];
        heap[smallest] = tmp;
        i = smallest;
    }
}

static void sampleHeapInsert(SampleCandidate* heap, int* count, int k, double score, int64_t token) {
    if (*count < k) {
        heap[*count].score = score;
        heap[*count].token = token;
        int cur = *count;
        (*count)++;
        while (cur > 0) {
            int p = (cur - 1) / 2;
            if (heap[cur].score < heap[p].score) {
                SampleCandidate tmp = heap[cur];
                heap[cur] = heap[p];
                heap[p] = tmp;
                cur = p;
            } else break;
        }
    } else if (score > heap[0].score) {
        heap[0].score = score;
        heap[0].token = token;
        sampleHeapSiftDown(heap, k, 0);
    }
}

Value torchGenerationSampleStreamNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.generation.sample_stream(hidden, vocab_weights, [temp=0.7, top_k=40, top_p=0.9, scale=1.0]) requires hidden and vocab weights.");
        return NONE_VAL;
    }
    ObjTensor* h = AS_TENSOR(args[0]);
    ObjTensor* w = AS_TENSOR(args[1]);

    int64_t D = h->totalElements;
    int64_t V = 0;
    bool transposed = false;

    if (w->ndim == 2) {
        if (w->shape[1] == D) {
            V = w->shape[0];
            transposed = true;
        } else if (w->shape[0] == D) {
            V = w->shape[1];
            transposed = false;
        } else {
            runtimeError("torch.generation.sample_stream: dimension mismatch between hidden (%lld) and vocab (%lld x %lld).",
                         (long long)D, (long long)w->shape[0], (long long)w->shape[1]);
            return NONE_VAL;
        }
    } else {
        runtimeError("torch.generation.sample_stream: vocab_weights must be 2D.");
        return NONE_VAL;
    }

    double temp = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.7;
    int64_t topK = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 40;
    double topP = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 0.9;
    double scale = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) :
                   ((w->scalarParam != 0.0) ? w->scalarParam : 1.0);

    if (topK <= 0 || topK > V) topK = V;
    if (topK > 512) topK = 512;

    const double* hData = tensorGetDataOrDequant(h);

    SampleCandidate heap[512];
    int heapCount = 0;

    // Fused chunked streaming over vocab rows
    if (w->gpuPointer != NULL && w->intParam1 != 0 && transposed) {
        uint32_t flags = (uint32_t)w->intParam1;
        const uint8_t* raw = (const uint8_t*)w->gpuPointer;

        if (flags & RMDL_FLAG_INT8) {
            const int8_t* sraw = (const int8_t*)raw;
            for (int64_t v = 0; v < V; v++) {
                const int8_t* row = sraw + v * D;
                double acc = 0.0;
                for (int64_t d = 0; d < D; d++) acc += hData[d] * (double)row[d];
                double score = acc * scale;
                sampleHeapInsert(heap, &heapCount, (int)topK, score, v);
            }
        } else if (flags & RMDL_FLAG_INT4) {
            int64_t bytesPerRow = (D + 1) / 2;
            for (int64_t v = 0; v < V; v++) {
                const uint8_t* rowBytes = raw + v * bytesPerRow;
                double acc = 0.0;
                for (int64_t d = 0; d < D; d++) {
                    uint8_t byte = rowBytes[d / 2];
                    int q = (d % 2 == 0) ? (int)(byte & 0x0F) : (int)((byte >> 4) & 0x0F);
                    if (q >= 8) q -= 16;
                    acc += hData[d] * (double)q;
                }
                double score = acc * scale;
                sampleHeapInsert(heap, &heapCount, (int)topK, score, v);
            }
        } else {
            const double* wData = tensorGetDataOrDequant(w);
            for (int64_t v = 0; v < V; v++) {
                double score = simdVectorDot(hData, wData + v * D, (size_t)D) * scale;
                sampleHeapInsert(heap, &heapCount, (int)topK, score, v);
            }
        }
    } else {
        const double* wData = tensorGetDataOrDequant(w);
        if (transposed) {
            for (int64_t v = 0; v < V; v++) {
                double score = simdVectorDot(hData, wData + v * D, (size_t)D) * scale;
                sampleHeapInsert(heap, &heapCount, (int)topK, score, v);
            }
        } else {
            for (int64_t v = 0; v < V; v++) {
                double score = 0.0;
                for (int64_t d = 0; d < D; d++) score += hData[d] * wData[d * V + v];
                score *= scale;
                sampleHeapInsert(heap, &heapCount, (int)topK, score, v);
            }
        }
    }

    if (heapCount == 0) return INT_VAL(0);

    // Sort candidates descending
    for (int i = 0; i < heapCount - 1; i++) {
        for (int j = i + 1; j < heapCount; j++) {
            if (heap[j].score > heap[i].score) {
                SampleCandidate tmp = heap[i];
                heap[i] = heap[j];
                heap[j] = tmp;
            }
        }
    }

    if (temp <= 1e-4) {
        return INT_VAL(heap[0].token);
    }

    // Temperature & Softmax
    double maxScore = heap[0].score / temp;
    double sumExp = 0.0;
    double probs[512];
    for (int i = 0; i < heapCount; i++) {
        probs[i] = exp((heap[i].score / temp) - maxScore);
        sumExp += probs[i];
    }
    double invSum = (sumExp > 0.0) ? (1.0 / sumExp) : 0.0;
    for (int i = 0; i < heapCount; i++) probs[i] *= invSum;

    // Top-P Nucleus filtering
    int validCount = heapCount;
    if (topP > 0.0 && topP < 1.0) {
        double cumsum = 0.0;
        for (int i = 0; i < heapCount; i++) {
            cumsum += probs[i];
            if (cumsum >= topP) {
                validCount = i + 1;
                break;
            }
        }
        double pSum = 0.0;
        for (int i = 0; i < validCount; i++) pSum += probs[i];
        if (pSum > 0.0) {
            for (int i = 0; i < validCount; i++) probs[i] /= pSum;
        }
    }

    // Sample
    double r = ((double)rand()) / ((double)RAND_MAX + 1.0);
    double cumulative = 0.0;
    int64_t selectedToken = heap[0].token;
    for (int i = 0; i < validCount; i++) {
        cumulative += probs[i];
        if (r < cumulative) {
            selectedToken = heap[i].token;
            break;
        }
    }

    return INT_VAL(selectedToken);
}

Value torchSwiGLUNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.nn.functional.swiglu(gate, up) requires gate and up tensors.");
        return NONE_VAL;
    }
    ObjTensor* gate = AS_TENSOR(args[0]);
    ObjTensor* up = AS_TENSOR(args[1]);

    int64_t n = gate->totalElements;
    if (up->totalElements != n) {
        runtimeError("torch.nn.functional.swiglu: gate and up must have same element count.");
        return NONE_VAL;
    }

    ObjTensor* out = newTensor(gate->ndim, gate->shape);
    push(OBJ_VAL(out));

    const double* gData = tensorGetDataOrDequant(gate);
    const double* uData = tensorGetDataOrDequant(up);
    double* outData = out->data;

    for (int64_t i = 0; i < n; i++) {
        double g = gData[i];
        double silu_g = g / (1.0 + exp(-g));
        outData[i] = silu_g * uData[i];
    }

    return pop();
}

Value torchGLUNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.nn.functional.glu(input, [dim=-1]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (argCount >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : (in->ndim - 1);
    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) {
        runtimeError("torch.nn.functional.glu: dim out of range.");
        return NONE_VAL;
    }
    int64_t dimSize = in->shape[dim];
    if (dimSize % 2 != 0) {
        runtimeError("torch.nn.functional.glu: dimension %lld must be even to split in half.", (long long)dim);
        return NONE_VAL;
    }

    int64_t half = dimSize / 2;
    int64_t outShape[8];
    for (int d = 0; d < in->ndim; d++) outShape[d] = in->shape[d];
    outShape[dim] = half;

    ObjTensor* out = newTensor(in->ndim, outShape);
    push(OBJ_VAL(out));

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;
    int64_t rows = in->totalElements / dimSize;

    for (int64_t r = 0; r < rows; r++) {
        const double* a = src + r * dimSize;
        const double* b = a + half;
        double* d = dst + r * half;
        for (int64_t i = 0; i < half; i++) {
            double sig_b = 1.0 / (1.0 + exp(-b[i]));
            d[i] = a[i] * sig_b;
        }
    }

    return pop();
}

Value nnSwiGLUNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("nn.SwiGLU(in_features, hidden_features, [out_features]) requires dimensions.");
        return NONE_VAL;
    }
    int64_t in_f = (int64_t)AS_NUMBER(args[0]);
    int64_t hid_f = (int64_t)AS_NUMBER(args[1]);
    int64_t out_f = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : in_f;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("SwiGLU", 6)));
    dictSetByCString(d, "in_features", INT_VAL(in_f));
    dictSetByCString(d, "hidden_features", INT_VAL(hid_f));
    dictSetByCString(d, "out_features", INT_VAL(out_f));

    int64_t shapeGateUp[2] = { in_f, hid_f };
    int64_t shapeDown[2] = { hid_f, out_f };

    ObjTensor* wGate = tensorRandn(2, shapeGateUp);
    push(OBJ_VAL(wGate));
    double scaleGate = sqrt(2.0 / (double)(in_f > 0 ? in_f : 1));
    for (int64_t i = 0; i < wGate->totalElements; i++) wGate->data[i] *= scaleGate;
    dictSetByCString(d, "w_gate", OBJ_VAL(wGate));

    ObjTensor* wUp = tensorRandn(2, shapeGateUp);
    push(OBJ_VAL(wUp));
    double scaleUp = sqrt(2.0 / (double)(in_f > 0 ? in_f : 1));
    for (int64_t i = 0; i < wUp->totalElements; i++) wUp->data[i] *= scaleUp;
    dictSetByCString(d, "w_up", OBJ_VAL(wUp));

    ObjTensor* wDown = tensorRandn(2, shapeDown);
    push(OBJ_VAL(wDown));
    double scaleDown = sqrt(2.0 / (double)(hid_f > 0 ? hid_f : 1));
    for (int64_t i = 0; i < wDown->totalElements; i++) wDown->data[i] *= scaleDown;
    dictSetByCString(d, "w_down", OBJ_VAL(wDown));

    ObjList* params = newList();
    push(OBJ_VAL(params));
    listAppend(params, OBJ_VAL(wGate));
    listAppend(params, OBJ_VAL(wUp));
    listAppend(params, OBJ_VAL(wDown));
    dictSetByCString(d, "parameters", OBJ_VAL(params));
    pop();

    pop(); // wDown
    pop(); // wUp
    pop(); // wGate
    return pop(); // d
}

Value torchGenerationGenerateNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("torch.generation.generate(model, prompt_tokens, [max_new_tokens=64, temp=0.7, top_k=40, top_p=0.9, stop_tokens=[]]) requires model and prompt.");
        return NONE_VAL;
    }
    Value modelVal = args[0];
    Value promptVal = args[1];

    int64_t maxNew = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 64;
    double temp = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.7;
    int64_t topK = (argCount >= 5 && IS_NUMBER(args[4])) ? (int64_t)AS_NUMBER(args[4]) : 40;
    double topP = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 0.9;
    ObjList* stopList = (argCount >= 7 && IS_LIST(args[6])) ? AS_LIST(args[6]) : NULL;

    ObjList* generated = newList();
    push(OBJ_VAL(generated));

    if (IS_LIST(promptVal)) {
        ObjList* pList = AS_LIST(promptVal);
        for (int i = 0; i < pList->items.count; i++) {
            listAppend(generated, pList->items.values[i]);
        }
    } else if (IS_TENSOR(promptVal)) {
        ObjTensor* pT = AS_TENSOR(promptVal);
        const double* d = tensorGetDataOrDequant(pT);
        for (int64_t i = 0; i < pT->totalElements; i++) {
            listAppend(generated, INT_VAL((int64_t)d[i]));
        }
    }

    for (int64_t step = 0; step < maxNew; step++) {
        Value callArgs[1] = { OBJ_VAL(generated) };
        Value logitsVal = NONE_VAL;

        if (IS_DICT(modelVal)) {
            ObjDict* mDict = AS_DICT(modelVal);
            Value typeVal;
            if (dictGetByCString(mDict, "type", &typeVal) && IS_STRING(typeVal)) {
                nnForwardFrontierArch(AS_CSTRING(typeVal), mDict, 1, callArgs, &logitsVal);
            }
        }

        if (!IS_TENSOR(logitsVal)) break;

        Value sampleArgs[5] = { logitsVal, FLOAT_VAL(temp), FLOAT_VAL((double)topK), FLOAT_VAL(topP), INT_VAL(1) };
        Value nextTokenVal = torchGenerationSampleNative(argCount >= 5 ? 4 : 2, sampleArgs);

        if (!IS_INT(nextTokenVal)) break;
        int64_t nextTok = AS_INT(nextTokenVal);

        bool isStop = false;
        if (stopList) {
            for (int s = 0; s < stopList->items.count; s++) {
                if (IS_INT(stopList->items.values[s]) && AS_INT(stopList->items.values[s]) == nextTok) {
                    isStop = true;
                    break;
                }
            }
        }
        if (isStop) break;

        listAppend(generated, nextTokenVal);
    }

    return pop();
}

// ============================================================================
// Multi-Head Attention Layout Reshaping (Zero-Copy Strided Transpose)
// ============================================================================

Value torchSplitHeadsNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("torch.split_heads(x, num_heads, head_dim) requires 2D tensor and 2 numeric dimensions.");
        return NONE_VAL;
    }

    ObjTensor* x = AS_TENSOR(args[0]);
    if (x->ndim != 2) {
        runtimeError("torch.split_heads: input tensor must be 2D [seq_len, dim].");
        return NONE_VAL;
    }

    int64_t S = x->shape[0];
    int64_t H = (int64_t)AS_NUMBER(args[1]);
    int64_t D = (int64_t)AS_NUMBER(args[2]);

    if (x->shape[1] != H * D) {
        runtimeError("torch.split_heads: tensor dim %lld does not match num_heads * head_dim (%lld * %lld = %lld).",
                     (long long)x->shape[1], (long long)H, (long long)D, (long long)(H * D));
        return NONE_VAL;
    }

    int64_t outShape[] = {H, S, D};
    ObjTensor* out = newTensor(3, outShape);
    push(OBJ_VAL(out));

    const double* src = x->data;
    double* dst = out->data;

    int64_t stride_hd = H * D;
    for (int64_t s = 0; s < S; s++) {
        for (int64_t h = 0; h < H; h++) {
            const double* src_head = src + s * stride_hd + h * D;
            double* dst_head = dst + h * (S * D) + s * D;
            memcpy(dst_head, src_head, (size_t)D * sizeof(double));
        }
    }

    return pop();
}

Value torchMergeHeadsNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.merge_heads(x) requires a 3D tensor [num_heads, seq_len, head_dim].");
        return NONE_VAL;
    }

    ObjTensor* x = AS_TENSOR(args[0]);
    if (x->ndim != 3) {
        runtimeError("torch.merge_heads: input tensor must be 3D [num_heads, seq_len, head_dim].");
        return NONE_VAL;
    }

    int64_t H = x->shape[0];
    int64_t S = x->shape[1];
    int64_t D = x->shape[2];

    int64_t outShape[] = {S, H * D};
    ObjTensor* out = newTensor(2, outShape);
    push(OBJ_VAL(out));

    const double* src = x->data;
    double* dst = out->data;

    int64_t stride_hd = H * D;
    for (int64_t h = 0; h < H; h++) {
        for (int64_t s = 0; s < S; s++) {
            const double* src_head = src + h * (S * D) + s * D;
            double* dst_head = dst + s * stride_hd + h * D;
            memcpy(dst_head, src_head, (size_t)D * sizeof(double));
        }
    }

    return pop();
}

Value torchQuantizeTernarySTENative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.quantize_ternary_ste(tensor) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    ObjTensor* q = autogradQuantizeTernarySTE(t);
    return OBJ_VAL(q);
}

// ==============================================================================
// Math & Elementwise Operations
// ==============================================================================

Value torchRsqrtNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.rsqrt(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 0, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorRsqrt(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchSignNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.sign(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 3, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorSign(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchRoundNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.round(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 4, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorRound(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchFloorNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.floor(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 5, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorFloor(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchCeilNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.ceil(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 6, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorCeil(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchTruncNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.trunc(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 7, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorTrunc(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchLog1pNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.log1p(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 8, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    for (int64_t i = 0; i < in->totalElements; i++) {
        out->data[i] = log1p(src[i]);
    }
    return pop();
}

Value torchExpm1Native(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.expm1(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 9, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    for (int64_t i = 0; i < in->totalElements; i++) {
        out->data[i] = expm1(src[i]);
    }
    return pop();
}

Value torchSquareNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.square(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 1, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorSquare(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchReciprocalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.reciprocal(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 2, 0.0);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorReciprocal(src, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchMaximumNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.maximum(a, b) requires at least two arguments, first must be a tensor.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(a->ndim, a->shape);
    push(OBJ_VAL(out));

    if (IS_TENSOR(args[1])) {
        ObjTensor* b = AS_TENSOR(args[1]);
        if (a->totalElements == b->totalElements && (a->onGpu || b->onGpu) && cudaAutogradIsAvailable()) {
            if (cudaElemBinaryForward(a, b, out, 0)) {
                return pop();
            }
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        if (a->totalElements == b->totalElements) {
            simdVectorMaxVec(aData, bData, out->data, (size_t)a->totalElements);
        } else {
            int64_t bCount = b->totalElements;
            for (int64_t i = 0; i < a->totalElements; i++) {
                double vb = bCount > 0 ? bData[i % bCount] : 0.0;
                out->data[i] = aData[i] > vb ? aData[i] : vb;
            }
        }
    } else if (IS_NUMBER(args[1])) {
        double val = AS_NUMBER(args[1]);
        const double* aData = tensorGetDataOrDequant(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = aData[i] > val ? aData[i] : val;
        }
    } else {
        runtimeError("torch.maximum: second argument must be a tensor or number.");
        pop();
        return NONE_VAL;
    }
    return pop();
}

Value torchMinimumNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.minimum(a, b) requires at least two arguments, first must be a tensor.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(a->ndim, a->shape);
    push(OBJ_VAL(out));

    if (IS_TENSOR(args[1])) {
        ObjTensor* b = AS_TENSOR(args[1]);
        if (a->totalElements == b->totalElements && (a->onGpu || b->onGpu) && cudaAutogradIsAvailable()) {
            if (cudaElemBinaryForward(a, b, out, 1)) {
                return pop();
            }
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        if (a->totalElements == b->totalElements) {
            simdVectorMinVec(aData, bData, out->data, (size_t)a->totalElements);
        } else {
            int64_t bCount = b->totalElements;
            for (int64_t i = 0; i < a->totalElements; i++) {
                double vb = bCount > 0 ? bData[i % bCount] : 0.0;
                out->data[i] = aData[i] < vb ? aData[i] : vb;
            }
        }
    } else if (IS_NUMBER(args[1])) {
        double val = AS_NUMBER(args[1]);
        const double* aData = tensorGetDataOrDequant(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = aData[i] < val ? aData[i] : val;
        }
    } else {
        runtimeError("torch.minimum: second argument must be a tensor or number.");
        pop();
        return NONE_VAL;
    }
    return pop();
}

Value torchClampMinNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("torch.clamp_min(input, min) requires a tensor and number.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    double minVal = AS_NUMBER(args[1]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 10, minVal);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorClamp(src, minVal, 1e18, out->data, (size_t)in->totalElements);
    return pop();
}

Value torchClampMaxNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("torch.clamp_max(input, max) requires a tensor and number.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    double maxVal = AS_NUMBER(args[1]);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));
    if (in->onGpu && cudaAutogradIsAvailable()) {
        cudaElemMathForward(in, out, 11, maxVal);
        return pop();
    }
    const double* src = tensorGetDataOrDequant(in);
    simdVectorClamp(src, -1e18, maxVal, out->data, (size_t)in->totalElements);
    return pop();
}

// ==============================================================================
// Neural Network Activations & Layers
// ==============================================================================

Value nnMishNative(int argCount, Value* args) {
    if (argCount == 0) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Mish", 4)));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* in = AS_TENSOR(args[0]);
        ObjTensor* out = newTensor(in->ndim, in->shape);
        push(OBJ_VAL(out));
        if (in->onGpu && cudaAutogradIsAvailable()) {
            cudaActivationForward(in, out, 5);
            return pop();
        }
        const double* src = tensorGetDataOrDequant(in);
        for (int64_t i = 0; i < in->totalElements; i++) {
            double x = src[i];
            double sp = (x > 20.0) ? x : log1p(exp(x));
            out->data[i] = x * tanh(sp);
        }
        return pop();
    } else if (IS_NUMBER(args[0])) {
        double x = AS_NUMBER(args[0]);
        double sp = (x > 20.0) ? x : log1p(exp(x));
        return FLOAT_VAL(x * tanh(sp));
    }
    return args[0];
}

Value nnSoftplusNative(int argCount, Value* args) {
    double beta = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    double threshold = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 20.0;
    if (argCount == 0 || (argCount <= 2 && !IS_TENSOR(args[0]) && !IS_NUMBER(args[0]))) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Softplus", 8)));
        dictSet(d, OBJ_VAL(copyString("beta", 4)), FLOAT_VAL(beta));
        dictSet(d, OBJ_VAL(copyString("threshold", 9)), FLOAT_VAL(threshold));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* in = AS_TENSOR(args[0]);
        ObjTensor* out = newTensor(in->ndim, in->shape);
        push(OBJ_VAL(out));
        if (in->onGpu && cudaAutogradIsAvailable() && beta == 1.0 && threshold >= 20.0) {
            cudaActivationForward(in, out, 6);
            return pop();
        }
        const double* src = tensorGetDataOrDequant(in);
        for (int64_t i = 0; i < in->totalElements; i++) {
            double bx = beta * src[i];
            out->data[i] = (bx > threshold) ? src[i] : (log1p(exp(bx)) / beta);
        }
        return pop();
    } else if (IS_NUMBER(args[0])) {
        double x = AS_NUMBER(args[0]);
        double bx = beta * x;
        return FLOAT_VAL((bx > threshold) ? x : (log1p(exp(bx)) / beta));
    }
    return args[0];
}

Value nnELUNative(int argCount, Value* args) {
    double alpha = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    if (argCount == 0 || (argCount == 1 && !IS_TENSOR(args[0]) && !IS_NUMBER(args[0]))) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("ELU", 3)));
        dictSet(d, OBJ_VAL(copyString("alpha", 5)), FLOAT_VAL(alpha));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* in = AS_TENSOR(args[0]);
        ObjTensor* out = newTensor(in->ndim, in->shape);
        push(OBJ_VAL(out));
        if (in->onGpu && cudaAutogradIsAvailable() && alpha == 1.0) {
            cudaActivationForward(in, out, 7);
            return pop();
        }
        const double* src = tensorGetDataOrDequant(in);
        for (int64_t i = 0; i < in->totalElements; i++) {
            double x = src[i];
            out->data[i] = (x > 0.0) ? x : (alpha * expm1(x));
        }
        return pop();
    } else if (IS_NUMBER(args[0])) {
        double x = AS_NUMBER(args[0]);
        return FLOAT_VAL((x > 0.0) ? x : (alpha * expm1(x)));
    }
    return args[0];
}

Value nnSELUNative(int argCount, Value* args) {
    const double scale = 1.0507009873554804934193349852946;
    const double alpha = 1.6732632423543772848170429916717;
    if (argCount == 0) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("SELU", 4)));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* in = AS_TENSOR(args[0]);
        ObjTensor* out = newTensor(in->ndim, in->shape);
        push(OBJ_VAL(out));
        if (in->onGpu && cudaAutogradIsAvailable()) {
            cudaActivationForward(in, out, 8);
            return pop();
        }
        const double* src = tensorGetDataOrDequant(in);
        for (int64_t i = 0; i < in->totalElements; i++) {
            double x = src[i];
            out->data[i] = scale * ((x > 0.0) ? x : (alpha * expm1(x)));
        }
        return pop();
    } else if (IS_NUMBER(args[0])) {
        double x = AS_NUMBER(args[0]);
        return FLOAT_VAL(scale * ((x > 0.0) ? x : (alpha * expm1(x))));
    }
    return args[0];
}

Value nnHardswishNative(int argCount, Value* args) {
    if (argCount == 0) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Hardswish", 9)));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* in = AS_TENSOR(args[0]);
        ObjTensor* out = newTensor(in->ndim, in->shape);
        push(OBJ_VAL(out));
        if (in->onGpu && cudaAutogradIsAvailable()) {
            cudaActivationForward(in, out, 9);
            return pop();
        }
        const double* src = tensorGetDataOrDequant(in);
        for (int64_t i = 0; i < in->totalElements; i++) {
            double x = src[i];
            double relu6 = x + 3.0;
            if (relu6 < 0.0) relu6 = 0.0;
            else if (relu6 > 6.0) relu6 = 6.0;
            out->data[i] = x * relu6 / 6.0;
        }
        return pop();
    } else if (IS_NUMBER(args[0])) {
        double x = AS_NUMBER(args[0]);
        double relu6 = x + 3.0;
        if (relu6 < 0.0) relu6 = 0.0;
        else if (relu6 > 6.0) relu6 = 6.0;
        return FLOAT_VAL(x * relu6 / 6.0);
    }
    return args[0];
}

Value nnHardsigmoidNative(int argCount, Value* args) {
    if (argCount == 0) {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Hardsigmoid", 11)));
        return pop();
    }
    if (IS_TENSOR(args[0])) {
        ObjTensor* in = AS_TENSOR(args[0]);
        ObjTensor* out = newTensor(in->ndim, in->shape);
        push(OBJ_VAL(out));
        if (in->onGpu && cudaAutogradIsAvailable()) {
            cudaActivationForward(in, out, 10);
            return pop();
        }
        const double* src = tensorGetDataOrDequant(in);
        for (int64_t i = 0; i < in->totalElements; i++) {
            double relu6 = src[i] + 3.0;
            if (relu6 < 0.0) relu6 = 0.0;
            else if (relu6 > 6.0) relu6 = 6.0;
            out->data[i] = relu6 / 6.0;
        }
        return pop();
    } else if (IS_NUMBER(args[0])) {
        double x = AS_NUMBER(args[0]);
        double relu6 = x + 3.0;
        if (relu6 < 0.0) relu6 = 0.0;
        else if (relu6 > 6.0) relu6 = 6.0;
        return FLOAT_VAL(relu6 / 6.0);
    }
    return args[0];
}

// ==============================================================================
// Loss Functions
// ==============================================================================

Value nnHuberLossNative(int argCount, Value* args) {
    double delta = 1.0;
    if (argCount < 2) {
        if (argCount >= 1 && IS_NUMBER(args[0])) delta = AS_NUMBER(args[0]);
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("HuberLoss", 9)));
        dictSet(d, OBJ_VAL(copyString("delta", 5)), FLOAT_VAL(delta));
        return pop();
    }
    if (!IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("HuberLoss requires two tensors (input, target).");
        return NONE_VAL;
    }
    ObjTensor* input = AS_TENSOR(args[0]);
    ObjTensor* target = AS_TENSOR(args[1]);
    if (argCount >= 3 && IS_NUMBER(args[2])) delta = AS_NUMBER(args[2]);

    if ((input->onGpu || target->onGpu) && cudaAutogradIsAvailable()) {
        int64_t shape[] = {1};
        ObjTensor* out = newTensor(1, shape);
        push(OBJ_VAL(out));
        if (cudaHuberLossForward(input, target, out, delta)) {
            return pop();
        }
        pop();
    }

    const double* p = tensorGetDataOrDequant(input);
    const double* t = tensorGetDataOrDequant(target);
    int64_t count = input->totalElements < target->totalElements ? input->totalElements : target->totalElements;

    double sumLoss = 0.0;
    for (int64_t i = 0; i < count; i++) {
        double diff = fabs(p[i] - t[i]);
        if (diff < delta) {
            sumLoss += 0.5 * diff * diff;
        } else {
            sumLoss += delta * (diff - 0.5 * delta);
        }
    }
    double loss = count > 0 ? (sumLoss / (double)count) : 0.0;

    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    out->data[0] = loss;
    return OBJ_VAL(out);
}

// ==============================================================================
// Functional Utilities
// ==============================================================================

Value functionalPadNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_LIST(args[1])) {
        runtimeError("F.pad(input, pad, [mode='constant', value=0.0]) requires tensor and pad list.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjList* padList = AS_LIST(args[1]);
    double padVal = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.0;

    int padPairs = padList->items.count / 2;
    int64_t outShape[8];
    for (int i = 0; i < in->ndim; i++) outShape[i] = in->shape[i];

    int64_t padBefore[8] = {0};
    int64_t padAfter[8] = {0};

    for (int p = 0; p < padPairs && p < in->ndim; p++) {
        int dim = in->ndim - 1 - p;
        int64_t p0 = IS_NUMBER(padList->items.values[p * 2]) ? (int64_t)AS_NUMBER(padList->items.values[p * 2]) : 0;
        int64_t p1 = IS_NUMBER(padList->items.values[p * 2 + 1]) ? (int64_t)AS_NUMBER(padList->items.values[p * 2 + 1]) : 0;
        padBefore[dim] = p0;
        padAfter[dim] = p1;
        outShape[dim] = in->shape[dim] + p0 + p1;
    }

    ObjTensor* out = newTensor(in->ndim, outShape);
    push(OBJ_VAL(out));

    for (int64_t i = 0; i < out->totalElements; i++) out->data[i] = padVal;

    int64_t inStrides[8];
    int64_t outStrides[8];
    inStrides[in->ndim - 1] = 1;
    outStrides[in->ndim - 1] = 1;
    for (int d = in->ndim - 2; d >= 0; d--) {
        inStrides[d] = inStrides[d + 1] * in->shape[d + 1];
        outStrides[d] = outStrides[d + 1] * outShape[d + 1];
    }

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;

    for (int64_t i = 0; i < in->totalElements; i++) {
        int64_t rem = i;
        int64_t outIdx = 0;
        for (int d = 0; d < in->ndim; d++) {
            int64_t coord = rem / inStrides[d];
            rem %= inStrides[d];
            outIdx += (coord + padBefore[d]) * outStrides[d];
        }
        dst[outIdx] = src[i];
    }

    return pop();
}

Value functionalOneHotNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("F.one_hot(tensor, [num_classes=-1]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t numClasses = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : -1;

    const double* src = tensorGetDataOrDequant(in);
    if (numClasses <= 0) {
        double maxVal = 0.0;
        for (int64_t i = 0; i < in->totalElements; i++) {
            if (src[i] > maxVal) maxVal = src[i];
        }
        numClasses = (int64_t)maxVal + 1;
        if (numClasses <= 0) numClasses = 1;
    }

    int outNdim = in->ndim + 1;
    if (outNdim > 8) outNdim = 8;
    int64_t outShape[8];
    for (int i = 0; i < in->ndim; i++) outShape[i] = in->shape[i];
    outShape[in->ndim] = numClasses;

    ObjTensor* out = newTensor(outNdim, outShape);
    push(OBJ_VAL(out));
    memset(out->data, 0, sizeof(double) * (size_t)out->totalElements);

    for (int64_t i = 0; i < in->totalElements; i++) {
        int64_t cls = (int64_t)src[i];
        if (cls >= 0 && cls < numClasses) {
            out->data[i * numClasses + cls] = 1.0;
        }
    }

    return pop();
}

Value functionalLogSoftmaxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("F.log_softmax(input, [dim=-1]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* sm = autogradSoftmax(AS_TENSOR(args[0]), argCount >= 2 && IS_NUMBER(args[1]) ? (int)AS_NUMBER(args[1]) : -1);
    if (sm == NULL) return NONE_VAL;
    push(OBJ_VAL(sm));
    ObjTensor* out = autogradLog(sm);
    pop();
    return OBJ_VAL(out);
}

void registerTorchOpsModule(ObjModule* torchMod) {
    defineNativeInTable(&torchMod->globals, "split", torchSplitNative, -1);
    defineNativeInTable(&torchMod->globals, "chunk", torchChunkNative, -1);
    defineNativeInTable(&torchMod->globals, "split_heads", torchSplitHeadsNative, 3);
    defineNativeInTable(&torchMod->globals, "merge_heads", torchMergeHeadsNative, 1);
    defineNativeInTable(&torchMod->globals, "var", torchVarNative, -1);
    defineNativeInTable(&torchMod->globals, "std", torchStdNative, -1);
    defineNativeInTable(&torchMod->globals, "cumsum", torchCumsumNative, -1);
    defineNativeInTable(&torchMod->globals, "quantize_ternary_ste", torchQuantizeTernarySTENative, 1);

    // Math & Elementwise Operations
    defineNativeInTable(&torchMod->globals, "rsqrt", torchRsqrtNative, 1);
    defineNativeInTable(&torchMod->globals, "sign", torchSignNative, 1);
    defineNativeInTable(&torchMod->globals, "round", torchRoundNative, 1);
    defineNativeInTable(&torchMod->globals, "floor", torchFloorNative, 1);
    defineNativeInTable(&torchMod->globals, "ceil", torchCeilNative, 1);
    defineNativeInTable(&torchMod->globals, "trunc", torchTruncNative, 1);
    defineNativeInTable(&torchMod->globals, "log1p", torchLog1pNative, 1);
    defineNativeInTable(&torchMod->globals, "expm1", torchExpm1Native, 1);
    defineNativeInTable(&torchMod->globals, "square", torchSquareNative, 1);
    defineNativeInTable(&torchMod->globals, "reciprocal", torchReciprocalNative, 1);
    defineNativeInTable(&torchMod->globals, "maximum", torchMaximumNative, 2);
    defineNativeInTable(&torchMod->globals, "minimum", torchMinimumNative, 2);
    defineNativeInTable(&torchMod->globals, "clamp_min", torchClampMinNative, 2);
    defineNativeInTable(&torchMod->globals, "clamp_max", torchClampMaxNative, 2);

    // Register extended tensor manipulation operations
    registerTorchTensorOpsModule(torchMod);

    ObjModule* nnMod = getOrCreateModule("torch.nn");
    defineNativeInTable(&nnMod->globals, "SiLU", nnSiLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Identity", nnIdentityNative, -1);
    defineNativeInTable(&nnMod->globals, "BCEWithLogitsLoss", nnBCEWithLogitsLossNative, -1);
    defineNativeInTable(&nnMod->globals, "KVCache", torchKVCacheNative, -1);
    defineNativeInTable(&nnMod->globals, "SwiGLU", nnSwiGLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Mish", nnMishNative, -1);
    defineNativeInTable(&nnMod->globals, "Softplus", nnSoftplusNative, -1);
    defineNativeInTable(&nnMod->globals, "ELU", nnELUNative, -1);
    defineNativeInTable(&nnMod->globals, "SELU", nnSELUNative, -1);
    defineNativeInTable(&nnMod->globals, "Hardswish", nnHardswishNative, -1);
    defineNativeInTable(&nnMod->globals, "Hardsigmoid", nnHardsigmoidNative, -1);
    defineNativeInTable(&nnMod->globals, "KLDivLoss", nnKLDivLossNative, -1);
    defineNativeInTable(&nnMod->globals, "HuberLoss", nnHuberLossNative, -1);
    defineNativeInTable(&nnMod->globals, "SmoothL1Loss", nnSmoothL1LossNative, -1);

    ObjModule* functionalMod = getOrCreateModule("torch.nn.functional");
    defineNativeInTable(&functionalMod->globals, "silu", nnSiLUNative, 1);
    defineNativeInTable(&functionalMod->globals, "bce_with_logits_loss", nnBCEWithLogitsLossNative, 2);
    defineNativeInTable(&functionalMod->globals, "scaled_dot_product_attention", torchScaledDotProductAttentionNative, -1);
    defineNativeInTable(&functionalMod->globals, "sdpa", torchScaledDotProductAttentionNative, -1);
    defineNativeInTable(&functionalMod->globals, "swiglu", torchSwiGLUNative, 2);
    defineNativeInTable(&functionalMod->globals, "glu", torchGLUNative, -1);
    defineNativeInTable(&functionalMod->globals, "distill_step", torchDistillStepNative, -1);
    defineNativeInTable(&functionalMod->globals, "mish", nnMishNative, 1);
    defineNativeInTable(&functionalMod->globals, "softplus", nnSoftplusNative, -1);
    defineNativeInTable(&functionalMod->globals, "elu", nnELUNative, -1);
    defineNativeInTable(&functionalMod->globals, "selu", nnSELUNative, 1);
    defineNativeInTable(&functionalMod->globals, "hardswish", nnHardswishNative, 1);
    defineNativeInTable(&functionalMod->globals, "hardsigmoid", nnHardsigmoidNative, 1);
    defineNativeInTable(&functionalMod->globals, "kl_div", nnKLDivLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "huber_loss", nnHuberLossNative, -1);
    defineNativeInTable(&functionalMod->globals, "smooth_l1_loss", nnSmoothL1LossNative, -1);
    defineNativeInTable(&functionalMod->globals, "pad", functionalPadNative, -1);
    defineNativeInTable(&functionalMod->globals, "one_hot", functionalOneHotNative, -1);
    defineNativeInTable(&functionalMod->globals, "log_softmax", functionalLogSoftmaxNative, -1);

    ObjModule* quantMod = getOrCreateModule("torch.quant");
    defineNativeInTable(&quantMod->globals, "gemv", torchQuantGemvNative, -1);
    defineNativeInTable(&quantMod->globals, "dequantize", torchQuantDequantizeNative, -1);
    tableSet(&torchMod->globals, copyString("quant", 5), OBJ_VAL(quantMod));

    ObjModule* genMod = getOrCreateModule("torch.generation");
    defineNativeInTable(&genMod->globals, "sample_stream", torchGenerationSampleStreamNative, -1);
    defineNativeInTable(&genMod->globals, "generate", torchGenerationGenerateNative, -1);
    tableSet(&torchMod->globals, copyString("generation", 10), OBJ_VAL(genMod));
}


