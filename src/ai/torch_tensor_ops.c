#include "rudy/ai/torch_tensor_ops.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

Value torchTriuNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.triu(input, [diagonal=0]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t diagonal = (argCount >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 0;

    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;

    int64_t rows = (in->ndim >= 2) ? in->shape[in->ndim - 2] : 1;
    int64_t cols = in->shape[in->ndim - 1];
    int64_t matrixSize = rows * cols;
    int64_t batches = matrixSize > 0 ? (in->totalElements / matrixSize) : 1;

    for (int64_t b = 0; b < batches; b++) {
        const double* sMat = src + b * matrixSize;
        double* dMat = dst + b * matrixSize;
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t c = 0; c < cols; c++) {
                int64_t idx = r * cols + c;
                if (c >= r + diagonal) {
                    dMat[idx] = sMat[idx];
                } else {
                    dMat[idx] = 0.0;
                }
            }
        }
    }

    return pop();
}

Value torchTrilNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.tril(input, [diagonal=0]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t diagonal = (argCount >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : 0;

    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;

    int64_t rows = (in->ndim >= 2) ? in->shape[in->ndim - 2] : 1;
    int64_t cols = in->shape[in->ndim - 1];
    int64_t matrixSize = rows * cols;
    int64_t batches = matrixSize > 0 ? (in->totalElements / matrixSize) : 1;

    for (int64_t b = 0; b < batches; b++) {
        const double* sMat = src + b * matrixSize;
        double* dMat = dst + b * matrixSize;
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t c = 0; c < cols; c++) {
                int64_t idx = r * cols + c;
                if (c <= r + diagonal) {
                    dMat[idx] = sMat[idx];
                } else {
                    dMat[idx] = 0.0;
                }
            }
        }
    }

    return pop();
}

Value torchMaskedFillNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("torch.masked_fill(input, mask, value) requires tensor input, tensor mask, and numerical value.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* mask = AS_TENSOR(args[1]);
    double fillVal = AS_NUMBER(args[2]);

    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));

    const double* src = tensorGetDataOrDequant(in);
    const double* maskData = tensorGetDataOrDequant(mask);
    double* dst = out->data;

    int64_t maskLen = mask->totalElements;
    if (maskLen <= 0) {
        memcpy(dst, src, sizeof(double) * (size_t)in->totalElements);
        return pop();
    }

    for (int64_t i = 0; i < in->totalElements; i++) {
        int64_t mIdx = (maskLen == in->totalElements) ? i : (i % maskLen);
        if (maskData[mIdx] != 0.0) {
            dst[i] = fillVal;
        } else {
            dst[i] = src[i];
        }
    }

    return pop();
}

Value torchPermuteNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.permute(input, dims) requires tensor and permutation dimensions.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int ndim = in->ndim;
    if (ndim <= 0 || ndim > 8) {
        runtimeError("torch.permute: unsupported tensor dimension (%d).", ndim);
        return NONE_VAL;
    }

    int perm[8];
    int pCount = 0;

    if (IS_LIST(args[1])) {
        ObjList* list = AS_LIST(args[1]);
        pCount = list->items.count;
        if (pCount != ndim) {
            runtimeError("torch.permute: dims count (%d) does not match tensor ndim (%d).", pCount, ndim);
            return NONE_VAL;
        }
        for (int i = 0; i < pCount; i++) {
            if (!IS_NUMBER(list->items.values[i])) {
                runtimeError("torch.permute: dims must be numbers.");
                return NONE_VAL;
            }
            int d = (int)AS_NUMBER(list->items.values[i]);
            if (d < 0) d += ndim;
            if (d < 0 || d >= ndim) {
                runtimeError("torch.permute: dimension out of range.");
                return NONE_VAL;
            }
            perm[i] = d;
        }
    } else {
        pCount = argCount - 1;
        if (pCount != ndim) {
            runtimeError("torch.permute: dims count (%d) does not match tensor ndim (%d).", pCount, ndim);
            return NONE_VAL;
        }
        for (int i = 0; i < pCount; i++) {
            if (!IS_NUMBER(args[i + 1])) {
                runtimeError("torch.permute: dims must be numbers.");
                return NONE_VAL;
            }
            int d = (int)AS_NUMBER(args[i + 1]);
            if (d < 0) d += ndim;
            if (d < 0 || d >= ndim) {
                runtimeError("torch.permute: dimension out of range.");
                return NONE_VAL;
            }
            perm[i] = d;
        }
    }

    // Verify permutation is a true permutation of 0..ndim-1
    bool seen[8] = { false };
    for (int i = 0; i < ndim; i++) {
        if (seen[perm[i]]) {
            runtimeError("torch.permute: duplicate dimension in permutation.");
            return NONE_VAL;
        }
        seen[perm[i]] = true;
    }

    int64_t outShape[8];
    for (int i = 0; i < ndim; i++) {
        outShape[i] = in->shape[perm[i]];
    }

    ObjTensor* out = newTensor(ndim, outShape);
    push(OBJ_VAL(out));

    int64_t inStrides[8];
    int64_t outStrides[8];
    inStrides[ndim - 1] = 1;
    outStrides[ndim - 1] = 1;
    for (int d = ndim - 2; d >= 0; d--) {
        inStrides[d] = inStrides[d + 1] * in->shape[d + 1];
        outStrides[d] = outStrides[d + 1] * outShape[d + 1];
    }

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;

    for (int64_t i = 0; i < out->totalElements; i++) {
        int64_t srcIdx = 0;
        int64_t rem = i;
        for (int d = 0; d < ndim; d++) {
            int64_t coord = rem / outStrides[d];
            rem %= outStrides[d];
            srcIdx += coord * inStrides[perm[d]];
        }
        dst[i] = src[srcIdx];
    }

    return pop();
}

Value torchGatherNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0]) || !IS_INT(args[1]) || !IS_TENSOR(args[2])) {
        runtimeError("torch.gather(input, dim, index) requires tensor input, integer dim, and tensor index.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = AS_INT(args[1]);
    ObjTensor* index = AS_TENSOR(args[2]);

    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) {
        runtimeError("torch.gather: dimension out of range (%lld for ndim %d).", (long long)dim, in->ndim);
        return NONE_VAL;
    }

    ObjTensor* out = newTensor(index->ndim, index->shape);
    push(OBJ_VAL(out));

    const double* src = tensorGetDataOrDequant(in);
    const double* idxData = tensorGetDataOrDequant(index);
    double* dst = out->data;

    if (in->ndim == 1) {
        for (int64_t i = 0; i < index->totalElements; i++) {
            int64_t idx = (int64_t)idxData[i];
            if (idx < 0) idx += in->totalElements;
            if (idx >= 0 && idx < in->totalElements) {
                dst[i] = src[idx];
            } else {
                dst[i] = 0.0;
            }
        }
        return pop();
    }

    if (in->ndim == 2 && index->ndim == 2) {
        int64_t rows = index->shape[0];
        int64_t cols = index->shape[1];
        int64_t inRows = in->shape[0];
        int64_t inCols = in->shape[1];

        for (int64_t r = 0; r < rows; r++) {
            for (int64_t c = 0; c < cols; c++) {
                int64_t idx = (int64_t)idxData[r * cols + c];
                if (dim == 0) {
                    if (idx < 0) idx += inRows;
                    if (idx >= 0 && idx < inRows && c < inCols) {
                        dst[r * cols + c] = src[idx * inCols + c];
                    } else {
                        dst[r * cols + c] = 0.0;
                    }
                } else {
                    if (idx < 0) idx += inCols;
                    if (idx >= 0 && idx < inCols && r < inRows) {
                        dst[r * cols + c] = src[r * inCols + idx];
                    } else {
                        dst[r * cols + c] = 0.0;
                    }
                }
            }
        }
        return pop();
    }

    // General ND gather
    int ndim = index->ndim;
    int64_t inStrides[8];
    int64_t outStrides[8];
    inStrides[in->ndim - 1] = 1;
    outStrides[ndim - 1] = 1;
    for (int d = in->ndim - 2; d >= 0; d--) inStrides[d] = inStrides[d + 1] * in->shape[d + 1];
    for (int d = ndim - 2; d >= 0; d--) outStrides[d] = outStrides[d + 1] * index->shape[d + 1];

    for (int64_t i = 0; i < index->totalElements; i++) {
        int64_t coords[8];
        int64_t rem = i;
        for (int d = 0; d < ndim; d++) {
            coords[d] = rem / outStrides[d];
            rem %= outStrides[d];
        }
        int64_t gatheredDimIdx = (int64_t)idxData[i];
        if (gatheredDimIdx < 0) gatheredDimIdx += in->shape[dim];
        coords[dim] = gatheredDimIdx;

        int64_t srcIdx = 0;
        for (int d = 0; d < in->ndim; d++) {
            srcIdx += coords[d] * inStrides[d];
        }
        dst[i] = (srcIdx >= 0 && srcIdx < in->totalElements) ? src[srcIdx] : 0.0;
    }

    return pop();
}

void registerTorchTensorOpsModule(ObjModule* torchMod) {
    defineNativeInTable(&torchMod->globals, "triu", torchTriuNative, -1);
    defineNativeInTable(&torchMod->globals, "tril", torchTrilNative, -1);
    defineNativeInTable(&torchMod->globals, "masked_fill", torchMaskedFillNative, 3);
    defineNativeInTable(&torchMod->globals, "permute", torchPermuteNative, -1);
    defineNativeInTable(&torchMod->globals, "gather", torchGatherNative, 3);
}
