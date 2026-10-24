#include "rudy/ai/torch_tensor_ops.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/cuda_autograd.h"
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

// ==============================================================================
// Comparisons & Boolean Inspection
// ==============================================================================

enum CompareOp { CMP_EQ, CMP_NE, CMP_GT, CMP_GE, CMP_LT, CMP_LE };

static Value binaryCompare(int argCount, Value* args, enum CompareOp op, const char* fnName) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("%s requires at least two arguments, first must be a tensor.", fnName);
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    const double* aData = tensorGetDataOrDequant(a);
    ObjTensor* out = newTensor(a->ndim, a->shape);
    push(OBJ_VAL(out));
    double* dst = out->data;

    if (IS_TENSOR(args[1])) {
        ObjTensor* b = AS_TENSOR(args[1]);
        cudaAutogradResidentPin2(a, b); /* P2-2c residency pin */
        if (a->totalElements == b->totalElements && (a->onGpu || b->onGpu) && cudaAutogradIsAvailable()) {
            int op_code = -1;
            switch (op) {
                case CMP_EQ: op_code = 2; break;
                case CMP_NE: op_code = 3; break;
                case CMP_GT: op_code = 4; break;
                case CMP_GE: op_code = 5; break;
                case CMP_LT: op_code = 6; break;
                case CMP_LE: op_code = 7; break;
            }
            if (op_code >= 0 && cudaElemBinaryForward(a, b, out, op_code)) {
                return pop();
            }
        }
        const double* bData = tensorGetDataOrDequant(b);
        int64_t bLen = b->totalElements;
        for (int64_t i = 0; i < a->totalElements; i++) {
            double va = aData[i];
            double vb = (bLen == a->totalElements) ? bData[i] : (bLen > 0 ? bData[i % bLen] : 0.0);
            bool match = false;
            switch (op) {
                case CMP_EQ: match = (va == vb); break;
                case CMP_NE: match = (va != vb); break;
                case CMP_GT: match = (va > vb); break;
                case CMP_GE: match = (va >= vb); break;
                case CMP_LT: match = (va < vb); break;
                case CMP_LE: match = (va <= vb); break;
            }
            dst[i] = match ? 1.0 : 0.0;
        }
    } else if (IS_NUMBER(args[1])) {
        double vb = AS_NUMBER(args[1]);
        for (int64_t i = 0; i < a->totalElements; i++) {
            double va = aData[i];
            bool match = false;
            switch (op) {
                case CMP_EQ: match = (va == vb); break;
                case CMP_NE: match = (va != vb); break;
                case CMP_GT: match = (va > vb); break;
                case CMP_GE: match = (va >= vb); break;
                case CMP_LT: match = (va < vb); break;
                case CMP_LE: match = (va <= vb); break;
            }
            dst[i] = match ? 1.0 : 0.0;
        }
    } else {
        runtimeError("%s: second operand must be a tensor or number.", fnName);
        pop();
        return NONE_VAL;
    }
    return pop();
}

Value torchEqNative(int argCount, Value* args) { return binaryCompare(argCount, args, CMP_EQ, "torch.eq"); }
Value torchNeNative(int argCount, Value* args) { return binaryCompare(argCount, args, CMP_NE, "torch.ne"); }
Value torchGtNative(int argCount, Value* args) { return binaryCompare(argCount, args, CMP_GT, "torch.gt"); }
Value torchGeNative(int argCount, Value* args) { return binaryCompare(argCount, args, CMP_GE, "torch.ge"); }
Value torchLtNative(int argCount, Value* args) { return binaryCompare(argCount, args, CMP_LT, "torch.lt"); }
Value torchLeNative(int argCount, Value* args) { return binaryCompare(argCount, args, CMP_LE, "torch.le"); }

Value torchAllNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.all(tensor) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    const double* data = tensorGetDataOrDequant(t);
    for (int64_t i = 0; i < t->totalElements; i++) {
        if (data[i] == 0.0) return BOOL_VAL(false);
    }
    return BOOL_VAL(t->totalElements > 0);
}

Value torchAnyNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.any(tensor) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    const double* data = tensorGetDataOrDequant(t);
    for (int64_t i = 0; i < t->totalElements; i++) {
        if (data[i] != 0.0) return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

Value torchAllCloseNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.allclose(a, b, [rtol=1e-5, atol=1e-8]) requires 2 tensors.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);
    double rtol = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1e-5;
    double atol = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 1e-8;
    if (a->totalElements != b->totalElements) return BOOL_VAL(false);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    for (int64_t i = 0; i < a->totalElements; i++) {
        double diff = fabs(aData[i] - bData[i]);
        if (diff > (atol + rtol * fabs(bData[i]))) return BOOL_VAL(false);
    }
    return BOOL_VAL(true);
}

Value torchIsNanNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.isnan(tensor) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(t->ndim, t->shape);
    push(OBJ_VAL(out));
    const double* data = tensorGetDataOrDequant(t);
    for (int64_t i = 0; i < t->totalElements; i++) {
        out->data[i] = isnan(data[i]) ? 1.0 : 0.0;
    }
    return pop();
}

Value torchIsInfNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.isinf(tensor) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(t->ndim, t->shape);
    push(OBJ_VAL(out));
    const double* data = tensorGetDataOrDequant(t);
    for (int64_t i = 0; i < t->totalElements; i++) {
        out->data[i] = isinf(data[i]) ? 1.0 : 0.0;
    }
    return pop();
}

Value torchIsFiniteNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.isfinite(tensor) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    ObjTensor* out = newTensor(t->ndim, t->shape);
    push(OBJ_VAL(out));
    const double* data = tensorGetDataOrDequant(t);
    for (int64_t i = 0; i < t->totalElements; i++) {
        out->data[i] = isfinite(data[i]) ? 1.0 : 0.0;
    }
    return pop();
}

// ==============================================================================
// Tensor Manipulation & Reshaping
// ==============================================================================

Value torchRepeatNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.repeat(tensor, *repeats) requires tensor and repeat dimensions.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int repCount = 0;
    int64_t reps[8];

    if (argCount == 2 && IS_LIST(args[1])) {
        ObjList* l = AS_LIST(args[1]);
        repCount = l->items.count < 8 ? l->items.count : 8;
        for (int i = 0; i < repCount; i++) {
            reps[i] = IS_NUMBER(l->items.values[i]) ? (int64_t)AS_NUMBER(l->items.values[i]) : 1;
            if (reps[i] <= 0) reps[i] = 1;
        }
    } else {
        repCount = (argCount - 1) < 8 ? (argCount - 1) : 8;
        for (int i = 0; i < repCount; i++) {
            reps[i] = IS_NUMBER(args[i + 1]) ? (int64_t)AS_NUMBER(args[i + 1]) : 1;
            if (reps[i] <= 0) reps[i] = 1;
        }
    }

    int outNdim = in->ndim > repCount ? in->ndim : repCount;
    if (outNdim > 8) outNdim = 8;
    int64_t inExpanded[8];
    int64_t repExpanded[8];
    int64_t outShape[8];

    int inOffset = outNdim - in->ndim;
    for (int i = 0; i < outNdim; i++) {
        inExpanded[i] = (i >= inOffset) ? in->shape[i - inOffset] : 1;
    }
    int repOffset = outNdim - repCount;
    for (int i = 0; i < outNdim; i++) {
        repExpanded[i] = (i >= repOffset) ? reps[i - repOffset] : 1;
    }
    for (int i = 0; i < outNdim; i++) {
        outShape[i] = inExpanded[i] * repExpanded[i];
    }

    ObjTensor* out = newTensor(outNdim, outShape);
    push(OBJ_VAL(out));

    int64_t inStrides[8];
    int64_t outStrides[8];
    inStrides[outNdim - 1] = 1;
    outStrides[outNdim - 1] = 1;
    for (int d = outNdim - 2; d >= 0; d--) {
        inStrides[d] = inStrides[d + 1] * inExpanded[d + 1];
        outStrides[d] = outStrides[d + 1] * outShape[d + 1];
    }

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;

    for (int64_t i = 0; i < out->totalElements; i++) {
        int64_t rem = i;
        int64_t srcIdx = 0;
        for (int d = 0; d < outNdim; d++) {
            int64_t coord = rem / outStrides[d];
            rem %= outStrides[d];
            int64_t inCoord = inExpanded[d] > 0 ? (coord % inExpanded[d]) : 0;
            srcIdx += inCoord * inStrides[d];
        }
        dst[i] = (srcIdx >= 0 && srcIdx < in->totalElements) ? src[srcIdx] : 0.0;
    }

    return pop();
}

Value torchTileNative(int argCount, Value* args) {
    return torchRepeatNative(argCount, args);
}

Value torchExpandNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.expand(tensor, *sizes) requires tensor and target shape.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int sizeCount = 0;
    int64_t targetShape[8];

    if (argCount == 2 && IS_LIST(args[1])) {
        ObjList* l = AS_LIST(args[1]);
        sizeCount = l->items.count < 8 ? l->items.count : 8;
        for (int i = 0; i < sizeCount; i++) {
            targetShape[i] = IS_NUMBER(l->items.values[i]) ? (int64_t)AS_NUMBER(l->items.values[i]) : 1;
        }
    } else {
        sizeCount = (argCount - 1) < 8 ? (argCount - 1) : 8;
        for (int i = 0; i < sizeCount; i++) {
            targetShape[i] = IS_NUMBER(args[i + 1]) ? (int64_t)AS_NUMBER(args[i + 1]) : 1;
        }
    }

    int outNdim = sizeCount;
    int inOffset = outNdim - in->ndim;
    if (inOffset < 0) {
        runtimeError("torch.expand: target dimension count must be >= input dimension count.");
        return NONE_VAL;
    }

    int64_t inExpanded[8];
    for (int i = 0; i < outNdim; i++) {
        inExpanded[i] = (i >= inOffset) ? in->shape[i - inOffset] : 1;
        if (targetShape[i] == -1) {
            targetShape[i] = inExpanded[i];
        } else if (inExpanded[i] != 1 && inExpanded[i] != targetShape[i]) {
            runtimeError("torch.expand: dimension %d with size %lld cannot be expanded to %lld.",
                         i, (long long)inExpanded[i], (long long)targetShape[i]);
            return NONE_VAL;
        }
    }

    ObjTensor* out = newTensor(outNdim, targetShape);
    push(OBJ_VAL(out));

    int64_t inStrides[8];
    int64_t outStrides[8];
    inStrides[outNdim - 1] = 1;
    outStrides[outNdim - 1] = 1;
    for (int d = outNdim - 2; d >= 0; d--) {
        inStrides[d] = inStrides[d + 1] * inExpanded[d + 1];
        outStrides[d] = outStrides[d + 1] * targetShape[d + 1];
    }

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;

    for (int64_t i = 0; i < out->totalElements; i++) {
        int64_t rem = i;
        int64_t srcIdx = 0;
        for (int d = 0; d < outNdim; d++) {
            int64_t coord = rem / outStrides[d];
            rem %= outStrides[d];
            int64_t inCoord = inExpanded[d] == 1 ? 0 : coord;
            srcIdx += inCoord * inStrides[d];
        }
        dst[i] = (srcIdx >= 0 && srcIdx < in->totalElements) ? src[srcIdx] : 0.0;
    }

    return pop();
}

Value torchRollNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("torch.roll(input, shifts, [dim=0]) requires a tensor and shift.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t shift = (int64_t)AS_NUMBER(args[1]);
    int64_t dim = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 0;
    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) dim = 0;

    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));

    int64_t strides[8];
    strides[in->ndim - 1] = 1;
    for (int d = in->ndim - 2; d >= 0; d--) strides[d] = strides[d + 1] * in->shape[d + 1];

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;
    int64_t dimSize = in->shape[dim];
    if (dimSize <= 0) dimSize = 1;

    for (int64_t i = 0; i < in->totalElements; i++) {
        int64_t rem = i;
        int64_t coords[8];
        for (int d = 0; d < in->ndim; d++) {
            coords[d] = rem / strides[d];
            rem %= strides[d];
        }
        int64_t shiftedCoord = (coords[dim] + shift) % dimSize;
        if (shiftedCoord < 0) shiftedCoord += dimSize;
        coords[dim] = shiftedCoord;

        int64_t dstIdx = 0;
        for (int d = 0; d < in->ndim; d++) dstIdx += coords[d] * strides[d];
        dst[dstIdx] = src[i];
    }

    return pop();
}

Value torchFlipNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.flip(input, dims) requires tensor and dimension list/int.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    bool flipDim[8] = { false };

    if (IS_LIST(args[1])) {
        ObjList* l = AS_LIST(args[1]);
        for (int i = 0; i < l->items.count; i++) {
            if (IS_NUMBER(l->items.values[i])) {
                int64_t d = (int64_t)AS_NUMBER(l->items.values[i]);
                if (d < 0) d += in->ndim;
                if (d >= 0 && d < in->ndim) flipDim[d] = true;
            }
        }
    } else if (IS_NUMBER(args[1])) {
        int64_t d = (int64_t)AS_NUMBER(args[1]);
        if (d < 0) d += in->ndim;
        if (d >= 0 && d < in->ndim) flipDim[d] = true;
    }

    ObjTensor* out = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(out));

    int64_t strides[8];
    strides[in->ndim - 1] = 1;
    for (int d = in->ndim - 2; d >= 0; d--) strides[d] = strides[d + 1] * in->shape[d + 1];

    const double* src = tensorGetDataOrDequant(in);
    double* dst = out->data;

    for (int64_t i = 0; i < in->totalElements; i++) {
        int64_t rem = i;
        int64_t srcIdx = 0;
        for (int d = 0; d < in->ndim; d++) {
            int64_t coord = rem / strides[d];
            rem %= strides[d];
            if (flipDim[d]) coord = in->shape[d] - 1 - coord;
            srcIdx += coord * strides[d];
        }
        dst[i] = src[srcIdx];
    }

    return pop();
}

Value torchIndexSelectNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1]) || !IS_TENSOR(args[2])) {
        runtimeError("torch.index_select(input, dim, index) requires input tensor, integer dim, and index tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (int64_t)AS_NUMBER(args[1]);
    ObjTensor* index = AS_TENSOR(args[2]);

    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) {
        runtimeError("torch.index_select: dimension out of range.");
        return NONE_VAL;
    }

    int64_t outShape[8];
    for (int i = 0; i < in->ndim; i++) outShape[i] = in->shape[i];
    outShape[dim] = index->totalElements;

    ObjTensor* out = newTensor(in->ndim, outShape);
    push(OBJ_VAL(out));

    int64_t inStrides[8];
    int64_t outStrides[8];
    inStrides[in->ndim - 1] = 1;
    outStrides[in->ndim - 1] = 1;
    for (int d = in->ndim - 2; d >= 0; d--) {
        inStrides[d] = inStrides[d + 1] * in->shape[d + 1];
        outStrides[d] = outStrides[d + 1] * outShape[d + 1];
    }

    const double* src = tensorGetDataOrDequant(in);
    const double* idxData = tensorGetDataOrDequant(index);
    double* dst = out->data;

    for (int64_t i = 0; i < out->totalElements; i++) {
        int64_t rem = i;
        int64_t coords[8];
        for (int d = 0; d < in->ndim; d++) {
            coords[d] = rem / outStrides[d];
            rem %= outStrides[d];
        }
        int64_t selectedIdx = (int64_t)idxData[coords[dim]];
        if (selectedIdx < 0) selectedIdx += in->shape[dim];
        coords[dim] = selectedIdx;

        int64_t srcIdx = 0;
        for (int d = 0; d < in->ndim; d++) srcIdx += coords[d] * inStrides[d];
        dst[i] = (srcIdx >= 0 && srcIdx < in->totalElements) ? src[srcIdx] : 0.0;
    }

    return pop();
}

Value torchScatterNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1]) || !IS_TENSOR(args[2])) {
        runtimeError("torch.scatter(input, dim, index, src) requires input tensor, dim, index tensor, and src.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (int64_t)AS_NUMBER(args[1]);
    ObjTensor* index = AS_TENSOR(args[2]);

    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) {
        runtimeError("torch.scatter: dimension out of range.");
        return NONE_VAL;
    }

    ObjTensor* out = tensorClone(in);
    push(OBJ_VAL(out));

    int64_t inStrides[8];
    int64_t idxStrides[8];
    inStrides[in->ndim - 1] = 1;
    idxStrides[index->ndim - 1] = 1;
    for (int d = in->ndim - 2; d >= 0; d--) inStrides[d] = inStrides[d + 1] * in->shape[d + 1];
    for (int d = index->ndim - 2; d >= 0; d--) idxStrides[d] = idxStrides[d + 1] * index->shape[d + 1];

    const double* idxData = tensorGetDataOrDequant(index);
    double* dst = out->data;

    if (IS_TENSOR(args[3])) {
        ObjTensor* src = AS_TENSOR(args[3]);
        const double* srcData = tensorGetDataOrDequant(src);
        for (int64_t i = 0; i < index->totalElements; i++) {
            int64_t rem = i;
            int64_t coords[8];
            for (int d = 0; d < index->ndim; d++) {
                coords[d] = rem / idxStrides[d];
                rem %= idxStrides[d];
            }
            int64_t targetDimIdx = (int64_t)idxData[i];
            if (targetDimIdx < 0) targetDimIdx += in->shape[dim];
            coords[dim] = targetDimIdx;

            int64_t dstIdx = 0;
            for (int d = 0; d < in->ndim; d++) dstIdx += coords[d] * inStrides[d];
            if (dstIdx >= 0 && dstIdx < out->totalElements && i < src->totalElements) {
                dst[dstIdx] = srcData[i];
            }
        }
    } else if (IS_NUMBER(args[3])) {
        double val = AS_NUMBER(args[3]);
        for (int64_t i = 0; i < index->totalElements; i++) {
            int64_t rem = i;
            int64_t coords[8];
            for (int d = 0; d < index->ndim; d++) {
                coords[d] = rem / idxStrides[d];
                rem %= idxStrides[d];
            }
            int64_t targetDimIdx = (int64_t)idxData[i];
            if (targetDimIdx < 0) targetDimIdx += in->shape[dim];
            coords[dim] = targetDimIdx;

            int64_t dstIdx = 0;
            for (int d = 0; d < in->ndim; d++) dstIdx += coords[d] * inStrides[d];
            if (dstIdx >= 0 && dstIdx < out->totalElements) {
                dst[dstIdx] = val;
            }
        }
    }

    return pop();
}

Value torchDiagNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.diag(input, [diagonal=0]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t diag = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 0;
    const double* src = tensorGetDataOrDequant(in);

    if (in->ndim == 1) {
        int64_t n = in->totalElements;
        int64_t absDiag = diag >= 0 ? diag : -diag;
        int64_t size = n + absDiag;
        int64_t shape[] = {size, size};
        ObjTensor* out = newTensor(2, shape);
        push(OBJ_VAL(out));
        memset(out->data, 0, sizeof(double) * (size_t)out->totalElements);
        for (int64_t i = 0; i < n; i++) {
            int64_t r = diag >= 0 ? i : i + absDiag;
            int64_t c = diag >= 0 ? i + absDiag : i;
            if (r < size && c < size) {
                out->data[r * size + c] = src[i];
            }
        }
        return pop();
    } else if (in->ndim == 2) {
        int64_t rows = in->shape[0];
        int64_t cols = in->shape[1];
        int64_t len = 0;
        if (diag >= 0) {
            len = cols - diag;
            if (rows < len) len = rows;
        } else {
            len = rows + diag;
            if (cols < len) len = cols;
        }
        if (len < 0) len = 0;
        int64_t shape[] = {len};
        ObjTensor* out = newTensor(1, shape);
        push(OBJ_VAL(out));
        for (int64_t i = 0; i < len; i++) {
            int64_t r = diag >= 0 ? i : i - diag;
            int64_t c = diag >= 0 ? i + diag : i;
            out->data[i] = src[r * cols + c];
        }
        return pop();
    }

    runtimeError("torch.diag: supports only 1D or 2D tensors.");
    return NONE_VAL;
}

Value torchDiagonalNative(int argCount, Value* args) {
    return torchDiagNative(argCount, args);
}

Value torchTraceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.trace(input) requires a 2D tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    if (in->ndim != 2) {
        runtimeError("torch.trace: tensor must be 2D.");
        return NONE_VAL;
    }
    int64_t rows = in->shape[0];
    int64_t cols = in->shape[1];
    int64_t n = rows < cols ? rows : cols;
    const double* src = tensorGetDataOrDequant(in);
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += src[i * cols + i];
    return FLOAT_VAL(sum);
}

Value torchNonzeroNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.nonzero(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    const double* src = tensorGetDataOrDequant(in);

    int64_t nonzeros = 0;
    for (int64_t i = 0; i < in->totalElements; i++) {
        if (src[i] != 0.0) nonzeros++;
    }

    int64_t outShape[] = {nonzeros, in->ndim};
    ObjTensor* out = newTensor(2, outShape);
    push(OBJ_VAL(out));

    int64_t strides[8];
    strides[in->ndim - 1] = 1;
    for (int d = in->ndim - 2; d >= 0; d--) strides[d] = strides[d + 1] * in->shape[d + 1];

    int64_t row = 0;
    for (int64_t i = 0; i < in->totalElements; i++) {
        if (src[i] != 0.0) {
            int64_t rem = i;
            for (int d = 0; d < in->ndim; d++) {
                out->data[row * in->ndim + d] = (double)(rem / strides[d]);
                rem %= strides[d];
            }
            row++;
        }
    }

    return pop();
}

typedef struct {
    double val;
    int64_t idx;
} SortPair;

static int comparePairsAsc(const void* a, const void* b) {
    double diff = ((SortPair*)a)->val - ((SortPair*)b)->val;
    return (diff > 0.0) ? 1 : ((diff < 0.0) ? -1 : 0);
}

static int comparePairsDesc(const void* a, const void* b) {
    double diff = ((SortPair*)b)->val - ((SortPair*)a)->val;
    return (diff > 0.0) ? 1 : ((diff < 0.0) ? -1 : 0);
}

Value torchSortNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.sort(input, [dim=-1, descending=False]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : -1;
    bool descending = (argCount >= 3 && IS_BOOL(args[2])) ? AS_BOOL(args[2]) : false;

    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) dim = in->ndim - 1;

    ObjTensor* sortedVals = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(sortedVals));
    ObjTensor* indices = newTensor(in->ndim, in->shape);
    push(OBJ_VAL(indices));

    const double* src = tensorGetDataOrDequant(in);
    int64_t dimSize = in->shape[dim];
    int64_t sliceCount = in->totalElements / (dimSize > 0 ? dimSize : 1);

    int64_t stride = 1;
    for (int d = (int)dim + 1; d < in->ndim; d++) stride *= in->shape[d];

    SortPair* buf = (SortPair*)malloc(sizeof(SortPair) * (dimSize > 0 ? (size_t)dimSize : 1));
    if (buf) {
        for (int64_t s = 0; s < sliceCount; s++) {
            int64_t base = (s / stride) * (dimSize * stride) + (s % stride);
            for (int64_t i = 0; i < dimSize; i++) {
                buf[i].val = src[base + i * stride];
                buf[i].idx = i;
            }
            qsort(buf, (size_t)dimSize, sizeof(SortPair), descending ? comparePairsDesc : comparePairsAsc);
            for (int64_t i = 0; i < dimSize; i++) {
                sortedVals->data[base + i * stride] = buf[i].val;
                indices->data[base + i * stride] = (double)buf[i].idx;
            }
        }
        free(buf);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("values", 6)), OBJ_VAL(sortedVals));
    dictSet(res, OBJ_VAL(copyString("indices", 7)), OBJ_VAL(indices));

    pop(); // res
    pop(); // indices
    pop(); // sortedVals
    return OBJ_VAL(res);
}

Value torchArgsortNative(int argCount, Value* args) {
    Value sortRes = torchSortNative(argCount, args);
    if (IS_DICT(sortRes)) {
        Value idxVal;
        if (dictGet(AS_DICT(sortRes), OBJ_VAL(copyString("indices", 7)), &idxVal)) {
            return idxVal;
        }
    }
    return sortRes;
}

Value torchNarrowNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2]) || !IS_NUMBER(args[3])) {
        runtimeError("torch.narrow(input, dim, start, length) requires 4 arguments.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (int64_t)AS_NUMBER(args[1]);
    int64_t start = (int64_t)AS_NUMBER(args[2]);
    int64_t length = (int64_t)AS_NUMBER(args[3]);

    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) {
        runtimeError("torch.narrow: dim out of range.");
        return NONE_VAL;
    }
    if (start < 0) start += in->shape[dim];
    if (start < 0 || start + length > in->shape[dim] || length <= 0) {
        runtimeError("torch.narrow: start or length out of bounds.");
        return NONE_VAL;
    }

    int64_t outShape[8];
    for (int i = 0; i < in->ndim; i++) outShape[i] = in->shape[i];
    outShape[dim] = length;

    ObjTensor* out = newTensor(in->ndim, outShape);
    push(OBJ_VAL(out));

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

    for (int64_t i = 0; i < out->totalElements; i++) {
        int64_t rem = i;
        int64_t srcIdx = 0;
        for (int d = 0; d < in->ndim; d++) {
            int64_t coord = rem / outStrides[d];
            rem %= outStrides[d];
            if (d == dim) coord += start;
            srcIdx += coord * inStrides[d];
        }
        dst[i] = src[srcIdx];
    }

    return pop();
}

Value torchUnbindNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.unbind(input, [dim=0]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 0;
    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) dim = 0;

    int64_t count = in->shape[dim];
    ObjList* list = newList();
    push(OBJ_VAL(list));

    for (int64_t i = 0; i < count; i++) {
        Value narrowArgs[4] = { args[0], INT_VAL(dim), INT_VAL(i), INT_VAL(1) };
        Value slice = torchNarrowNative(4, narrowArgs);
        if (IS_TENSOR(slice)) {
            ObjTensor* tSlice = AS_TENSOR(slice);
            ObjTensor* sq = tensorSqueeze(tSlice, (int)dim);
            listAppend(list, OBJ_VAL(sq));
        }
    }

    return pop();
}

// ==============================================================================
// Linear Algebra Submodule (`torch.linalg`) & Products
// ==============================================================================

Value torchOuterNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.outer(vec1, vec2) requires two 1D tensors.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);

    int64_t M = a->totalElements;
    int64_t N = b->totalElements;
    int64_t shape[] = {M, N};

    ObjTensor* out = newTensor(2, shape);
    push(OBJ_VAL(out));

    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    double* dst = out->data;

    for (int64_t i = 0; i < M; i++) {
        double ai = aData[i];
        for (int64_t j = 0; j < N; j++) {
            dst[i * N + j] = ai * bData[j];
        }
    }

    return pop();
}

Value torchInnerNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.inner(a, b) requires two tensors.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);

    int64_t n = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += aData[i] * bData[i];
    return FLOAT_VAL(sum);
}

Value torchKronNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.kron(a, b) requires two tensors.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);

    int64_t ar = a->ndim >= 2 ? a->shape[0] : 1;
    int64_t ac = a->ndim >= 2 ? a->shape[1] : a->totalElements;
    int64_t br = b->ndim >= 2 ? b->shape[0] : 1;
    int64_t bc = b->ndim >= 2 ? b->shape[1] : b->totalElements;

    int64_t outShape[] = {ar * br, ac * bc};
    ObjTensor* out = newTensor(2, outShape);
    push(OBJ_VAL(out));

    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    double* dst = out->data;
    int64_t totalCols = ac * bc;

    for (int64_t i = 0; i < ar; i++) {
        for (int64_t j = 0; j < ac; j++) {
            double aVal = aData[i * ac + j];
            for (int64_t k = 0; k < br; k++) {
                for (int64_t l = 0; l < bc; l++) {
                    int64_t outR = i * br + k;
                    int64_t outC = j * bc + l;
                    dst[outR * totalCols + outC] = aVal * bData[k * bc + l];
                }
            }
        }
    }

    return pop();
}

Value torchCdistNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.cdist(x1, x2, [p=2.0]) requires two 2D tensors.");
        return NONE_VAL;
    }
    ObjTensor* x1 = AS_TENSOR(args[0]);
    ObjTensor* x2 = AS_TENSOR(args[1]);
    double p = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 2.0;

    int64_t M = x1->ndim >= 2 ? x1->shape[0] : 1;
    int64_t D1 = x1->ndim >= 2 ? x1->shape[1] : x1->totalElements;
    int64_t N = x2->ndim >= 2 ? x2->shape[0] : 1;
    int64_t D2 = x2->ndim >= 2 ? x2->shape[1] : x2->totalElements;

    if (D1 != D2) {
        runtimeError("torch.cdist: feature dimension must match (%lld vs %lld).", (long long)D1, (long long)D2);
        return NONE_VAL;
    }

    int64_t outShape[] = {M, N};
    ObjTensor* out = newTensor(2, outShape);
    push(OBJ_VAL(out));

    const double* p1 = tensorGetDataOrDequant(x1);
    const double* p2 = tensorGetDataOrDequant(x2);
    double* dst = out->data;

    for (int64_t i = 0; i < M; i++) {
        const double* row1 = p1 + i * D1;
        for (int64_t j = 0; j < N; j++) {
            const double* row2 = p2 + j * D2;
            double dist = 0.0;
            if (p == 2.0) {
                for (int64_t d = 0; d < D1; d++) {
                    double diff = row1[d] - row2[d];
                    dist += diff * diff;
                }
                dst[i * N + j] = sqrt(dist);
            } else if (p == 1.0) {
                for (int64_t d = 0; d < D1; d++) dist += fabs(row1[d] - row2[d]);
                dst[i * N + j] = dist;
            } else {
                for (int64_t d = 0; d < D1; d++) dist += pow(fabs(row1[d] - row2[d]), p);
                dst[i * N + j] = pow(dist, 1.0 / p);
            }
        }
    }

    return pop();
}

Value torchLinalgNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.linalg.norm(A, [ord=2]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* t = AS_TENSOR(args[0]);
    double p = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 2.0;
    return FLOAT_VAL(tensorNorm(t, p));
}

Value torchLinalgInvNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.linalg.inv(A) requires a 2D square matrix tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    if (in->ndim != 2 || in->shape[0] != in->shape[1]) {
        runtimeError("torch.linalg.inv: tensor must be 2D square matrix.");
        return NONE_VAL;
    }
    int64_t N = in->shape[0];
    if (N <= 0) {
        int64_t shape[] = {0, 0};
        return OBJ_VAL(newTensor(2, shape));
    }

    ObjTensor* inv = newTensor(2, in->shape);
    push(OBJ_VAL(inv));

    size_t matSize = (size_t)(N * N);
    double* A = (double*)malloc(sizeof(double) * matSize);
    double* I = inv->data;
    const double* src = tensorGetDataOrDequant(in);

    memcpy(A, src, sizeof(double) * matSize);
    memset(I, 0, sizeof(double) * matSize);
    for (int64_t i = 0; i < N; i++) I[i * N + i] = 1.0;

    // Gauss-Jordan elimination with partial pivoting
    for (int64_t col = 0; col < N; col++) {
        int64_t pivotRow = col;
        double maxVal = fabs(A[col * N + col]);
        for (int64_t r = col + 1; r < N; r++) {
            double v = fabs(A[r * N + col]);
            if (v > maxVal) { maxVal = v; pivotRow = r; }
        }

        if (maxVal < 1e-12) {
            free(A);
            pop();
            runtimeError("torch.linalg.inv: singular matrix, cannot invert.");
            return NONE_VAL;
        }

        if (pivotRow != col) {
            for (int64_t c = 0; c < N; c++) {
                double tmpA = A[col * N + c]; A[col * N + c] = A[pivotRow * N + c]; A[pivotRow * N + c] = tmpA;
                double tmpI = I[col * N + c]; I[col * N + c] = I[pivotRow * N + c]; I[pivotRow * N + c] = tmpI;
            }
        }

        double pivot = A[col * N + col];
        for (int64_t c = 0; c < N; c++) {
            A[col * N + c] /= pivot;
            I[col * N + c] /= pivot;
        }

        for (int64_t r = 0; r < N; r++) {
            if (r != col) {
                double factor = A[r * N + col];
                for (int64_t c = 0; c < N; c++) {
                    A[r * N + c] -= factor * A[col * N + c];
                    I[r * N + c] -= factor * I[col * N + c];
                }
            }
        }
    }

    free(A);
    return pop();
}

Value torchLinalgDetNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.linalg.det(A) requires a 2D square matrix tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    if (in->ndim != 2 || in->shape[0] != in->shape[1]) {
        runtimeError("torch.linalg.det: tensor must be 2D square matrix.");
        return NONE_VAL;
    }
    int64_t N = in->shape[0];
    if (N == 0) return FLOAT_VAL(1.0);
    if (N == 1) return FLOAT_VAL(tensorGetDataOrDequant(in)[0]);

    size_t matSize = (size_t)(N * N);
    double* A = (double*)malloc(sizeof(double) * matSize);
    memcpy(A, tensorGetDataOrDequant(in), sizeof(double) * matSize);

    double det = 1.0;
    for (int64_t col = 0; col < N; col++) {
        int64_t pivotRow = col;
        double maxVal = fabs(A[col * N + col]);
        for (int64_t r = col + 1; r < N; r++) {
            double v = fabs(A[r * N + col]);
            if (v > maxVal) { maxVal = v; pivotRow = r; }
        }

        if (maxVal < 1e-15) {
            free(A);
            return FLOAT_VAL(0.0);
        }

        if (pivotRow != col) {
            for (int64_t c = 0; c < N; c++) {
                double tmp = A[col * N + c];
                A[col * N + c] = A[pivotRow * N + c];
                A[pivotRow * N + c] = tmp;
            }
            det = -det;
        }

        det *= A[col * N + col];
        for (int64_t r = col + 1; r < N; r++) {
            double factor = A[r * N + col] / A[col * N + col];
            for (int64_t c = col; c < N; c++) {
                A[r * N + c] -= factor * A[col * N + c];
            }
        }
    }

    free(A);
    return FLOAT_VAL(det);
}

Value torchLinalgCrossNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.linalg.cross(a, b) requires two 3-element tensors.");
        return NONE_VAL;
    }
    ObjTensor* a = AS_TENSOR(args[0]);
    ObjTensor* b = AS_TENSOR(args[1]);
    if (a->totalElements != 3 || b->totalElements != 3) {
        runtimeError("torch.linalg.cross: tensors must each have 3 elements.");
        return NONE_VAL;
    }

    const double* u = tensorGetDataOrDequant(a);
    const double* v = tensorGetDataOrDequant(b);

    int64_t shape[] = {3};
    ObjTensor* out = newTensor(1, shape);
    push(OBJ_VAL(out));

    out->data[0] = u[1] * v[2] - u[2] * v[1];
    out->data[1] = u[2] * v[0] - u[0] * v[2];
    out->data[2] = u[0] * v[1] - u[1] * v[0];

    return pop();
}

Value torchLinalgMatrixPowerNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("torch.linalg.matrix_power(A, n) requires a square matrix and integer power.");
        return NONE_VAL;
    }
    ObjTensor* A = AS_TENSOR(args[0]);
    int64_t n = (int64_t)AS_NUMBER(args[1]);
    if (A->ndim != 2 || A->shape[0] != A->shape[1]) {
        runtimeError("torch.linalg.matrix_power: matrix must be square.");
        return NONE_VAL;
    }
    int64_t N = A->shape[0];

    if (n == 0) {
        ObjTensor* I = newTensor(2, A->shape);
        memset(I->data, 0, sizeof(double) * (size_t)(N * N));
        for (int64_t i = 0; i < N; i++) I->data[i * N + i] = 1.0;
        return OBJ_VAL(I);
    }

    ObjTensor* base = (n < 0) ? AS_TENSOR(torchLinalgInvNative(1, args)) : A;
    if (base == NULL) return NONE_VAL;
    int64_t p = n < 0 ? -n : n;

    ObjTensor* res = tensorClone(base);
    push(OBJ_VAL(res));

    for (int64_t k = 1; k < p; k++) {
        ObjTensor* next = tensorMatmul(res, base);
        pop(); // res
        push(OBJ_VAL(next));
        res = next;
    }

    return pop();
}

// ============================================================================
// Advanced Linear Algebra (QR, Cholesky, SVD, Pinv)
// ============================================================================

Value torchLinalgQrNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.linalg.qr(A) requires a 2D tensor.");
        return NONE_VAL;
    }
    ObjTensor* A = AS_TENSOR(args[0]);
    if (A->ndim != 2) {
        runtimeError("torch.linalg.qr: input must be a 2D tensor.");
        return NONE_VAL;
    }
    int64_t m = A->shape[0];
    int64_t n = A->shape[1];
    if (m < n) {
        runtimeError("torch.linalg.qr: leading dimension m must be >= trailing dimension n.");
        return NONE_VAL;
    }

    const double* aData = tensorGetDataOrDequant(A);
    int64_t qShape[] = {m, n};
    int64_t rShape[] = {n, n};
    ObjTensor* Q = newTensor(2, qShape);
    push(OBJ_VAL(Q));
    ObjTensor* R = newTensor(2, rShape);
    push(OBJ_VAL(R));

    double* v = (double*)malloc(sizeof(double) * (size_t)(m * n));
    if (!v) {
        pop(); pop();
        runtimeError("torch.linalg.qr: out of memory.");
        return NONE_VAL;
    }
    for (int64_t r = 0; r < m; r++) {
        for (int64_t c = 0; c < n; c++) {
            v[c * m + r] = aData[r * n + c];
        }
    }

    memset(R->data, 0, sizeof(double) * (size_t)(n * n));

    for (int64_t j = 0; j < n; j++) {
        double* vj = v + (j * m);
        double norm = 0.0;
        for (int64_t i = 0; i < m; i++) norm += vj[i] * vj[i];
        norm = sqrt(norm);
        R->data[j * n + j] = norm;

        double invNorm = norm > 1e-15 ? (1.0 / norm) : 0.0;
        for (int64_t i = 0; i < m; i++) {
            Q->data[i * n + j] = vj[i] * invNorm;
        }

        for (int64_t k = j + 1; k < n; k++) {
            double* vk = v + (k * m);
            double dot = 0.0;
            for (int64_t i = 0; i < m; i++) {
                dot += Q->data[i * n + j] * vk[i];
            }
            R->data[j * n + k] = dot;
            for (int64_t i = 0; i < m; i++) {
                vk[i] -= dot * Q->data[i * n + j];
            }
        }
    }

    free(v);

    ObjList* result = newList();
    push(OBJ_VAL(result));
    listAppend(result, OBJ_VAL(Q));
    listAppend(result, OBJ_VAL(R));
    pop(); // result
    pop(); // R
    pop(); // Q
    return OBJ_VAL(result);
}

Value torchLinalgCholeskyNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.linalg.cholesky(A) requires a 2D square tensor.");
        return NONE_VAL;
    }
    ObjTensor* A = AS_TENSOR(args[0]);
    if (A->ndim != 2 || A->shape[0] != A->shape[1]) {
        runtimeError("torch.linalg.cholesky: matrix must be 2D square.");
        return NONE_VAL;
    }
    int64_t n = A->shape[0];
    const double* aData = tensorGetDataOrDequant(A);

    ObjTensor* L = newTensor(2, A->shape);
    push(OBJ_VAL(L));
    memset(L->data, 0, sizeof(double) * (size_t)(n * n));

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double s = 0.0;
            for (int64_t k = 0; k < j; k++) {
                s += L->data[i * n + k] * L->data[j * n + k];
            }
            if (i == j) {
                double val = aData[i * n + i] - s;
                if (val < 0.0) val = 0.0;
                L->data[i * n + i] = sqrt(val);
            } else {
                double diag = L->data[j * n + j];
                L->data[i * n + j] = (diag > 1e-15) ? ((aData[i * n + j] - s) / diag) : 0.0;
            }
        }
    }

    return pop();
}

static void svdInternal(const double* A, int64_t m, int64_t n, double* U, double* S, double* Vh) {
    double* B = (double*)malloc(sizeof(double) * (size_t)(m * n));
    double* V = (double*)malloc(sizeof(double) * (size_t)(n * n));
    if (!B || !V) {
        if (B) free(B);
        if (V) free(V);
        return;
    }
    memcpy(B, A, sizeof(double) * (size_t)(m * n));
    memset(V, 0, sizeof(double) * (size_t)(n * n));
    for (int64_t i = 0; i < n; i++) V[i * n + i] = 1.0;

    int maxSweeps = 30;
    double tol = 1e-12;
    for (int sweep = 0; sweep < maxSweeps; sweep++) {
        double maxC = 0.0;
        for (int64_t j = 0; j < n - 1; j++) {
            for (int64_t k = j + 1; k < n; k++) {
                double p = 0.0, q = 0.0, r = 0.0;
                for (int64_t i = 0; i < m; i++) {
                    double bj = B[i * n + j];
                    double bk = B[i * n + k];
                    p += bj * bk;
                    q += bj * bj;
                    r += bk * bk;
                }
                double denom = sqrt(q * r);
                double err = denom > 1e-15 ? fabs(p) / denom : 0.0;
                if (err > maxC) maxC = err;
                if (err > tol) {
                    double tau = (r - q) / (2.0 * p);
                    double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                    double c = 1.0 / sqrt(1.0 + t * t);
                    double s = t * c;
                    for (int64_t i = 0; i < m; i++) {
                        double bj = B[i * n + j];
                        double bk = B[i * n + k];
                        B[i * n + j] = c * bj - s * bk;
                        B[i * n + k] = s * bj + c * bk;
                    }
                    for (int64_t i = 0; i < n; i++) {
                        double vj = V[i * n + j];
                        double vk = V[i * n + k];
                        V[i * n + j] = c * vj - s * vk;
                        V[i * n + k] = s * vj + c * vk;
                    }
                }
            }
        }
        if (maxC < tol) break;
    }

    for (int64_t j = 0; j < n; j++) {
        double norm = 0.0;
        for (int64_t i = 0; i < m; i++) norm += B[i * n + j] * B[i * n + j];
        norm = sqrt(norm);
        S[j] = norm;
        double invNorm = norm > 1e-15 ? (1.0 / norm) : 0.0;
        for (int64_t i = 0; i < m; i++) {
            U[i * n + j] = B[i * n + j] * invNorm;
        }
    }

    for (int64_t i = 0; i < n - 1; i++) {
        int64_t best = i;
        for (int64_t j = i + 1; j < n; j++) {
            if (S[j] > S[best]) best = j;
        }
        if (best != i) {
            double tmpS = S[i]; S[i] = S[best]; S[best] = tmpS;
            for (int64_t r = 0; r < m; r++) {
                double tmpU = U[r * n + i]; U[r * n + i] = U[r * n + best]; U[r * n + best] = tmpU;
            }
            for (int64_t r = 0; r < n; r++) {
                double tmpV = V[r * n + i]; V[r * n + i] = V[r * n + best]; V[r * n + best] = tmpV;
            }
        }
    }

    for (int64_t r = 0; r < n; r++) {
        for (int64_t c = 0; c < n; c++) {
            Vh[r * n + c] = V[c * n + r];
        }
    }

    free(B);
    free(V);
}

Value torchLinalgSvdNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.linalg.svd(A) requires a 2D tensor.");
        return NONE_VAL;
    }
    ObjTensor* A = AS_TENSOR(args[0]);
    if (A->ndim != 2) {
        runtimeError("torch.linalg.svd: input must be a 2D tensor.");
        return NONE_VAL;
    }
    int64_t m = A->shape[0];
    int64_t n = A->shape[1];
    const double* aData = tensorGetDataOrDequant(A);

    if (m >= n) {
        int64_t uShape[] = {m, n};
        int64_t sShape[] = {n};
        int64_t vhShape[] = {n, n};
        ObjTensor* U = newTensor(2, uShape);
        push(OBJ_VAL(U));
        ObjTensor* S = newTensor(1, sShape);
        push(OBJ_VAL(S));
        ObjTensor* Vh = newTensor(2, vhShape);
        push(OBJ_VAL(Vh));

        svdInternal(aData, m, n, U->data, S->data, Vh->data);

        ObjList* res = newList();
        push(OBJ_VAL(res));
        listAppend(res, OBJ_VAL(U));
        listAppend(res, OBJ_VAL(S));
        listAppend(res, OBJ_VAL(Vh));
        pop(); pop(); pop(); pop();
        return OBJ_VAL(res);
    } else {
        double* aT = (double*)malloc(sizeof(double) * (size_t)(m * n));
        for (int64_t r = 0; r < m; r++) {
            for (int64_t c = 0; c < n; c++) {
                aT[c * m + r] = aData[r * n + c];
            }
        }
        double* U_t = (double*)malloc(sizeof(double) * (size_t)(n * m));
        double* S_t = (double*)malloc(sizeof(double) * (size_t)(m));
        double* Vh_t = (double*)malloc(sizeof(double) * (size_t)(m * m));

        svdInternal(aT, n, m, U_t, S_t, Vh_t);

        int64_t uShape[] = {m, m};
        int64_t sShape[] = {m};
        int64_t vhShape[] = {m, n};
        ObjTensor* U = newTensor(2, uShape);
        push(OBJ_VAL(U));
        ObjTensor* S = newTensor(1, sShape);
        push(OBJ_VAL(S));
        ObjTensor* Vh = newTensor(2, vhShape);
        push(OBJ_VAL(Vh));

        for (int64_t r = 0; r < m; r++) {
            for (int64_t c = 0; c < m; c++) {
                U->data[r * m + c] = Vh_t[c * m + r];
            }
        }
        memcpy(S->data, S_t, sizeof(double) * (size_t)m);
        for (int64_t r = 0; r < m; r++) {
            for (int64_t c = 0; c < n; c++) {
                Vh->data[r * n + c] = U_t[c * m + r];
            }
        }

        free(aT); free(U_t); free(S_t); free(Vh_t);

        ObjList* res = newList();
        push(OBJ_VAL(res));
        listAppend(res, OBJ_VAL(U));
        listAppend(res, OBJ_VAL(S));
        listAppend(res, OBJ_VAL(Vh));
        pop(); pop(); pop(); pop();
        return OBJ_VAL(res);
    }
}

Value torchLinalgPinvNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.linalg.pinv(A, [rcond=1e-15]) requires a 2D tensor.");
        return NONE_VAL;
    }
    ObjTensor* A = AS_TENSOR(args[0]);
    if (A->ndim != 2) {
        runtimeError("torch.linalg.pinv: input must be a 2D tensor.");
        return NONE_VAL;
    }
    double rcond = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e-15;

    int64_t m = A->shape[0];
    int64_t n = A->shape[1];
    int64_t kDim = m < n ? m : n;

    Value svdResVal = torchLinalgSvdNative(1, args);
    if (!IS_LIST(svdResVal)) return NONE_VAL;
    ObjList* svdList = AS_LIST(svdResVal);
    ObjTensor* U = AS_TENSOR(svdList->items.values[0]);
    ObjTensor* S = AS_TENSOR(svdList->items.values[1]);
    ObjTensor* Vh = AS_TENSOR(svdList->items.values[2]);

    double maxS = S->data[0];
    double cutoff = rcond * maxS;

    int64_t pinvShape[] = {n, m};
    ObjTensor* pinv = newTensor(2, pinvShape);
    push(OBJ_VAL(pinv));
    memset(pinv->data, 0, sizeof(double) * (size_t)(n * m));

    for (int64_t r = 0; r < n; r++) {
        for (int64_t c = 0; c < m; c++) {
            double sum = 0.0;
            for (int64_t k = 0; k < kDim; k++) {
                double sVal = S->data[k];
                if (sVal > cutoff) {
                    double vVal = Vh->data[k * n + r];
                    double uVal = U->data[c * U->shape[1] + k];
                    sum += vVal * (1.0 / sVal) * uVal;
                }
            }
            pinv->data[r * m + c] = sum;
        }
    }

    return pop();
}

// ============================================================================
// Tensor Wrangling, Joining & Splitting
// ============================================================================

Value torchWhereNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0])) {
        runtimeError("torch.where(condition, x, y) requires condition tensor and 2 choices.");
        return NONE_VAL;
    }
    ObjTensor* cond = AS_TENSOR(args[0]);
    const double* cData = tensorGetDataOrDequant(cond);
    int64_t total = cond->totalElements;

    ObjTensor* xTensor = IS_TENSOR(args[1]) ? AS_TENSOR(args[1]) : NULL;
    double xNum = IS_NUMBER(args[1]) ? AS_NUMBER(args[1]) : 0.0;
    const double* xData = xTensor ? tensorGetDataOrDequant(xTensor) : NULL;

    ObjTensor* yTensor = IS_TENSOR(args[2]) ? AS_TENSOR(args[2]) : NULL;
    double yNum = IS_NUMBER(args[2]) ? AS_NUMBER(args[2]) : 0.0;
    const double* yData = yTensor ? tensorGetDataOrDequant(yTensor) : NULL;

    ObjTensor* out = newTensor(cond->ndim, cond->shape);
    push(OBJ_VAL(out));

    for (int64_t i = 0; i < total; i++) {
        bool isTrue = (cData[i] != 0.0);
        if (isTrue) {
            out->data[i] = xData ? (i < xTensor->totalElements ? xData[i] : 0.0) : xNum;
        } else {
            out->data[i] = yData ? (i < yTensor->totalElements ? yData[i] : 0.0) : yNum;
        }
    }

    return pop();
}

Value torchStackNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("torch.stack(tensors, [dim=0]) requires a list of tensors.");
        return NONE_VAL;
    }
    ObjList* list = NULL;
    int64_t dim = 0;
    if (IS_LIST(args[0])) {
        list = AS_LIST(args[0]);
        if (argCount >= 2 && IS_NUMBER(args[1])) dim = (int64_t)AS_NUMBER(args[1]);
    } else {
        runtimeError("torch.stack: first argument must be a list of tensors.");
        return NONE_VAL;
    }
    if (list->items.count == 0) {
        runtimeError("torch.stack: cannot stack empty list.");
        return NONE_VAL;
    }
    if (!IS_TENSOR(list->items.values[0])) {
        runtimeError("torch.stack: items must be tensors.");
        return NONE_VAL;
    }
    ObjTensor* first = AS_TENSOR(list->items.values[0]);
    int inNdim = first->ndim;
    int outNdim = inNdim + 1;
    if (outNdim > 8) {
        runtimeError("torch.stack: maximum ndim (8) exceeded.");
        return NONE_VAL;
    }
    if (dim < 0) dim += outNdim;
    if (dim < 0 || dim >= outNdim) dim = 0;

    int64_t N = list->items.count;
    int64_t outShape[8];
    int curInDim = 0;
    for (int d = 0; d < outNdim; d++) {
        if (d == dim) {
            outShape[d] = N;
        } else {
            outShape[d] = first->shape[curInDim++];
        }
    }

    ObjTensor* out = newTensor(outNdim, outShape);
    push(OBJ_VAL(out));

    int64_t elemPerTensor = first->totalElements;
    for (int64_t i = 0; i < N; i++) {
        if (!IS_TENSOR(list->items.values[i])) {
            pop();
            runtimeError("torch.stack: all items must be tensors.");
            return NONE_VAL;
        }
        ObjTensor* t = AS_TENSOR(list->items.values[i]);
        if (t->totalElements != elemPerTensor) {
            pop();
            runtimeError("torch.stack: all tensors must have the same shape.");
            return NONE_VAL;
        }
    }

    if (dim == 0) {
        for (int64_t i = 0; i < N; i++) {
            ObjTensor* t = AS_TENSOR(list->items.values[i]);
            const double* src = tensorGetDataOrDequant(t);
            memcpy(out->data + (i * elemPerTensor), src, sizeof(double) * (size_t)elemPerTensor);
        }
    } else {
        int64_t outerCount = 1;
        for (int d = 0; d < dim; d++) outerCount *= outShape[d];
        int64_t innerCount = 1;
        for (int d = (int)dim + 1; d < outNdim; d++) innerCount *= outShape[d];

        for (int64_t o = 0; o < outerCount; o++) {
            for (int64_t i = 0; i < N; i++) {
                ObjTensor* t = AS_TENSOR(list->items.values[i]);
                const double* src = tensorGetDataOrDequant(t);
                const double* srcSlice = src + (o * innerCount);
                double* dstSlice = out->data + (o * N * innerCount + i * innerCount);
                memcpy(dstSlice, srcSlice, sizeof(double) * (size_t)innerCount);
            }
        }
    }

    return pop();
}

Value torchCatNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("torch.cat(tensors, [dim=0]) requires a list of tensors.");
        return NONE_VAL;
    }
    ObjList* list = NULL;
    int64_t dim = 0;
    if (IS_LIST(args[0])) {
        list = AS_LIST(args[0]);
        if (argCount >= 2 && IS_NUMBER(args[1])) dim = (int64_t)AS_NUMBER(args[1]);
    } else {
        runtimeError("torch.cat: first argument must be a list of tensors.");
        return NONE_VAL;
    }
    if (list->items.count == 0) {
        runtimeError("torch.cat: cannot concatenate empty list.");
        return NONE_VAL;
    }
    if (!IS_TENSOR(list->items.values[0])) {
        runtimeError("torch.cat: items must be tensors.");
        return NONE_VAL;
    }
    ObjTensor* first = AS_TENSOR(list->items.values[0]);
    int ndim = first->ndim;
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) dim = 0;

    int64_t outShape[8];
    for (int d = 0; d < ndim; d++) outShape[d] = first->shape[d];

    int64_t totalDimSize = first->shape[dim];
    for (int i = 1; i < list->items.count; i++) {
        if (!IS_TENSOR(list->items.values[i])) {
            runtimeError("torch.cat: all items must be tensors.");
            return NONE_VAL;
        }
        ObjTensor* t = AS_TENSOR(list->items.values[i]);
        if (t->ndim != ndim) {
            runtimeError("torch.cat: all tensors must have same number of dimensions.");
            return NONE_VAL;
        }
        for (int d = 0; d < ndim; d++) {
            if (d != dim && t->shape[d] != first->shape[d]) {
                runtimeError("torch.cat: sizes must match except along concatenation dimension.");
                return NONE_VAL;
            }
        }
        totalDimSize += t->shape[dim];
    }
    outShape[dim] = totalDimSize;

    ObjTensor* out = newTensor(ndim, outShape);
    push(OBJ_VAL(out));

    int64_t outerCount = 1;
    for (int d = 0; d < dim; d++) outerCount *= outShape[d];
    int64_t innerCount = 1;
    for (int d = (int)dim + 1; d < ndim; d++) innerCount *= outShape[d];

    for (int64_t o = 0; o < outerCount; o++) {
        int64_t dimOffset = 0;
        for (int i = 0; i < list->items.count; i++) {
            ObjTensor* t = AS_TENSOR(list->items.values[i]);
            const double* src = tensorGetDataOrDequant(t);
            int64_t tDimSize = t->shape[dim];
            const double* srcSlice = src + (o * tDimSize * innerCount);
            double* dstSlice = out->data + (o * totalDimSize * innerCount + dimOffset * innerCount);
            memcpy(dstSlice, srcSlice, sizeof(double) * (size_t)(tDimSize * innerCount));
            dimOffset += tDimSize;
        }
    }

    return pop();
}

Value torchSplitNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0])) {
        runtimeError("torch.split(tensor, split_size_or_sections, [dim=0]) requires a tensor and split size/sections.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 0;
    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) dim = 0;

    int64_t dimSize = in->shape[dim];
    ObjList* result = newList();
    push(OBJ_VAL(result));

    int64_t outerCount = 1;
    for (int d = 0; d < dim; d++) outerCount *= in->shape[d];
    int64_t innerCount = 1;
    for (int d = (int)dim + 1; d < in->ndim; d++) innerCount *= in->shape[d];
    const double* src = tensorGetDataOrDequant(in);

    if (IS_NUMBER(args[1])) {
        int64_t splitSize = (int64_t)AS_NUMBER(args[1]);
        if (splitSize <= 0) splitSize = 1;

        int64_t offset = 0;
        while (offset < dimSize) {
            int64_t curSize = (offset + splitSize <= dimSize) ? splitSize : (dimSize - offset);
            int64_t subShape[8];
            for (int d = 0; d < in->ndim; d++) subShape[d] = in->shape[d];
            subShape[dim] = curSize;

            ObjTensor* sub = newTensor(in->ndim, subShape);
            push(OBJ_VAL(sub));
            for (int64_t o = 0; o < outerCount; o++) {
                const double* sSlice = src + (o * dimSize * innerCount + offset * innerCount);
                double* dSlice = sub->data + (o * curSize * innerCount);
                memcpy(dSlice, sSlice, sizeof(double) * (size_t)(curSize * innerCount));
            }
            listAppend(result, OBJ_VAL(sub));
            pop(); // sub
            offset += curSize;
        }
    } else if (IS_LIST(args[1])) {
        ObjList* secList = AS_LIST(args[1]);
        int64_t offset = 0;
        for (int i = 0; i < secList->items.count; i++) {
            int64_t curSize = IS_NUMBER(secList->items.values[i]) ? (int64_t)AS_NUMBER(secList->items.values[i]) : 0;
            if (curSize < 0) curSize = 0;
            if (offset + curSize > dimSize) curSize = dimSize - offset;
            if (curSize <= 0) continue;

            int64_t subShape[8];
            for (int d = 0; d < in->ndim; d++) subShape[d] = in->shape[d];
            subShape[dim] = curSize;

            ObjTensor* sub = newTensor(in->ndim, subShape);
            push(OBJ_VAL(sub));
            for (int64_t o = 0; o < outerCount; o++) {
                const double* sSlice = src + (o * dimSize * innerCount + offset * innerCount);
                double* dSlice = sub->data + (o * curSize * innerCount);
                memcpy(dSlice, sSlice, sizeof(double) * (size_t)(curSize * innerCount));
            }
            listAppend(result, OBJ_VAL(sub));
            pop(); // sub
            offset += curSize;
        }
    }

    return pop(); // result
}

Value torchChunkNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("torch.chunk(tensor, chunks, [dim=0]) requires a tensor and chunks count.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t chunks = (int64_t)AS_NUMBER(args[1]);
    if (chunks <= 0) chunks = 1;
    int64_t dim = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 0;
    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) dim = 0;

    int64_t dimSize = in->shape[dim];
    int64_t splitSize = (dimSize + chunks - 1) / chunks;
    if (splitSize <= 0) splitSize = 1;

    Value splitArgs[3] = { args[0], INT_VAL(splitSize), INT_VAL(dim) };
    return torchSplitNative(3, splitArgs);
}

static int compDoubles(const void* a, const void* b) {
    double diff = *(const double*)a - *(const double*)b;
    return (diff > 0.0) ? 1 : ((diff < 0.0) ? -1 : 0);
}

Value torchUniqueNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.unique(input, [sorted=True, return_counts=False]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    bool retCounts = (argCount >= 3 && IS_BOOL(args[2])) ? AS_BOOL(args[2]) : false;
    int64_t N = in->totalElements;
    if (N == 0) {
        int64_t zeroShape[] = {0};
        return OBJ_VAL(newTensor(1, zeroShape));
    }

    const double* src = tensorGetDataOrDequant(in);
    double* sorted = (double*)malloc(sizeof(double) * (size_t)N);
    memcpy(sorted, src, sizeof(double) * (size_t)N);
    qsort(sorted, (size_t)N, sizeof(double), compDoubles);

    int64_t numUnique = 1;
    for (int64_t i = 1; i < N; i++) {
        if (fabs(sorted[i] - sorted[i - 1]) > 1e-12) numUnique++;
    }

    int64_t uShape[] = {numUnique};
    ObjTensor* uniqueTensor = newTensor(1, uShape);
    push(OBJ_VAL(uniqueTensor));
    ObjTensor* countsTensor = retCounts ? newTensor(1, uShape) : NULL;
    if (countsTensor) push(OBJ_VAL(countsTensor));

    uniqueTensor->data[0] = sorted[0];
    int64_t curCount = 1;
    int64_t uIdx = 0;
    for (int64_t i = 1; i < N; i++) {
        if (fabs(sorted[i] - sorted[i - 1]) > 1e-12) {
            if (countsTensor) countsTensor->data[uIdx] = (double)curCount;
            uIdx++;
            uniqueTensor->data[uIdx] = sorted[i];
            curCount = 1;
        } else {
            curCount++;
        }
    }
    if (countsTensor) countsTensor->data[uIdx] = (double)curCount;

    free(sorted);

    if (retCounts) {
        ObjList* res = newList();
        push(OBJ_VAL(res));
        listAppend(res, OBJ_VAL(uniqueTensor));
        listAppend(res, OBJ_VAL(countsTensor));
        pop(); pop(); pop();
        return OBJ_VAL(res);
    }

    return pop();
}

Value torchBincountNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.bincount(input, [weights=None, minlength=0]) requires a 1D tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    ObjTensor* weights = (argCount >= 2 && IS_TENSOR(args[1])) ? AS_TENSOR(args[1]) : NULL;
    int64_t minlength = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 0;

    const double* src = tensorGetDataOrDequant(in);
    const double* wData = weights ? tensorGetDataOrDequant(weights) : NULL;
    int64_t maxVal = 0;
    for (int64_t i = 0; i < in->totalElements; i++) {
        int64_t v = (int64_t)src[i];
        if (v > maxVal) maxVal = v;
    }

    int64_t outLen = maxVal + 1;
    if (outLen < minlength) outLen = minlength;
    if (outLen <= 0) outLen = 1;

    int64_t shape[] = {outLen};
    ObjTensor* out = newTensor(1, shape);
    memset(out->data, 0, sizeof(double) * (size_t)outLen);

    for (int64_t i = 0; i < in->totalElements; i++) {
        int64_t idx = (int64_t)src[i];
        if (idx >= 0 && idx < outLen) {
            out->data[idx] += wData ? wData[i] : 1.0;
        }
    }

    return OBJ_VAL(out);
}

Value torchErfNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.erf(input) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    const double* src = tensorGetDataOrDequant(in);
    ObjTensor* out = newTensor(in->ndim, in->shape);
    for (int64_t i = 0; i < in->totalElements; i++) {
        out->data[i] = erf(src[i]);
    }
    return OBJ_VAL(out);
}

Value torchCumprodNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.cumprod(input, [dim=0]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t dim = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 0;
    if (dim < 0) dim += in->ndim;
    if (dim < 0 || dim >= in->ndim) dim = 0;

    int64_t dimSize = in->shape[dim];
    int64_t outerCount = 1;
    for (int d = 0; d < dim; d++) outerCount *= in->shape[d];
    int64_t innerCount = 1;
    for (int d = (int)dim + 1; d < in->ndim; d++) innerCount *= in->shape[d];

    const double* src = tensorGetDataOrDequant(in);
    ObjTensor* out = newTensor(in->ndim, in->shape);

    for (int64_t o = 0; o < outerCount; o++) {
        for (int64_t inn = 0; inn < innerCount; inn++) {
            double prod = 1.0;
            for (int64_t k = 0; k < dimSize; k++) {
                int64_t idx = o * dimSize * innerCount + k * innerCount + inn;
                prod *= src[idx];
                out->data[idx] = prod;
            }
        }
    }

    return OBJ_VAL(out);
}

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ------------------------------------------------------------------------------
// Audio & Signal Processing (torch.fft, STFT, Mel-Scale Filterbanks)
// ------------------------------------------------------------------------------

static void computeDft1D(const double* inReal, const double* inImag,
                         double* outReal, double* outImag, int64_t n, bool inverse) {
    if (n <= 0) return;
    bool isPow2 = (n > 0) && ((n & (n - 1)) == 0);
    if (isPow2 && n >= 2) {
        for (int64_t i = 0; i < n; i++) {
            outReal[i] = inReal ? inReal[i] : 0.0;
            outImag[i] = inImag ? inImag[i] : 0.0;
        }
        int64_t j = 0;
        for (int64_t i = 0; i < n - 1; i++) {
            if (i < j) {
                double tr = outReal[i]; outReal[i] = outReal[j]; outReal[j] = tr;
                double ti = outImag[i]; outImag[i] = outImag[j]; outImag[j] = ti;
            }
            int64_t k = n / 2;
            while (k <= j) {
                j -= k;
                k /= 2;
            }
            j += k;
        }
        double sign = inverse ? 1.0 : -1.0;
        for (int64_t len = 2; len <= n; len <<= 1) {
            double angle = sign * 2.0 * M_PI / (double)len;
            double wlen_r = cos(angle);
            double wlen_i = sin(angle);
            for (int64_t i = 0; i < n; i += len) {
                double w_r = 1.0;
                double w_i = 0.0;
                for (int64_t k = 0; k < len / 2; k++) {
                    double u_r = outReal[i + k];
                    double u_i = outImag[i + k];
                    double v_r = outReal[i + k + len / 2] * w_r - outImag[i + k + len / 2] * w_i;
                    double v_i = outReal[i + k + len / 2] * w_i + outImag[i + k + len / 2] * w_r;
                    outReal[i + k] = u_r + v_r;
                    outImag[i + k] = u_i + v_i;
                    outReal[i + k + len / 2] = u_r - v_r;
                    outImag[i + k + len / 2] = u_i - v_i;
                    double next_w_r = w_r * wlen_r - w_i * wlen_i;
                    double next_w_i = w_r * wlen_i + w_i * wlen_r;
                    w_r = next_w_r;
                    w_i = next_w_i;
                }
            }
        }
        if (inverse) {
            double invN = 1.0 / (double)n;
            for (int64_t i = 0; i < n; i++) {
                outReal[i] *= invN;
                outImag[i] *= invN;
            }
        }
    } else {
        double sign = inverse ? 1.0 : -1.0;
        double factor = inverse ? (1.0 / (double)n) : 1.0;
        for (int64_t k = 0; k < n; k++) {
            double sumR = 0.0;
            double sumI = 0.0;
            for (int64_t t = 0; t < n; t++) {
                double angle = sign * 2.0 * M_PI * (double)(k * t) / (double)n;
                double c = cos(angle);
                double s = sin(angle);
                double xr = inReal ? inReal[t] : 0.0;
                double xi = inImag ? inImag[t] : 0.0;
                sumR += xr * c - xi * s;
                sumI += xr * s + xi * c;
            }
            outReal[k] = sumR * factor;
            outImag[k] = sumI * factor;
        }
    }
}

Value torchFftFftNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.fft.fft(input, [n]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t n = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) :
                ((in->ndim == 2 && in->shape[1] == 2) ? in->shape[0] : (in->ndim >= 1 ? in->shape[in->ndim - 1] : in->totalElements));
    if (n <= 0) n = 1;

    double* inR = (double*)malloc(sizeof(double) * (size_t)n);
    double* inI = (double*)malloc(sizeof(double) * (size_t)n);
    memset(inR, 0, sizeof(double) * (size_t)n);
    memset(inI, 0, sizeof(double) * (size_t)n);

    if (in->ndim == 2 && in->shape[1] == 2) {
        int64_t copyLen = in->shape[0] < n ? in->shape[0] : n;
        for (int64_t i = 0; i < copyLen; i++) {
            inR[i] = in->data[i * 2];
            inI[i] = in->data[i * 2 + 1];
        }
    } else {
        int64_t copyLen = in->totalElements < n ? in->totalElements : n;
        for (int64_t i = 0; i < copyLen; i++) {
            inR[i] = in->data[i];
        }
    }

    int64_t outShape[] = {n, 2};
    ObjTensor* out = newTensor(2, outShape);
    double* outR = (double*)malloc(sizeof(double) * (size_t)n);
    double* outI = (double*)malloc(sizeof(double) * (size_t)n);
    computeDft1D(inR, inI, outR, outI, n, false);
    for (int64_t i = 0; i < n; i++) {
        out->data[i * 2] = outR[i];
        out->data[i * 2 + 1] = outI[i];
    }
    free(inR); free(inI); free(outR); free(outI);
    return OBJ_VAL(out);
}

Value torchFftIfftNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.fft.ifft(input, [n]) requires a tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t n = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) :
                ((in->ndim == 2 && in->shape[1] == 2) ? in->shape[0] : (in->ndim >= 1 ? in->shape[in->ndim - 1] : in->totalElements));
    if (n <= 0) n = 1;

    double* inR = (double*)malloc(sizeof(double) * (size_t)n);
    double* inI = (double*)malloc(sizeof(double) * (size_t)n);
    memset(inR, 0, sizeof(double) * (size_t)n);
    memset(inI, 0, sizeof(double) * (size_t)n);

    if (in->ndim == 2 && in->shape[1] == 2) {
        int64_t copyLen = in->shape[0] < n ? in->shape[0] : n;
        for (int64_t i = 0; i < copyLen; i++) {
            inR[i] = in->data[i * 2];
            inI[i] = in->data[i * 2 + 1];
        }
    } else {
        int64_t copyLen = in->totalElements < n ? in->totalElements : n;
        for (int64_t i = 0; i < copyLen; i++) {
            inR[i] = in->data[i];
        }
    }

    int64_t outShape[] = {n, 2};
    ObjTensor* out = newTensor(2, outShape);
    double* outR = (double*)malloc(sizeof(double) * (size_t)n);
    double* outI = (double*)malloc(sizeof(double) * (size_t)n);
    computeDft1D(inR, inI, outR, outI, n, true);
    for (int64_t i = 0; i < n; i++) {
        out->data[i * 2] = outR[i];
        out->data[i * 2 + 1] = outI[i];
    }
    free(inR); free(inI); free(outR); free(outI);
    return OBJ_VAL(out);
}

Value torchFftRfftNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.fft.rfft(input, [n]) requires a 1D real tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t n = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : (in->ndim >= 1 ? in->shape[in->ndim - 1] : in->totalElements);
    if (n <= 0) n = 1;

    double* inR = (double*)malloc(sizeof(double) * (size_t)n);
    double* inI = (double*)malloc(sizeof(double) * (size_t)n);
    memset(inR, 0, sizeof(double) * (size_t)n);
    memset(inI, 0, sizeof(double) * (size_t)n);
    int64_t copyLen = in->totalElements < n ? in->totalElements : n;
    for (int64_t i = 0; i < copyLen; i++) inR[i] = in->data[i];

    int64_t numOut = n / 2 + 1;
    int64_t outShape[] = {numOut, 2};
    ObjTensor* out = newTensor(2, outShape);

    double* outR = (double*)malloc(sizeof(double) * (size_t)n);
    double* outI = (double*)malloc(sizeof(double) * (size_t)n);
    computeDft1D(inR, inI, outR, outI, n, false);
    for (int64_t i = 0; i < numOut; i++) {
        out->data[i * 2] = outR[i];
        out->data[i * 2 + 1] = outI[i];
    }
    free(inR); free(inI); free(outR); free(outI);
    return OBJ_VAL(out);
}

Value torchFftIrfftNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.fft.irfft(input, [n]) requires a complex tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t numIn = (in->ndim == 2 && in->shape[1] == 2) ? in->shape[0] : (in->totalElements / 2);
    int64_t n = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : (2 * (numIn - 1));
    if (n <= 0) n = 1;

    double* fullR = (double*)malloc(sizeof(double) * (size_t)n);
    double* fullI = (double*)malloc(sizeof(double) * (size_t)n);
    memset(fullR, 0, sizeof(double) * (size_t)n);
    memset(fullI, 0, sizeof(double) * (size_t)n);

    int64_t limit = numIn < n ? numIn : n;
    for (int64_t i = 0; i < limit; i++) {
        fullR[i] = in->data[i * 2];
        fullI[i] = in->data[i * 2 + 1];
    }
    // Conjugate symmetry for negative frequencies
    for (int64_t i = 1; i < n - limit + 1 && i < limit; i++) {
        int64_t negIdx = n - i;
        if (negIdx < n && negIdx >= limit) {
            fullR[negIdx] = in->data[i * 2];
            fullI[negIdx] = -in->data[i * 2 + 1];
        }
    }

    double* outR = (double*)malloc(sizeof(double) * (size_t)n);
    double* outI = (double*)malloc(sizeof(double) * (size_t)n);
    computeDft1D(fullR, fullI, outR, outI, n, true);

    int64_t outShape[] = {n};
    ObjTensor* out = newTensor(1, outShape);
    for (int64_t i = 0; i < n; i++) out->data[i] = outR[i];

    free(fullR); free(fullI); free(outR); free(outI);
    return OBJ_VAL(out);
}

// ------------------------------------------------------------------------------
// Short-Time Fourier Transform (torch.stft / torch.istft)
// ------------------------------------------------------------------------------

Value torchStftNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.stft(input, n_fft, [hop_length, win_length]) requires a 1D tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    int64_t L = in->totalElements;
    int64_t n_fft = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 400;
    int64_t hop_length = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : (n_fft / 4);
    int64_t win_length = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : n_fft;
    if (hop_length <= 0) hop_length = 1;
    if (win_length <= 0) win_length = n_fft;

    int64_t num_frames = 1 + (L >= win_length ? (L - win_length) / hop_length : 0);
    int64_t num_freqs = n_fft / 2 + 1;
    int64_t outShape[] = {num_freqs, num_frames, 2};
    ObjTensor* out = newTensor(3, outShape);

    // Precompute Hann window
    double* window = (double*)malloc(sizeof(double) * (size_t)win_length);
    for (int64_t i = 0; i < win_length; i++) {
        window[i] = 0.5 * (1.0 - cos(2.0 * M_PI * (double)i / (double)(win_length > 1 ? win_length - 1 : 1)));
    }

    double* frameR = (double*)malloc(sizeof(double) * (size_t)n_fft);
    double* frameI = (double*)malloc(sizeof(double) * (size_t)n_fft);
    double* specR = (double*)malloc(sizeof(double) * (size_t)n_fft);
    double* specI = (double*)malloc(sizeof(double) * (size_t)n_fft);

    for (int64_t f = 0; f < num_frames; f++) {
        int64_t start = f * hop_length;
        memset(frameR, 0, sizeof(double) * (size_t)n_fft);
        memset(frameI, 0, sizeof(double) * (size_t)n_fft);
        for (int64_t i = 0; i < win_length; i++) {
            if (start + i < L) {
                frameR[i] = in->data[start + i] * window[i];
            }
        }
        computeDft1D(frameR, frameI, specR, specI, n_fft, false);
        for (int64_t k = 0; k < num_freqs; k++) {
            int64_t outIdx = (k * num_frames + f) * 2;
            out->data[outIdx] = specR[k];
            out->data[outIdx + 1] = specI[k];
        }
    }

    free(window); free(frameR); free(frameI); free(specR); free(specI);
    return OBJ_VAL(out);
}

Value torchIstftNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("torch.istft(stft_tensor, n_fft, [hop_length, win_length]) requires a 3D STFT tensor.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    if (in->ndim < 3 || in->shape[2] != 2) {
        runtimeError("torch.istft requires tensor of shape [num_freqs, num_frames, 2].");
        return NONE_VAL;
    }
    int64_t num_freqs = in->shape[0];
    int64_t num_frames = in->shape[1];
    int64_t n_fft = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : (2 * (num_freqs - 1));
    int64_t hop_length = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : (n_fft / 4);
    int64_t win_length = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : n_fft;
    if (hop_length <= 0) hop_length = 1;
    if (win_length <= 0) win_length = n_fft;

    int64_t totalLen = (num_frames - 1) * hop_length + win_length;
    int64_t outShape[] = {totalLen};
    ObjTensor* out = newTensor(1, outShape);
    double* winWeight = (double*)calloc((size_t)totalLen, sizeof(double));

    double* window = (double*)malloc(sizeof(double) * (size_t)win_length);
    for (int64_t i = 0; i < win_length; i++) {
        window[i] = 0.5 * (1.0 - cos(2.0 * M_PI * (double)i / (double)(win_length > 1 ? win_length - 1 : 1)));
    }

    double* fullR = (double*)malloc(sizeof(double) * (size_t)n_fft);
    double* fullI = (double*)malloc(sizeof(double) * (size_t)n_fft);
    double* timeR = (double*)malloc(sizeof(double) * (size_t)n_fft);
    double* timeI = (double*)malloc(sizeof(double) * (size_t)n_fft);

    for (int64_t f = 0; f < num_frames; f++) {
        memset(fullR, 0, sizeof(double) * (size_t)n_fft);
        memset(fullI, 0, sizeof(double) * (size_t)n_fft);
        for (int64_t k = 0; k < num_freqs && k < n_fft; k++) {
            int64_t inIdx = (k * num_frames + f) * 2;
            fullR[k] = in->data[inIdx];
            fullI[k] = in->data[inIdx + 1];
        }
        for (int64_t k = 1; k < num_freqs - 1; k++) {
            int64_t negIdx = n_fft - k;
            if (negIdx < n_fft && negIdx >= num_freqs) {
                fullR[negIdx] = fullR[k];
                fullI[negIdx] = -fullI[k];
            }
        }
        computeDft1D(fullR, fullI, timeR, timeI, n_fft, true);

        int64_t start = f * hop_length;
        for (int64_t i = 0; i < win_length; i++) {
            if (start + i < totalLen) {
                out->data[start + i] += timeR[i] * window[i];
                winWeight[start + i] += window[i] * window[i];
            }
        }
    }

    for (int64_t i = 0; i < totalLen; i++) {
        if (winWeight[i] > 1e-8) {
            out->data[i] /= winWeight[i];
        }
    }

    free(winWeight); free(window); free(fullR); free(fullI); free(timeR); free(timeI);
    return OBJ_VAL(out);
}

// ------------------------------------------------------------------------------
// Mel-Scale Filterbanks & MelSpectrogram (torchaudio.transforms.MelSpectrogram)
// ------------------------------------------------------------------------------

static double hzToMel(double hz) {
    return 2595.0 * log10(1.0 + hz / 700.0);
}

static double melToHz(double mel) {
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

Value torchMelSpectrogramNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("MelSpectrogram(waveform, [sr=16000, n_fft=400, hop=160, n_mels=80]) requires 1D waveform.");
        return NONE_VAL;
    }
    ObjTensor* in = AS_TENSOR(args[0]);
    double sample_rate = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 16000.0;
    int64_t n_fft = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 400;
    int64_t hop_length = (argCount >= 4 && IS_NUMBER(args[3])) ? (int64_t)AS_NUMBER(args[3]) : 160;
    int64_t n_mels = (argCount >= 5 && IS_NUMBER(args[4])) ? (int64_t)AS_NUMBER(args[4]) : 80;
    double f_min = 0.0;
    double f_max = sample_rate / 2.0;

    // Compute STFT
    Value stftArgs[4] = {OBJ_VAL(in), NUMBER_VAL(n_fft), NUMBER_VAL(hop_length), NUMBER_VAL(n_fft)};
    Value stftVal = torchStftNative(4, stftArgs);
    if (!IS_TENSOR(stftVal)) return NONE_VAL;
    ObjTensor* stft = AS_TENSOR(stftVal);

    int64_t num_freqs = stft->shape[0];
    int64_t num_frames = stft->shape[1];

    // Compute Power Spectrogram
    double* power = (double*)malloc(sizeof(double) * (size_t)(num_freqs * num_frames));
    for (int64_t k = 0; k < num_freqs; k++) {
        for (int64_t f = 0; f < num_frames; f++) {
            int64_t idx = (k * num_frames + f) * 2;
            double r = stft->data[idx];
            double im = stft->data[idx + 1];
            power[k * num_frames + f] = r * r + im * im;
        }
    }

    // Mel filterbank points
    double min_mel = hzToMel(f_min);
    double max_mel = hzToMel(f_max);
    double* mel_points = (double*)malloc(sizeof(double) * (size_t)(n_mels + 2));
    double* bin_points = (double*)malloc(sizeof(double) * (size_t)(n_mels + 2));
    for (int64_t i = 0; i < n_mels + 2; i++) {
        double m = min_mel + ((double)i / (double)(n_mels + 1)) * (max_mel - min_mel);
        mel_points[i] = m;
        double hz = melToHz(m);
        bin_points[i] = floor((n_fft + 1) * hz / sample_rate);
    }

    int64_t outShape[] = {n_mels, num_frames};
    ObjTensor* out = newTensor(2, outShape);

    // Apply triangular filters
    for (int64_t m = 0; m < n_mels; m++) {
        int64_t left = (int64_t)bin_points[m];
        int64_t center = (int64_t)bin_points[m + 1];
        int64_t right = (int64_t)bin_points[m + 2];
        if (right <= center) right = center + 1;
        if (center <= left) center = left + 1;

        for (int64_t f = 0; f < num_frames; f++) {
            double mel_val = 0.0;
            for (int64_t k = left; k < center && k < num_freqs; k++) {
                double weight = (double)(k - left) / (double)(center - left);
                mel_val += weight * power[k * num_frames + f];
            }
            for (int64_t k = center; k < right && k < num_freqs; k++) {
                double weight = (double)(right - k) / (double)(right - center);
                mel_val += weight * power[k * num_frames + f];
            }
            // Log-mel compression
            out->data[m * num_frames + f] = log(mel_val > 1e-5 ? mel_val : 1e-5);
        }
    }

    free(power); free(mel_points); free(bin_points);
    return OBJ_VAL(out);
}

// ------------------------------------------------------------------------------
// Sparse Tensors & Graph Computation (torch.sparse)
// ------------------------------------------------------------------------------

static inline ObjString* sparseKeyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

Value torchSparseCooTensorNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.sparse_coo_tensor(indices, values, [size]) requires indices and values tensors.");
        return NONE_VAL;
    }
    ObjTensor* indices = AS_TENSOR(args[0]);
    ObjTensor* values = AS_TENSOR(args[1]);

    int64_t nnz = values->totalElements;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(sparseKeyStr("type")), OBJ_VAL(sparseKeyStr("SparseCOO")));
    dictSet(d, OBJ_VAL(sparseKeyStr("indices")), OBJ_VAL(indices));
    dictSet(d, OBJ_VAL(sparseKeyStr("values")), OBJ_VAL(values));
    dictSet(d, OBJ_VAL(sparseKeyStr("nnz")), INT_VAL(nnz));
    dictSet(d, OBJ_VAL(sparseKeyStr("is_sparse")), BOOL_VAL(true));

    ObjList* shapeList = newList();
    push(OBJ_VAL(shapeList));
    if (argCount >= 3 && IS_LIST(args[2])) {
        ObjList* l = AS_LIST(args[2]);
        for (int i = 0; i < l->items.count; i++) listAppend(shapeList, l->items.values[i]);
    } else {
        int64_t maxRow = 0, maxCol = 0;
        if (indices->ndim == 2 && indices->shape[0] >= 2) {
            for (int64_t i = 0; i < nnz; i++) {
                int64_t r = (int64_t)indices->data[i];
                int64_t c = (int64_t)indices->data[nnz + i];
                if (r > maxRow) maxRow = r;
                if (c > maxCol) maxCol = c;
            }
        }
        listAppend(shapeList, INT_VAL(maxRow + 1));
        listAppend(shapeList, INT_VAL(maxCol + 1));
    }
    dictSet(d, OBJ_VAL(sparseKeyStr("shape")), OBJ_VAL(shapeList));
    pop(); // shapeList
    pop(); // d

    return OBJ_VAL(d);
}

Value torchSparseCsrTensorNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1]) || !IS_TENSOR(args[2])) {
        runtimeError("torch.sparse_csr_tensor(crow_indices, col_indices, values, [size]) requires 3 tensors.");
        return NONE_VAL;
    }
    ObjTensor* crow = AS_TENSOR(args[0]);
    ObjTensor* col = AS_TENSOR(args[1]);
    ObjTensor* values = AS_TENSOR(args[2]);

    int64_t numRows = crow->totalElements - 1;
    if (numRows < 0) numRows = 0;
    int64_t nnz = values->totalElements;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(sparseKeyStr("type")), OBJ_VAL(sparseKeyStr("SparseCSR")));
    dictSet(d, OBJ_VAL(sparseKeyStr("crow_indices")), OBJ_VAL(crow));
    dictSet(d, OBJ_VAL(sparseKeyStr("col_indices")), OBJ_VAL(col));
    dictSet(d, OBJ_VAL(sparseKeyStr("values")), OBJ_VAL(values));
    dictSet(d, OBJ_VAL(sparseKeyStr("nnz")), INT_VAL(nnz));
    dictSet(d, OBJ_VAL(sparseKeyStr("is_sparse")), BOOL_VAL(true));

    ObjList* shapeList = newList();
    push(OBJ_VAL(shapeList));
    if (argCount >= 4 && IS_LIST(args[3])) {
        ObjList* l = AS_LIST(args[3]);
        for (int i = 0; i < l->items.count; i++) listAppend(shapeList, l->items.values[i]);
    } else {
        int64_t maxCol = 0;
        for (int64_t i = 0; i < nnz; i++) {
            if ((int64_t)col->data[i] > maxCol) maxCol = (int64_t)col->data[i];
        }
        listAppend(shapeList, INT_VAL(numRows));
        listAppend(shapeList, INT_VAL(maxCol + 1));
    }
    dictSet(d, OBJ_VAL(sparseKeyStr("shape")), OBJ_VAL(shapeList));
    pop();
    pop();

    return OBJ_VAL(d);
}

Value torchSparseToDenseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("to_dense() requires a sparse tensor dictionary.");
        return NONE_VAL;
    }
    ObjDict* d = AS_DICT(args[0]);
    Value typeVal;
    if (!dictGetByCString(d, "type", &typeVal) || !IS_STRING(typeVal)) {
        runtimeError("Invalid sparse tensor representation.");
        return NONE_VAL;
    }
    const char* typeName = AS_CSTRING(typeVal);
    Value shapeVal;
    if (!dictGetByCString(d, "shape", &shapeVal) || !IS_LIST(shapeVal)) return NONE_VAL;
    ObjList* sList = AS_LIST(shapeVal);
    int64_t M = sList->items.count >= 1 ? (int64_t)AS_NUMBER(sList->items.values[0]) : 1;
    int64_t N = sList->items.count >= 2 ? (int64_t)AS_NUMBER(sList->items.values[1]) : 1;

    int64_t outShape[] = {M, N};
    ObjTensor* out = newTensor(2, outShape);

    if (strcmp(typeName, "SparseCOO") == 0) {
        Value idxVal, valVal;
        if (dictGetByCString(d, "indices", &idxVal) && IS_TENSOR(idxVal) &&
            dictGetByCString(d, "values", &valVal) && IS_TENSOR(valVal)) {
            ObjTensor* idxT = AS_TENSOR(idxVal);
            ObjTensor* valT = AS_TENSOR(valVal);
            int64_t nnz = valT->totalElements;
            for (int64_t i = 0; i < nnz; i++) {
                int64_t r = (int64_t)idxT->data[i];
                int64_t c = (int64_t)idxT->data[nnz + i];
                if (r >= 0 && r < M && c >= 0 && c < N) {
                    out->data[r * N + c] = valT->data[i];
                }
            }
        }
    } else if (strcmp(typeName, "SparseCSR") == 0) {
        Value crowVal, colVal, valVal;
        if (dictGetByCString(d, "crow_indices", &crowVal) && IS_TENSOR(crowVal) &&
            dictGetByCString(d, "col_indices", &colVal) && IS_TENSOR(colVal) &&
            dictGetByCString(d, "values", &valVal) && IS_TENSOR(valVal)) {
            ObjTensor* crowT = AS_TENSOR(crowVal);
            ObjTensor* colT = AS_TENSOR(colVal);
            ObjTensor* valT = AS_TENSOR(valVal);
            for (int64_t r = 0; r < M && r + 1 < crowT->totalElements; r++) {
                int64_t start = (int64_t)crowT->data[r];
                int64_t end = (int64_t)crowT->data[r + 1];
                for (int64_t k = start; k < end && k < valT->totalElements; k++) {
                    int64_t c = (int64_t)colT->data[k];
                    if (c >= 0 && c < N) {
                        out->data[r * N + c] = valT->data[k];
                    }
                }
            }
        }
    }
    return OBJ_VAL(out);
}

Value torchSparseMmNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("torch.sparse.mm(sparse_mat, dense_mat) requires 2 arguments.");
        return NONE_VAL;
    }
    if (!IS_DICT(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.sparse.mm requires a sparse matrix dict and a dense tensor.");
        return NONE_VAL;
    }
    ObjDict* sDict = AS_DICT(args[0]);
    ObjTensor* dense = AS_TENSOR(args[1]);
    if (dense->ndim != 2) {
        runtimeError("dense matrix in torch.sparse.mm must be 2D.");
        return NONE_VAL;
    }
    Value shapeVal;
    if (!dictGetByCString(sDict, "shape", &shapeVal) || !IS_LIST(shapeVal)) return NONE_VAL;
    ObjList* sList = AS_LIST(shapeVal);
    int64_t M = sList->items.count >= 1 ? (int64_t)AS_NUMBER(sList->items.values[0]) : 1;
    int64_t K = sList->items.count >= 2 ? (int64_t)AS_NUMBER(sList->items.values[1]) : 1;

    if (dense->shape[0] != K) {
        runtimeError("Shape mismatch in torch.sparse.mm: sparse [M, K] x dense [K, P].");
        return NONE_VAL;
    }
    int64_t P = dense->shape[1];
    int64_t outShape[] = {M, P};
    ObjTensor* out = newTensor(2, outShape);

    Value typeVal;
    const char* typeName = (dictGetByCString(sDict, "type", &typeVal) && IS_STRING(typeVal)) ? AS_CSTRING(typeVal) : "";

    if (strcmp(typeName, "SparseCOO") == 0) {
        Value idxVal, valVal;
        if (dictGetByCString(sDict, "indices", &idxVal) && IS_TENSOR(idxVal) &&
            dictGetByCString(sDict, "values", &valVal) && IS_TENSOR(valVal)) {
            ObjTensor* idxT = AS_TENSOR(idxVal);
            ObjTensor* valT = AS_TENSOR(valVal);
            int64_t nnz = valT->totalElements;
            for (int64_t i = 0; i < nnz; i++) {
                int64_t r = (int64_t)idxT->data[i];
                int64_t c = (int64_t)idxT->data[nnz + i];
                double v = valT->data[i];
                if (r >= 0 && r < M && c >= 0 && c < K) {
                    for (int64_t j = 0; j < P; j++) {
                        out->data[r * P + j] += v * dense->data[c * P + j];
                    }
                }
            }
        }
    } else if (strcmp(typeName, "SparseCSR") == 0) {
        Value crowVal, colVal, valVal;
        if (dictGetByCString(sDict, "crow_indices", &crowVal) && IS_TENSOR(crowVal) &&
            dictGetByCString(sDict, "col_indices", &colVal) && IS_TENSOR(colVal) &&
            dictGetByCString(sDict, "values", &valVal) && IS_TENSOR(valVal)) {
            ObjTensor* crowT = AS_TENSOR(crowVal);
            ObjTensor* colT = AS_TENSOR(colVal);
            ObjTensor* valT = AS_TENSOR(valVal);
            for (int64_t r = 0; r < M && r + 1 < crowT->totalElements; r++) {
                int64_t start = (int64_t)crowT->data[r];
                int64_t end = (int64_t)crowT->data[r + 1];
                for (int64_t k = start; k < end && k < valT->totalElements; k++) {
                    int64_t c = (int64_t)colT->data[k];
                    double v = valT->data[k];
                    if (c >= 0 && c < K) {
                        for (int64_t j = 0; j < P; j++) {
                            out->data[r * P + j] += v * dense->data[c * P + j];
                        }
                    }
                }
            }
        }
    }
    return OBJ_VAL(out);
}

// ============================================================================
// LLM Advanced Sampling, Penalties & Constrained Decoding (torch.generation)
// ============================================================================

Value torchGenerationApplyPenaltiesNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_LIST(args[1])) {
        runtimeError("torch.generation.apply_penalties(logits, context_tokens, [rep_penalty=1.0, presence=0.0, freq=0.0, dry=0.0, dry_base=1.75, dry_allowed=2])");
        return NONE_VAL;
    }
    ObjTensor* src = AS_TENSOR(args[0]);
    ObjList* ctx = AS_LIST(args[1]);

    double rep_penalty = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1.0;
    double presence_penalty = (argCount >= 4 && IS_NUMBER(args[3])) ? AS_NUMBER(args[3]) : 0.0;
    double frequency_penalty = (argCount >= 5 && IS_NUMBER(args[4])) ? AS_NUMBER(args[4]) : 0.0;
    double dry_penalty = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 0.0;
    double dry_base = (argCount >= 7 && IS_NUMBER(args[6])) ? AS_NUMBER(args[6]) : 1.75;
    int64_t dry_allowed = (argCount >= 8 && IS_NUMBER(args[7])) ? (int64_t)AS_NUMBER(args[7]) : 2;

    ObjTensor* out = tensorClone(src);
    int64_t vocab_size = out->totalElements;

    // Token frequency count
    int64_t n_ctx = ctx->items.count;
    if (n_ctx > 0) {
        int64_t* counts = (int64_t*)calloc(vocab_size > 0 ? vocab_size : 1, sizeof(int64_t));
        for (int i = 0; i < n_ctx; i++) {
            if (IS_NUMBER(ctx->items.values[i])) {
                int64_t tok = (int64_t)AS_NUMBER(ctx->items.values[i]);
                if (tok >= 0 && tok < vocab_size) counts[tok]++;
            }
        }

        // Apply repetition, presence, frequency penalties
        for (int64_t tok = 0; tok < vocab_size; tok++) {
            if (counts[tok] > 0) {
                if (rep_penalty != 1.0) {
                    if (out->data[tok] > 0.0) out->data[tok] /= rep_penalty;
                    else out->data[tok] *= rep_penalty;
                }
                if (presence_penalty != 0.0) {
                    out->data[tok] -= presence_penalty;
                }
                if (frequency_penalty != 0.0) {
                    out->data[tok] -= frequency_penalty * (double)counts[tok];
                }
            }
        }

        // DRY (Don't Repeat Yourself) n-gram pattern penalty
        if (dry_penalty > 0.0 && n_ctx > dry_allowed) {
            int64_t* tokens = (int64_t*)malloc(sizeof(int64_t) * n_ctx);
            for (int i = 0; i < n_ctx; i++) tokens[i] = (int64_t)AS_NUMBER(ctx->items.values[i]);

            for (int64_t i = 0; i < n_ctx - 1; i++) {
                int64_t match_len = 0;
                while (match_len <= i && match_len < n_ctx - 1 &&
                       tokens[i - match_len] == tokens[n_ctx - 1 - match_len]) {
                    match_len++;
                }
                if (match_len >= dry_allowed) {
                    int64_t next_tok = tokens[i + 1];
                    if (next_tok >= 0 && next_tok < vocab_size) {
                        double penalty = dry_penalty * pow(dry_base, (double)(match_len - dry_allowed));
                        out->data[next_tok] -= penalty;
                    }
                }
            }
            free(tokens);
        }
        free(counts);
    }

    return OBJ_VAL(out);
}

Value torchGenerationConstrainedLogitsProcessorNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("torch.generation.ConstrainedLogitsProcessor(allowed_tokens_list) requires list of allowed token IDs.");
        return NONE_VAL;
    }
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("ConstrainedLogitsProcessor", 26)));
    dictSet(d, OBJ_VAL(copyString("allowed_tokens", 14)), args[0]);
    pop();
    return OBJ_VAL(d);
}

Value torchGenerationStreamingLLMNative(int argCount, Value* args) {
    int64_t sink_size = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 4;
    int64_t window_size = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 512;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("StreamingLLM", 12)));
    dictSet(d, OBJ_VAL(copyString("sink_size", 9)), INT_VAL(sink_size));
    dictSet(d, OBJ_VAL(copyString("window_size", 11)), INT_VAL(window_size));
    dictSet(d, OBJ_VAL(copyString("total_tokens", 12)), INT_VAL(0));
    pop();
    return OBJ_VAL(d);
}

Value torchGenerationMedusaHeadNative(int argCount, Value* args) {
    int64_t hiddenSize = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 256;
    int64_t numHeads = (argCount >= 2 && IS_NUMBER(args[1])) ? (int64_t)AS_NUMBER(args[1]) : 4;
    int64_t numCandidates = (argCount >= 3 && IS_NUMBER(args[2])) ? (int64_t)AS_NUMBER(args[2]) : 16;
    if (hiddenSize <= 0) hiddenSize = 256;
    if (numHeads <= 0) numHeads = 4;
    if (numCandidates <= 0) numCandidates = 16;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("MedusaHead", 10)));
    dictSet(d, OBJ_VAL(copyString("hidden_size", 11)), INT_VAL(hiddenSize));
    dictSet(d, OBJ_VAL(copyString("num_heads", 9)), INT_VAL(numHeads));
    dictSet(d, OBJ_VAL(copyString("num_candidates", 14)), INT_VAL(numCandidates));

    ObjList* heads = newList();
    push(OBJ_VAL(heads));
    for (int64_t i = 0; i < numHeads; i++) {
        int64_t wShape[] = {hiddenSize, hiddenSize};
        ObjTensor* w = tensorRandn(2, wShape);
        listAppend(heads, OBJ_VAL(w));
    }
    dictSet(d, OBJ_VAL(copyString("heads", 5)), OBJ_VAL(heads));
    pop(); // heads
    pop(); // d
    return OBJ_VAL(d);
}

Value torchGenerationGrammarConstraintNative(int argCount, Value* args) {
    const char* schema = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "json";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GrammarConstraint", 17)));
    dictSet(d, OBJ_VAL(copyString("schema", 6)), OBJ_VAL(copyString(schema, (int)strlen(schema))));
    dictSet(d, OBJ_VAL(copyString("state", 5)), INT_VAL(0));
    dictSet(d, OBJ_VAL(copyString("is_terminated", 13)), BOOL_VAL(false));
    pop();
    return OBJ_VAL(d);
}

// ============================================================================
// AI Alignment, DPO, KTO & RL Advantage Estimation (torch.rl & nn)
// ============================================================================

Value torchRlGaeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("torch.rl.gae(rewards, values, [dones=None, gamma=0.99, lambda=0.95]) requires at least rewards and values tensors.");
        return NONE_VAL;
    }
    ObjTensor* rewards = AS_TENSOR(args[0]);
    ObjTensor* values = AS_TENSOR(args[1]);
    ObjTensor* dones = NULL;
    int nextArg = 2;
    if (argCount >= 3 && IS_TENSOR(args[2])) {
        dones = AS_TENSOR(args[2]);
        nextArg = 3;
    }

    double gamma = (argCount > nextArg && IS_NUMBER(args[nextArg])) ? AS_NUMBER(args[nextArg]) : 0.99;
    double lambda_ = (argCount > nextArg + 1 && IS_NUMBER(args[nextArg + 1])) ? AS_NUMBER(args[nextArg + 1]) : 0.95;

    int64_t T = rewards->totalElements;
    int64_t shape[] = {T};
    ObjTensor* advantages = newTensor(1, shape);
    ObjTensor* returns = newTensor(1, shape);

    double gae = 0.0;
    for (int64_t t = T - 1; t >= 0; t--) {
        double next_value = (t + 1 < values->totalElements) ? values->data[t + 1] : 0.0;
        double done = (dones && t < dones->totalElements) ? dones->data[t] : 0.0;
        double delta = rewards->data[t] + gamma * next_value * (1.0 - done) - values->data[t];
        gae = delta + gamma * lambda_ * (1.0 - done) * gae;
        advantages->data[t] = gae;
        returns->data[t] = gae + values->data[t];
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("advantages", 10)), OBJ_VAL(advantages));
    dictSet(res, OBJ_VAL(copyString("returns", 7)), OBJ_VAL(returns));
    pop();
    return OBJ_VAL(res);
}

Value nnDPOLossNative(int argCount, Value* args) {
    double beta = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.1;
    double label_smoothing = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("DPOLoss", 7)));
    dictSet(d, OBJ_VAL(copyString("beta", 4)), FLOAT_VAL(beta));
    dictSet(d, OBJ_VAL(copyString("label_smoothing", 15)), FLOAT_VAL(label_smoothing));
    pop();
    return OBJ_VAL(d);
}

Value nnKTOLossNative(int argCount, Value* args) {
    double beta = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.1;
    double des_w = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    double undes_w = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 1.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("KTOLoss", 7)));
    dictSet(d, OBJ_VAL(copyString("beta", 4)), FLOAT_VAL(beta));
    dictSet(d, OBJ_VAL(copyString("desirable_weight", 16)), FLOAT_VAL(des_w));
    dictSet(d, OBJ_VAL(copyString("undesirable_weight", 18)), FLOAT_VAL(undes_w));
    pop();
    return OBJ_VAL(d);
}

void registerTorchTensorOpsModule(ObjModule* torchMod) {
    defineNativeInTable(&torchMod->globals, "triu", torchTriuNative, -1);
    defineNativeInTable(&torchMod->globals, "tril", torchTrilNative, -1);
    defineNativeInTable(&torchMod->globals, "masked_fill", torchMaskedFillNative, 3);
    defineNativeInTable(&torchMod->globals, "permute", torchPermuteNative, -1);
    defineNativeInTable(&torchMod->globals, "gather", torchGatherNative, 3);

    // Comparisons & Boolean Inspection
    defineNativeInTable(&torchMod->globals, "eq", torchEqNative, 2);
    defineNativeInTable(&torchMod->globals, "ne", torchNeNative, 2);
    defineNativeInTable(&torchMod->globals, "gt", torchGtNative, 2);
    defineNativeInTable(&torchMod->globals, "ge", torchGeNative, 2);
    defineNativeInTable(&torchMod->globals, "lt", torchLtNative, 2);
    defineNativeInTable(&torchMod->globals, "le", torchLeNative, 2);
    defineNativeInTable(&torchMod->globals, "all", torchAllNative, 1);
    defineNativeInTable(&torchMod->globals, "any", torchAnyNative, 1);
    defineNativeInTable(&torchMod->globals, "allclose", torchAllCloseNative, -1);
    defineNativeInTable(&torchMod->globals, "isnan", torchIsNanNative, 1);
    defineNativeInTable(&torchMod->globals, "isinf", torchIsInfNative, 1);
    defineNativeInTable(&torchMod->globals, "isfinite", torchIsFiniteNative, 1);

    // Tensor Manipulation, Indexing & Slicing
    defineNativeInTable(&torchMod->globals, "repeat", torchRepeatNative, -1);
    defineNativeInTable(&torchMod->globals, "tile", torchTileNative, -1);
    defineNativeInTable(&torchMod->globals, "expand", torchExpandNative, -1);
    defineNativeInTable(&torchMod->globals, "roll", torchRollNative, -1);
    defineNativeInTable(&torchMod->globals, "flip", torchFlipNative, 2);
    defineNativeInTable(&torchMod->globals, "index_select", torchIndexSelectNative, 3);
    defineNativeInTable(&torchMod->globals, "scatter", torchScatterNative, 4);
    defineNativeInTable(&torchMod->globals, "diag", torchDiagNative, -1);
    defineNativeInTable(&torchMod->globals, "diagonal", torchDiagonalNative, -1);
    defineNativeInTable(&torchMod->globals, "trace", torchTraceNative, 1);
    defineNativeInTable(&torchMod->globals, "nonzero", torchNonzeroNative, 1);
    defineNativeInTable(&torchMod->globals, "sort", torchSortNative, -1);
    defineNativeInTable(&torchMod->globals, "argsort", torchArgsortNative, -1);
    defineNativeInTable(&torchMod->globals, "narrow", torchNarrowNative, 4);
    defineNativeInTable(&torchMod->globals, "unbind", torchUnbindNative, -1);

    // Tensor Wrangling, Joining & Splitting
    defineNativeInTable(&torchMod->globals, "where", torchWhereNative, 3);
    defineNativeInTable(&torchMod->globals, "stack", torchStackNative, -1);
    defineNativeInTable(&torchMod->globals, "cat", torchCatNative, -1);
    defineNativeInTable(&torchMod->globals, "concat", torchCatNative, -1);
    defineNativeInTable(&torchMod->globals, "split", torchSplitNative, -1);
    defineNativeInTable(&torchMod->globals, "chunk", torchChunkNative, -1);
    defineNativeInTable(&torchMod->globals, "unique", torchUniqueNative, -1);
    defineNativeInTable(&torchMod->globals, "bincount", torchBincountNative, -1);
    defineNativeInTable(&torchMod->globals, "erf", torchErfNative, 1);
    defineNativeInTable(&torchMod->globals, "cumprod", torchCumprodNative, -1);

    // Linear Algebra & Products
    defineNativeInTable(&torchMod->globals, "outer", torchOuterNative, 2);
    defineNativeInTable(&torchMod->globals, "inner", torchInnerNative, 2);
    defineNativeInTable(&torchMod->globals, "kron", torchKronNative, 2);
    defineNativeInTable(&torchMod->globals, "cdist", torchCdistNative, -1);

    // Submodule: torch.linalg
    ObjModule* linalgMod = getOrCreateModule("torch.linalg");
    defineNativeInTable(&linalgMod->globals, "norm", torchLinalgNormNative, -1);
    defineNativeInTable(&linalgMod->globals, "inv", torchLinalgInvNative, 1);
    defineNativeInTable(&linalgMod->globals, "det", torchLinalgDetNative, 1);
    defineNativeInTable(&linalgMod->globals, "cross", torchLinalgCrossNative, 2);
    defineNativeInTable(&linalgMod->globals, "matrix_power", torchLinalgMatrixPowerNative, 2);
    defineNativeInTable(&linalgMod->globals, "qr", torchLinalgQrNative, 1);
    defineNativeInTable(&linalgMod->globals, "cholesky", torchLinalgCholeskyNative, 1);
    defineNativeInTable(&linalgMod->globals, "svd", torchLinalgSvdNative, 1);
    defineNativeInTable(&linalgMod->globals, "pinv", torchLinalgPinvNative, -1);
    tableSet(&torchMod->globals, copyString("linalg", 6), OBJ_VAL(linalgMod));

    // Submodule: torch.fft
    ObjModule* fftMod = getOrCreateModule("torch.fft");
    defineNativeInTable(&fftMod->globals, "fft", torchFftFftNative, -1);
    defineNativeInTable(&fftMod->globals, "ifft", torchFftIfftNative, -1);
    defineNativeInTable(&fftMod->globals, "rfft", torchFftRfftNative, -1);
    defineNativeInTable(&fftMod->globals, "irfft", torchFftIrfftNative, -1);
    tableSet(&torchMod->globals, copyString("fft", 3), OBJ_VAL(fftMod));

    // Audio & STFT in torch
    defineNativeInTable(&torchMod->globals, "stft", torchStftNative, -1);
    defineNativeInTable(&torchMod->globals, "istft", torchIstftNative, -1);

    // Submodule: torch.sparse
    ObjModule* sparseMod = getOrCreateModule("torch.sparse");
    defineNativeInTable(&sparseMod->globals, "mm", torchSparseMmNative, 2);
    defineNativeInTable(&sparseMod->globals, "to_dense", torchSparseToDenseNative, 1);
    defineNativeInTable(&torchMod->globals, "sparse_coo_tensor", torchSparseCooTensorNative, -1);
    defineNativeInTable(&torchMod->globals, "sparse_csr_tensor", torchSparseCsrTensorNative, -1);
    tableSet(&torchMod->globals, copyString("sparse", 6), OBJ_VAL(sparseMod));

    // Module: torchaudio & torchaudio.transforms
    ObjModule* torchaudioMod = getOrCreateModule("torchaudio");
    ObjModule* torchaudioTransformsMod = getOrCreateModule("torchaudio.transforms");
    defineNativeInTable(&torchaudioTransformsMod->globals, "MelSpectrogram", torchMelSpectrogramNative, -1);
    tableSet(&torchaudioMod->globals, copyString("transforms", 10), OBJ_VAL(torchaudioTransformsMod));
    defineNativeInTable(&torchMod->globals, "mel_spectrogram", torchMelSpectrogramNative, -1);

    // Submodule: torch.generation additions
    ObjModule* genMod = getOrCreateModule("torch.generation");
    defineNativeInTable(&genMod->globals, "apply_penalties", torchGenerationApplyPenaltiesNative, -1);
    defineNativeInTable(&genMod->globals, "ConstrainedLogitsProcessor", torchGenerationConstrainedLogitsProcessorNative, -1);
    defineNativeInTable(&genMod->globals, "StreamingLLM", torchGenerationStreamingLLMNative, -1);
    defineNativeInTable(&genMod->globals, "MedusaHead", torchGenerationMedusaHeadNative, -1);
    defineNativeInTable(&genMod->globals, "GrammarConstraint", torchGenerationGrammarConstraintNative, -1);
    tableSet(&torchMod->globals, copyString("generation", 10), OBJ_VAL(genMod));
    defineNativeInTable(&torchMod->globals, "medusa_head", torchGenerationMedusaHeadNative, -1);
    defineNativeInTable(&torchMod->globals, "grammar_constraint", torchGenerationGrammarConstraintNative, -1);

    // Submodule: torch.rl
    ObjModule* rlMod = getOrCreateModule("torch.rl");
    defineNativeInTable(&rlMod->globals, "gae", torchRlGaeNative, -1);
    tableSet(&torchMod->globals, copyString("rl", 2), OBJ_VAL(rlMod));

    // Alignment Losses in torch.nn and nn
    ObjModule* nnMod = getOrCreateModule("torch.nn");
    defineNativeInTable(&nnMod->globals, "DPOLoss", nnDPOLossNative, -1);
    defineNativeInTable(&nnMod->globals, "KTOLoss", nnKTOLossNative, -1);
    ObjModule* stdNnMod = getOrCreateModule("nn");
    defineNativeInTable(&stdNnMod->globals, "DPOLoss", nnDPOLossNative, -1);
    defineNativeInTable(&stdNnMod->globals, "KTOLoss", nnKTOLossNative, -1);
}

