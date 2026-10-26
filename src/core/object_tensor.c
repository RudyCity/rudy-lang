#include "rudy/core/object.h"
#include "rudy/runtime/gpu.h"
#include "rudy/runtime/simd_vector.h"
#include "rudy/ai/ai_device.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ObjTensor* newTensor(int ndim, const int64_t* shape) {
    ObjTensor* tensor = ALLOCATE_OBJ(ObjTensor, OBJ_TENSOR);
    tensor->ndim = ndim;
    tensor->shape = NULL;
    tensor->strides = NULL;
    tensor->data = NULL;
    tensor->totalElements = 0;
    tensor->onGpu = false;
    tensor->gpuPointer = NULL;
    tensor->gpuDevice = NULL;
    tensor->requiresGrad = false;
    tensor->grad = NULL;
    tensor->op = AUTOGRAD_NONE;
    tensor->prev1 = NULL;
    tensor->prev2 = NULL;
    tensor->prev3 = NULL;
    tensor->scalarParam = 0.0;
    tensor->intParam1 = 0;
    tensor->intParam2 = 0;
    tensor->intParam3 = 0;

    push(OBJ_VAL(tensor));

    tensor->shape = ALLOCATE(int64_t, ndim);
    tensor->strides = ALLOCATE(int64_t, ndim);

    int64_t total = 1;
    for (int i = 0; i < ndim; i++) {
        tensor->shape[i] = shape[i];
        total *= shape[i];
    }
    tensor->totalElements = total;

    // Row-major strides
    int64_t stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        tensor->strides[i] = stride;
        stride *= shape[i];
    }

    tensor->data = ALLOCATE(double, total > 0 ? total : 1);
    for (int64_t i = 0; i < total; i++) tensor->data[i] = 0.0;

    pop();
    return tensor;
}

ObjTensor* newQuantizedTensor(int ndim, const int64_t* shape, uint32_t quantFlags, float scale, void* rawBytes, int ownData) {
    ObjTensor* tensor = ALLOCATE_OBJ(ObjTensor, OBJ_TENSOR);
    tensor->ndim = ndim;
    tensor->shape = NULL;
    tensor->strides = NULL;
    tensor->data = NULL; // Zero FP64 allocation!
    tensor->totalElements = 0;
    tensor->onGpu = false;
    tensor->gpuPointer = rawBytes; // Points to compact quantized buffer
    tensor->gpuDevice = NULL; // No CUDA device copy yet
    tensor->requiresGrad = false;
    tensor->grad = NULL;
    tensor->op = AUTOGRAD_NONE;
    tensor->prev1 = NULL;
    tensor->prev2 = NULL;
    tensor->prev3 = NULL;
    tensor->scalarParam = (double)scale;
    tensor->intParam1 = (int)quantFlags;
    tensor->intParam2 = ownData;
    tensor->intParam3 = 0;

    push(OBJ_VAL(tensor));

    tensor->shape = ALLOCATE(int64_t, ndim);
    tensor->strides = ALLOCATE(int64_t, ndim);

    int64_t total = 1;
    for (int i = 0; i < ndim; i++) {
        tensor->shape[i] = shape[i];
        total *= shape[i];
    }
    tensor->totalElements = total;

    // Row-major strides
    int64_t stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        tensor->strides[i] = stride;
        stride *= shape[i];
    }

    pop();
    return tensor;
}

ObjTensor* tensorZeros(int ndim, const int64_t* shape) {
    return newTensor(ndim, shape);
}

ObjTensor* tensorZerosGpu(int ndim, const int64_t* shape) {
    ObjTensor* tensor = ALLOCATE_OBJ(ObjTensor, OBJ_TENSOR);
    tensor->ndim = ndim;
    tensor->shape = NULL;
    tensor->strides = NULL;
    tensor->data = NULL; // Zero FP64 host allocation!
    tensor->totalElements = 0;
    tensor->onGpu = true;
    tensor->gpuPointer = NULL;
    tensor->gpuDevice = NULL;
    tensor->requiresGrad = false;
    tensor->grad = NULL;
    tensor->op = AUTOGRAD_NONE;
    tensor->prev1 = NULL;
    tensor->prev2 = NULL;
    tensor->prev3 = NULL;
    tensor->scalarParam = 0.0;
    tensor->intParam1 = 0;
    tensor->intParam2 = 0;
    tensor->intParam3 = 1; // On-device tensor

    push(OBJ_VAL(tensor));
    tensor->shape = ALLOCATE(int64_t, ndim);
    tensor->strides = ALLOCATE(int64_t, ndim);

    int64_t total = 1;
    for (int i = 0; i < ndim; i++) {
        tensor->shape[i] = shape[i];
        total *= shape[i];
    }
    tensor->totalElements = total;

    int64_t stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        tensor->strides[i] = stride;
        stride *= shape[i];
    }

    size_t bytes = (size_t)total * sizeof(double);
    if (bytes == 0) bytes = sizeof(double);
    if (cudaAutogradIsAvailable()) {
        tensor->gpuPointer = cudaAutogradAlloc(bytes);
        if (tensor->gpuPointer != NULL) {
            cudaAutogradMemset(tensor->gpuPointer, 0, bytes);
        }
    }

    pop();
    return tensor;
}

ObjTensor* tensorOnes(int ndim, const int64_t* shape) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) t->data[i] = 1.0;
    return t;
}

ObjTensor* tensorRandn(int ndim, const int64_t* shape) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        // Standard normal approximation using Box-Muller
        double u1 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
        double u2 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
        t->data[i] = sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
    }
    return t;
}

ObjTensor* tensorFromList(ObjList* list) {
    if (list->items.count == 0) {
        int64_t shape[] = {0};
        return newTensor(1, shape);
    }

    // Check if 2D list
    if (IS_LIST(list->items.values[0])) {
        int rows = list->items.count;
        ObjList* firstRow = AS_LIST(list->items.values[0]);
        int cols = firstRow->items.count;

        int64_t shape[] = {rows, cols};
        ObjTensor* t = newTensor(2, shape);

        for (int r = 0; r < rows; r++) {
            if (!IS_LIST(list->items.values[r])) continue;
            ObjList* row = AS_LIST(list->items.values[r]);
            for (int c = 0; c < cols && c < row->items.count; c++) {
                t->data[r * cols + c] = AS_NUMBER(row->items.values[c]);
            }
        }
        return t;
    } else {
        int64_t shape[] = {list->items.count};
        ObjTensor* t = newTensor(1, shape);
        for (int i = 0; i < list->items.count; i++) {
            t->data[i] = AS_NUMBER(list->items.values[i]);
        }
        return t;
    }
}

// Matrix multiplication (Accelerated Tile GEMM via GPU Compute Engine)
ObjTensor* tensorMatmul(ObjTensor* a, ObjTensor* b) {
    if (a->ndim != 2 || b->ndim != 2) {
        runtimeError("Matrix multiplication requires 2D tensors (got %dD and %dD).", a->ndim, b->ndim);
        return NULL;
    }

    int64_t M = a->shape[0];
    int64_t K = a->shape[1];
    int64_t K2 = b->shape[0];
    int64_t N = b->shape[1];

    if (K != K2) {
        runtimeError("Tensor shape mismatch for matmul: (%lld, %lld) @ (%lld, %lld).",
                     (long long)M, (long long)K, (long long)K2, (long long)N);
        return NULL;
    }

    int64_t outShape[] = {M, N};
    ObjTensor* out = newTensor(2, outShape);
    push(OBJ_VAL(out));

    // Direct in-VRAM CUDA GEMM acceleration if operands are on GPU or large matrix
    cudaAutogradResidentPin2(a, b); /* P2-2c residency pin */
    if (cudaAutogradIsAvailable() && (a->onGpu || b->onGpu || ((int64_t)M * K * N >= 131072))) {
        if (cudaLinearForward(a, b, NULL, out)) {
            pop();
            return out;
        }
    }

    // Fallback: Offload to parallel compute kernel / multi-threaded CPU
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    gpuMatMul(aData, bData, out->data, M, K, N);

    // If inputs were on GPU, keep result on GPU
    if (a->onGpu || b->onGpu) {
        tensorToGpu(out);
    }

    pop();
    return out;
}

ObjTensor* tensorAdd(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for addition.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    gpuVectorOp(GPU_OP_ADD, aData, bData, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorSubtract(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for subtraction.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    gpuVectorOp(GPU_OP_SUB, aData, bData, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorMultiply(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for element-wise multiplication.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    gpuVectorOp(GPU_OP_MUL, aData, bData, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorDivide(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for element-wise division.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    for (int64_t i = 0; i < b->totalElements; i++) {
        if (bData[i] == 0.0) {
            runtimeError("Tensor division by zero.");
            return NULL;
        }
    }
    gpuVectorOp(GPU_OP_DIV, aData, bData, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorTranspose(ObjTensor* a) {
    if (a->ndim != 2) {
        runtimeError("Transpose is currently supported for 2D tensors.");
        return NULL;
    }
    int64_t rows = a->shape[0];
    int64_t cols = a->shape[1];
    int64_t newShape[] = {cols, rows};
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensor */
    ObjTensor* out = newTensor(2, newShape);
    gcProtectTemp(OBJ_VAL(out));

    if (a->onGpu && cudaAutogradIsAvailable()) {
        if (cudaTranspose(a, out)) {
            out->onGpu = true;
            if (a->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_TRANSPOSE;
                out->prev1 = a;
                out->onGpu = true;
            }
            gcPopTemps(2);
            return out;
        }
    }

    const double* aData = tensorGetDataOrDequant(a);
    simdMatrixTranspose(aData, out->data, (size_t)rows, (size_t)cols);
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_TRANSPOSE;
        out->prev1 = a;
    }
    if (a->onGpu) tensorToGpu(out);
    gcPopTemps(2);
    return out;
}

ObjTensor* tensorToGpu(ObjTensor* t) {
    if (t == NULL) return NULL;
    // Quantized RMDL weights (data == NULL, raw bits in gpuPointer) are
    // managed exclusively by rmdlTensorUploadToGpu() with a gpuDevice copy.
    // The FP64 path below must never touch them.
    if (t->data == NULL && t->intParam1 != 0) return t;
    if (t->onGpu && t->gpuPointer != NULL) return t; // Already on GPU

    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (bytes == 0) bytes = sizeof(double);

    const double* srcData = t->data;
    void* oldRaw = NULL;
    if (srcData == NULL) {
        if (t->gpuPointer != NULL && t->intParam3 == 0) {
            oldRaw = t->gpuPointer;
        }
        srcData = tensorGetDataOrDequant(t);
    }
    if (srcData == NULL) return t;

    if (cudaAutogradIsAvailable()) {
        if (t->gpuPointer != NULL && (t->intParam3 == 1 || t->intParam3 == 2)) {
            if (t->intParam3 == 1) cudaAutogradFree(t->gpuPointer);
            else gpuFree(t->gpuPointer);
            t->gpuPointer = NULL;
        }
        t->gpuPointer = cudaAutogradAlloc(bytes);
        if (t->gpuPointer != NULL) {
            cudaAutogradMemcpyH2D(t->gpuPointer, srcData, bytes);
            t->onGpu = true;
            t->intParam3 = 1;
            t->intParam1 = 0;
            if (oldRaw != NULL && t->intParam2 == 1) {
                free(oldRaw);
            }
            // FREE host buffer — data now lives exclusively on VRAM, halves RAM usage
            if (t->data != NULL) {
                FREE_ARRAY(double, t->data, t->totalElements > 0 ? t->totalElements : 1);
                t->data = NULL;
            }
            return t;
        }
    }

    // Host fallback buffer if CUDA runtime unavailable
    if (t->gpuPointer == NULL || t->intParam3 == 0) {
        t->gpuPointer = gpuAlloc(bytes);
        if (t->gpuPointer != NULL) {
            gpuCopyToDevice(t->gpuPointer, srcData, bytes);
            t->onGpu = true;
            t->intParam3 = 2;
            t->intParam1 = 0;
            if (oldRaw != NULL && t->intParam2 == 1) {
                free(oldRaw);
            }
            aiDeviceTrackCudaAlloc(bytes);
        }
    } else {
        t->onGpu = true;
    }
    return t;
}

ObjTensor* tensorToCpu(ObjTensor* t) {
    if (t == NULL) return NULL;
    // Release the RMDL CUDA device copy; the host quantized buffer stays.
    if (t->gpuDevice != NULL) {
        rmdlCudaFreeWeights(t->gpuDevice);
        t->gpuDevice = NULL;
    }
    if (!t->onGpu) return t; // Already on CPU

    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (t->gpuPointer != NULL && bytes > 0) {
        if (t->intParam3 == 1) {
            // Re-allocate host buffer if it was freed when tensor moved to GPU
            if (t->data == NULL && t->totalElements > 0) {
                t->data = ALLOCATE(double, t->totalElements);
            }
            cudaAutogradMemcpyD2H(t->data, t->gpuPointer, bytes);
            cudaAutogradFree(t->gpuPointer);
            t->gpuPointer = NULL;
            aiDeviceTrackCudaFree(bytes);
        } else {
            if (t->data == NULL && t->totalElements > 0) {
                t->data = ALLOCATE(double, t->totalElements);
            }
            gpuCopyFromDevice(t->data, t->gpuPointer, bytes);
            gpuFree(t->gpuPointer);
            t->gpuPointer = NULL;
            aiDeviceTrackCudaFree(bytes);
        }
    }
    t->intParam3 = 0;
    t->onGpu = false;
    return t;
}

ObjTensor* tensorRelu(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    gpuUnaryOp(GPU_OP_RELU, t->data, out->data, t->totalElements);
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorSigmoid(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    gpuUnaryOp(GPU_OP_SIGMOID, t->data, out->data, t->totalElements);
    if (t->onGpu) tensorToGpu(out);
    return out;
}

double tensorSum(ObjTensor* a) {
    if (a == NULL || a->totalElements == 0) return 0.0;
    return gpuReduction(GPU_RED_SUM, a->data, a->totalElements);
}

double tensorMean(ObjTensor* a) {
    if (a->totalElements == 0) return 0.0;
    return tensorSum(a) / (double)a->totalElements;
}

double tensorMax(ObjTensor* a) {
    if (a == NULL || a->totalElements == 0) return 0.0;
    return gpuReduction(GPU_RED_MAX, a->data, a->totalElements);
}

double tensorMin(ObjTensor* a) {
    if (a == NULL || a->totalElements == 0) return 0.0;
    return gpuReduction(GPU_RED_MIN, a->data, a->totalElements);
}

ObjTensor* tensorRand(int ndim, const int64_t* shape) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        t->data[i] = (double)rand() / ((double)RAND_MAX + 1.0);
    }
    return t;
}

ObjTensor* tensorArange(double start, double end, double step) {
    if (step == 0.0) step = 1.0;
    int64_t count = 0;
    if (step > 0 && end > start) {
        count = (int64_t)ceil((end - start) / step);
    } else if (step < 0 && start > end) {
        count = (int64_t)ceil((start - end) / (-step));
    }
    if (count <= 0) count = 0;
    int64_t shape[] = {count};
    ObjTensor* t = newTensor(1, shape);
    double cur = start;
    for (int64_t i = 0; i < count; i++) {
        t->data[i] = cur;
        cur += step;
    }
    return t;
}

ObjTensor* tensorLinspace(double start, double end, int64_t steps) {
    if (steps <= 0) steps = 1;
    int64_t shape[] = {steps};
    ObjTensor* t = newTensor(1, shape);
    if (steps == 1) {
        t->data[0] = start;
        return t;
    }
    double step = (end - start) / (double)(steps - 1);
    for (int64_t i = 0; i < steps; i++) {
        t->data[i] = start + (double)i * step;
    }
    return t;
}

ObjTensor* tensorEye(int64_t n) {
    if (n <= 0) n = 1;
    int64_t shape[] = {n, n};
    ObjTensor* t = newTensor(2, shape);
    for (int64_t i = 0; i < n; i++) {
        t->data[i * n + i] = 1.0;
    }
    return t;
}

ObjTensor* tensorFull(int ndim, const int64_t* shape, double fillVal) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        t->data[i] = fillVal;
    }
    return t;
}

ObjTensor* tensorClone(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    memcpy(out->data, t->data, sizeof(double) * (size_t)t->totalElements);
    out->requiresGrad = t->requiresGrad;
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorDetach(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    memcpy(out->data, t->data, sizeof(double) * (size_t)t->totalElements);
    out->requiresGrad = false;
    out->op = AUTOGRAD_NONE;
    out->prev1 = NULL;
    out->prev2 = NULL;
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorClamp(ObjTensor* t, double minVal, double maxVal) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        double v = t->data[i];
        if (v < minVal) v = minVal;
        if (v > maxVal) v = maxVal;
        out->data[i] = v;
    }
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorReshape(ObjTensor* t, int ndim, const int64_t* shape) {
    if (t == NULL) return NULL;
    int64_t total = 1;
    int inferIdx = -1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] == -1) {
            inferIdx = i;
        } else {
            total *= shape[i];
        }
    }
    int64_t* newShape = (int64_t*)malloc(sizeof(int64_t) * (size_t)(ndim > 0 ? ndim : 1));
    if (newShape == NULL) return NULL;
    for (int i = 0; i < ndim; i++) newShape[i] = shape[i];
    if (inferIdx >= 0) {
        if (total > 0 && t->totalElements % total == 0) {
            newShape[inferIdx] = t->totalElements / total;
        } else {
            newShape[inferIdx] = 1;
        }
    }
    ObjTensor* out = newTensor(ndim, newShape);
    int64_t count = t->totalElements < out->totalElements ? t->totalElements : out->totalElements;
    free(newShape);

    if (t->onGpu && cudaAutogradIsAvailable() && t->gpuPointer != NULL) {
        cudaTensorEnsureGpuBuffer(out);
        cudaAutogradMemcpyD2D(out->gpuPointer, t->gpuPointer, sizeof(double) * (size_t)count);
        out->onGpu = true;
        if (out->data != NULL) {
            FREE_ARRAY(double, out->data, out->totalElements > 0 ? out->totalElements : 1);
            out->data = NULL;
        }
    } else {
        const double* tData = tensorGetDataOrDequant(t);
        if (tData && out->data) memcpy(out->data, tData, sizeof(double) * (size_t)count);
        if (t->onGpu) tensorToGpu(out);
    }
    if (t->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_RESHAPE;
        out->prev1 = t;
        out->onGpu = t->onGpu;
    }
    return out;
}

ObjTensor* tensorFlatten(ObjTensor* t, int startDim) {
    if (t == NULL) return NULL;
    if (startDim <= 0 || t->ndim <= 1) {
        int64_t shape[] = {t->totalElements};
        return tensorReshape(t, 1, shape);
    }
    int newNdim = startDim + 1;
    int64_t* newShape = (int64_t*)malloc(sizeof(int64_t) * (size_t)newNdim);
    if (newShape == NULL) return NULL;
    int64_t flatTotal = 1;
    for (int i = 0; i < startDim; i++) newShape[i] = t->shape[i];
    for (int i = startDim; i < t->ndim; i++) flatTotal *= t->shape[i];
    newShape[startDim] = flatTotal;
    ObjTensor* out = tensorReshape(t, newNdim, newShape);
    free(newShape);
    return out;
}

ObjTensor* tensorSqueeze(ObjTensor* t, int dim) {
    if (t == NULL) return NULL;
    int newNdim = 0;
    int64_t newShape[8];
    for (int i = 0; i < t->ndim && newNdim < 8; i++) {
        if (dim == -1 || dim == i) {
            if (t->shape[i] == 1) continue;
        }
        newShape[newNdim++] = t->shape[i];
    }
    if (newNdim == 0) {
        newShape[0] = 1;
        newNdim = 1;
    }
    return tensorReshape(t, newNdim, newShape);
}

ObjTensor* tensorUnsqueeze(ObjTensor* t, int dim) {
    if (t == NULL) return NULL;
    if (dim < 0) dim = t->ndim + 1 + dim;
    if (dim < 0) dim = 0;
    if (dim > t->ndim) dim = t->ndim;
    int newNdim = t->ndim + 1;
    int64_t newShape[8];
    int cur = 0;
    for (int i = 0; i < newNdim && i < 8; i++) {
        if (i == dim) {
            newShape[i] = 1;
        } else {
            newShape[i] = t->shape[cur++];
        }
    }
    return tensorReshape(t, newNdim, newShape);
}

double tensorNorm(ObjTensor* a, double p) {
    if (a == NULL || a->totalElements == 0) return 0.0;
    if (a->onGpu && cudaAutogradIsAvailable()) {
        double val = 0.0;
        if (cudaNormForward(a, &val, p)) {
            return val;
        }
    }
    if (p == 1.0) {
        double sum = 0.0;
        for (int64_t i = 0; i < a->totalElements; i++) sum += fabs(a->data[i]);
        return sum;
    }
    double sumSq = 0.0;
    for (int64_t i = 0; i < a->totalElements; i++) sumSq += a->data[i] * a->data[i];
    return sqrt(sumSq);
}

