#include "rudy/ai/autograd.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/runtime/simd_vector.h"
#include "rudy/core/memory.h"
#include "rudy/ai/ai_quant_stream.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ObjTensor* autogradAdd(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(ndim, shape);
    gcProtectTemp(OBJ_VAL(out));
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 8)) {
        /* KI-21/P2-2e: device elementwise add (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorAdd(aData, bData, out->data, (size_t)count);
    }
    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_ADD;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}

ObjTensor* autogradSub(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(ndim, shape);
    gcProtectTemp(OBJ_VAL(out));
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 9)) {
        /* KI-21/P2-2e: device elementwise sub (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorSub(aData, bData, out->data, (size_t)count);
    }
    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SUB;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}

ObjTensor* autogradMul(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(ndim, shape);
    gcProtectTemp(OBJ_VAL(out));
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 10)) {
        /* KI-21/P2-2e: device elementwise mul (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorMul(aData, bData, out->data, (size_t)count);
    }
    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MUL;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}

ObjTensor* autogradDiv(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    ObjTensor* out = newTensor(ndim, shape);
    if (count > 0 && a->totalElements == b->totalElements &&
        cudaAutogradIsAvailable() &&
        ((a->onGpu && a->gpuPointer) || (b->onGpu && b->gpuPointer)) &&
        cudaElemBinaryForward(a, b, out, 11)) {
        /* KI-21/P2-2e: device elementwise div (equal shapes only). */
    } else {
        if (cudaAutogradIsAvailable() &&
            ((a->onGpu && a->data == NULL) || (b->onGpu && b->data == NULL))) {
            if (a->onGpu && a->data == NULL) cudaTensorSyncToHost(a);
            if (b->onGpu && b->data == NULL) cudaTensorSyncToHost(b);
        }
        const double* aData = tensorGetDataOrDequant(a);
        const double* bData = tensorGetDataOrDequant(b);
        simdVectorDiv(aData, bData, out->data, (size_t)count);
    }
    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_DIV;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}

ObjTensor* autogradMatMul(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL || a->ndim != 2 || b->ndim != 2) return NULL;
    int64_t M = a->shape[0];
    int64_t K = a->shape[1];
    int64_t K2 = b->shape[0];
    int64_t N = b->shape[1];
    if (K != K2) return NULL;

    int64_t outShape[] = {M, N};
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensors */
    gcProtectTemp(OBJ_VAL(b));
    ObjTensor* out = newTensor(2, outShape);
    gcProtectTemp(OBJ_VAL(out));

    cudaAutogradResidentPin2(a, b); /* P2-2c residency pin */
    if (cudaAutogradIsAvailable() && (a->onGpu || b->onGpu || ((int64_t)M * K * N >= 131072))) {
        if (cudaLinearForward(a, b, NULL, out)) {
            if (a->requiresGrad || b->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_MATMUL;
                out->prev1 = a;
                out->prev2 = b;
            }
            gcPopTemps(3);
            return out;
        }
    }

    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorMatMul(aData, bData, out->data, (size_t)M, (size_t)K, (size_t)N);

    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MATMUL;
        out->prev1 = a;
        out->prev2 = b;
    }
    gcPopTemps(3);
    return out;
}

ObjTensor* autogradPow(ObjTensor* a, double power) {
    if (a == NULL) return NULL;
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensor */
    ObjTensor* out = newTensor(a->ndim, a->shape);
    gcProtectTemp(OBJ_VAL(out));
    const double* aData = tensorGetDataOrDequant(a);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = pow(aData[i], power);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_POW;
        out->prev1 = a;
        out->scalarParam = power;
    }
    gcPopTemps(2);
    return out;
}

ObjTensor* autogradReLU(ObjTensor* a) {
    if (a == NULL) return NULL;
    gcProtectTemp(OBJ_VAL(a)); /* KI-27 (T26): stress-GC inside newTensor may
                                * collect the caller's unrooted tensor */
    ObjTensor* out = newTensor(a->ndim, a->shape);
    gcProtectTemp(OBJ_VAL(out));
    if (a->onGpu && cudaAutogradIsAvailable()) {
        cudaActivationForward(a, out, 0);
    } else {
        const double* aData = tensorGetDataOrDequant(a);
        simdVectorRelu(aData, out->data, (size_t)a->totalElements);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_RELU;
        out->prev1 = a;
        out->onGpu = a->onGpu;
    }
    gcPopTemps(2);
    return out;
}

ObjTensor* autogradSigmoid(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && cudaAutogradIsAvailable()) {
        cudaActivationForward(a, out, 3);
    } else {
        const double* aData = tensorGetDataOrDequant(a);
        simdVectorSigmoid(aData, out->data, (size_t)a->totalElements);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SIGMOID;
        out->prev1 = a;
        out->onGpu = a->onGpu;
    }
    return out;
}

ObjTensor* autogradTanh(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && cudaAutogradIsAvailable()) {
        cudaActivationForward(a, out, 4);
    } else {
        const double* aData = tensorGetDataOrDequant(a);
        simdVectorTanh(aData, out->data, (size_t)a->totalElements);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_TANH;
        out->prev1 = a;
        out->onGpu = a->onGpu;
    }
    return out;
}

ObjTensor* autogradSoftmax(ObjTensor* a, int dim) {
    (void)dim;
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    bool cudaDone=(a->ndim==2 && a->onGpu && a->gpuPointer &&
                   cudaSoftmaxRowsForward(a,out));
    if (!cudaDone) {
    if (a->onGpu && a->data==NULL && cudaAutogradIsAvailable())
        cudaTensorSyncToHost(a);
    const double* aData = tensorGetDataOrDequant(a);
    if (a->ndim == 2) {
        int64_t rows = a->shape[0];
        int64_t cols = a->shape[1];
        for (int64_t r = 0; r < rows; r++) {
            double maxVal = aData[r * cols];
            for (int64_t c = 1; c < cols; c++) {
                if (aData[r * cols + c] > maxVal) maxVal = aData[r * cols + c];
            }
            double sumExp = 0.0;
            for (int64_t c = 0; c < cols; c++) {
                out->data[r * cols + c] = exp(aData[r * cols + c] - maxVal);
                sumExp += out->data[r * cols + c];
            }
            for (int64_t c = 0; c < cols; c++) {
                out->data[r * cols + c] /= (sumExp > 0.0 ? sumExp : 1.0);
            }
        }
    } else {
        double maxVal = aData[0];
        for (int64_t i = 1; i < a->totalElements; i++) {
            if (aData[i] > maxVal) maxVal = aData[i];
        }
        double sumExp = 0.0;
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = exp(aData[i] - maxVal);
            sumExp += out->data[i];
        }
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] /= (sumExp > 0.0 ? sumExp : 1.0);
        }
    }
    } /* !cudaDone */
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SOFTMAX;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradSum(ObjTensor* a) {
    if (a == NULL) return NULL;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    const double* aData = tensorGetDataOrDequant(a);
    out->data[0] = simdVectorSum(aData, (size_t)a->totalElements);
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SUM;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradMean(ObjTensor* a) {
    if (a == NULL) return NULL;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double sum = simdVectorSum(a->data, (size_t)a->totalElements);
    out->data[0] = a->totalElements > 0 ? (sum / (double)a->totalElements) : 0.0;
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MEAN;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradMSELoss(ObjTensor* pred, ObjTensor* target) {
    if (pred == NULL || target == NULL) return NULL;
    if (pred->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(pred);
    if (target->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(target);
    const double* predData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
    const double* targetData = target->data ? target->data : tensorGetDataOrDequant(target);
    int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double sumSq = 0.0;
    if (predData != NULL && targetData != NULL) {
        for (int64_t i = 0; i < count; i++) {
            double diff = predData[i] - targetData[i];
            sumSq += diff * diff;
        }
    }
    out->data[0] = count > 0 ? (sumSq / (double)count) : 0.0;
    if (pred->requiresGrad || target->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MSE_LOSS;
        out->prev1 = pred;
        out->prev2 = target;
    }
    return out;
}

ObjTensor* autogradCrossEntropyLoss(ObjTensor* pred, ObjTensor* target) {
    if (pred == NULL || target == NULL) return NULL;
    if ((pred->onGpu || target->onGpu) && cudaAutogradIsAvailable() && pred->ndim == 2 && target->ndim == 1) {
        ObjTensor* gpuLoss = NULL;
        if (nnForwardGpuCrossEntropy(pred, target, &gpuLoss)) {
            return gpuLoss;
        }
    }
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double loss = 0.0;
    const double* predData = tensorGetDataOrDequant(pred);
    const double* targetData = tensorGetDataOrDequant(target);

    // Case 1: pred is 2D (seq, vocab) and target is 1D (seq) of class indices
    if (pred->ndim == 2 && target->ndim == 1 && pred->shape[0] == target->shape[0]) {
        int64_t seq = pred->shape[0];
        int64_t vocab = pred->shape[1];
        for (int64_t r = 0; r < seq; r++) {
            int64_t c = (int64_t)targetData[r];
            if (c < 0) c = 0;
            if (c >= vocab) c = vocab - 1;
            double maxVal = -1e30;
            for (int64_t k = 0; k < vocab; k++) {
                if (predData[r * vocab + k] > maxVal) maxVal = predData[r * vocab + k];
            }
            double sumExp = 0.0;
            for (int64_t k = 0; k < vocab; k++) {
                sumExp += exp(predData[r * vocab + k] - maxVal);
            }
            double logSumExp = maxVal + log(sumExp > 0.0 ? sumExp : 1.0);
            loss += (logSumExp - predData[r * vocab + c]);
        }
        out->data[0] = seq > 0 ? (loss / (double)seq) : 0.0;
    } else if (pred->ndim == 2 && target->ndim == 2 && pred->shape[0] == target->shape[0] && pred->shape[1] == target->shape[1]) {
        // Case 2: pred is 2D (seq, vocab) and target is 2D (seq, vocab) soft distribution (distillation)
        int64_t seq = pred->shape[0];
        int64_t vocab = pred->shape[1];
        for (int64_t r = 0; r < seq; r++) {
            double maxVal = -1e30;
            for (int64_t k = 0; k < vocab; k++) {
                if (predData[r * vocab + k] > maxVal) maxVal = predData[r * vocab + k];
            }
            double sumExp = 0.0;
            for (int64_t k = 0; k < vocab; k++) {
                sumExp += exp(predData[r * vocab + k] - maxVal);
            }
            double logSumExp = maxVal + log(sumExp > 0.0 ? sumExp : 1.0);
            for (int64_t k = 0; k < vocab; k++) {
                double t = targetData[r * vocab + k];
                if (t > 0.0) {
                    loss += t * (logSumExp - predData[r * vocab + k]);
                }
            }
        }
        out->data[0] = seq > 0 ? (loss / (double)seq) : 0.0;
    } else {
        // Case 3: 1D or generic elementwise cross-entropy with log-sum-exp
        int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
        double maxVal = -1e30;
        for (int64_t i = 0; i < count; i++) {
            if (predData[i] > maxVal) maxVal = predData[i];
        }
        double sumExp = 0.0;
        for (int64_t i = 0; i < count; i++) {
            sumExp += exp(predData[i] - maxVal);
        }
        double logSumExp = maxVal + log(sumExp > 0.0 ? sumExp : 1.0);
        double sum_t = 0.0;
        for (int64_t i = 0; i < count; i++) {
            double t = targetData ? targetData[i] : 0.0;
            if (t > 0.0) {
                loss += t * (logSumExp - predData[i]);
                sum_t += t;
            }
        }
        double div = sum_t > 0.0 ? sum_t : (double)(count > 0 ? count : 1);
        out->data[0] = loss / div;
    }

    if (pred->requiresGrad || target->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_CROSS_ENTROPY;
        out->prev1 = pred;
        out->prev2 = target;
    }
    return out;
}

ObjTensor* autogradScalarAdd(ObjTensor* a, double scalar, bool scalarFirst) {
    (void)scalarFirst;
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, 13, scalar)) {
        /* KI-21/P2-2e: x + s is commutative; 13 = scalar_add. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = a->data[i] + scalar;
        }
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SCALAR_ADD;
        out->prev1 = a;
        out->scalarParam = scalar;
    }
    return out;
}

ObjTensor* autogradScalarSub(ObjTensor* a, double scalar, bool scalarFirst) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, scalarFirst ? 17 : 14, scalar)) {
        /* KI-21/P2-2e: 17 = s - x (rsub), 14 = x - s. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = scalarFirst ? (scalar - a->data[i]) : (a->data[i] - scalar);
        }
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SCALAR_SUB;
        out->prev1 = a;
        out->scalarParam = scalarFirst ? -1.0 : 1.0;
    }
    return out;
}

ObjTensor* autogradScalarMul(ObjTensor* a, double scalar) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, 15, scalar)) {
        /* KI-21/P2-2e: computed on the device; wrapper refreshed the mirror. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = a->data[i] * scalar;
        }
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SCALAR_MUL;
        out->prev1 = a;
        out->scalarParam = scalar;
    }
    return out;
}

ObjTensor* autogradScalarDiv(ObjTensor* a, double scalar, bool scalarFirst) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, scalarFirst ? 18 : 16, scalar)) {
        /* KI-21/P2-2e: 18 = s / x (rdiv), 16 = x / s. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        for (int64_t i = 0; i < a->totalElements; i++) {
            if (scalarFirst) {
                out->data[i] = a->data[i] != 0.0 ? (scalar / a->data[i]) : 0.0;
            } else {
                out->data[i] = scalar != 0.0 ? (a->data[i] / scalar) : 0.0;
            }
        }
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SCALAR_DIV;
        out->prev1 = a;
        out->scalarParam = scalarFirst ? -scalar : (scalar != 0.0 ? 1.0 / scalar : 0.0);
    }
    return out;
}

ObjTensor* autogradNeg(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && a->gpuPointer && cudaAutogradIsAvailable() &&
        cudaElemMathForward(a, out, 15, -1.0)) {
        /* KI-21/P2-2e: negation as x * (-1) on the device. */
    } else {
        if (a->onGpu && a->data == NULL && cudaAutogradIsAvailable()) cudaTensorSyncToHost(a);
        simdVectorScale(a->data, -1.0, out->data, (size_t)a->totalElements);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_NEG;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradGELU(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->onGpu && cudaAutogradIsAvailable()) {
        cudaActivationForward(a, out, 1);
    } else {
        simdVectorGelu(a->data, out->data, (size_t)a->totalElements);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_GELU;
        out->prev1 = a;
        out->onGpu = a->onGpu;
    }
    return out;
}

ObjTensor* autogradLeakyReLU(ObjTensor* a, double slope) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        double x = a->data[i];
        out->data[i] = x > 0.0 ? x : x * slope;
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_LEAKY_RELU;
        out->prev1 = a;
        out->scalarParam = slope;
    }
    return out;
}

ObjTensor* autogradExp(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = exp(a->data[i]);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_EXP;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradLog(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = a->data[i] > 0.0 ? log(a->data[i]) : 0.0;
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_LOG;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradSqrt(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = a->data[i] >= 0.0 ? sqrt(a->data[i]) : 0.0;
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SQRT;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradAbs(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = fabs(a->data[i]);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_ABS;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradSin(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = sin(a->data[i]);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SIN;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradCos(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = cos(a->data[i]);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_COS;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradBCELoss(ObjTensor* pred, ObjTensor* target) {
    return autogradCrossEntropyLoss(pred, target);
}

ObjTensor* autogradL1Loss(ObjTensor* pred, ObjTensor* target) {
    if (pred == NULL || target == NULL) return NULL;
    if (pred->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(pred);
    if (target->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(target);
    const double* predData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
    const double* targetData = target->data ? target->data : tensorGetDataOrDequant(target);
    int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double sum = 0.0;
    if (predData != NULL && targetData != NULL) {
        for (int64_t i = 0; i < count; i++) {
            sum += fabs(predData[i] - targetData[i]);
        }
    }
    out->data[0] = count > 0 ? (sum / (double)count) : 0.0;
    if (pred->requiresGrad || target->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_L1_LOSS;
        out->prev1 = pred;
        out->prev2 = target;
    }
    return out;
}

ObjTensor* autogradSmoothL1Loss(ObjTensor* pred, ObjTensor* target, double beta) {
    if (pred == NULL || target == NULL) return NULL;
    if (pred->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(pred);
    if (target->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(target);
    const double* predData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
    const double* targetData = target->data ? target->data : tensorGetDataOrDequant(target);
    int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    if (beta <= 0.0) beta = 1.0;
    double sum = 0.0;
    if (predData != NULL && targetData != NULL) {
        for (int64_t i = 0; i < count; i++) {
            double diff = fabs(predData[i] - targetData[i]);
            if (diff < beta) {
                sum += 0.5 * diff * diff / beta;
            } else {
                sum += diff - 0.5 * beta;
            }
        }
    }
    out->data[0] = count > 0 ? (sum / (double)count) : 0.0;
    if (pred->requiresGrad || target->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SMOOTH_L1_LOSS;
        out->prev1 = pred;
        out->prev2 = target;
        out->scalarParam = beta;
    }
    return out;
}

ObjTensor* autogradKLDivLoss(ObjTensor* pred, ObjTensor* target, const char* reduction) {
    if (pred == NULL || target == NULL) return NULL;
    if (pred->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(pred);
    if (target->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(target);
    const double* predData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
    const double* targetData = target->data ? target->data : tensorGetDataOrDequant(target);
    int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double sum = 0.0;
    if (predData != NULL && targetData != NULL) {
        for (int64_t i = 0; i < count; i++) {
            double y = targetData[i];
            double log_p = predData[i];
            if (y > 1e-12) {
                sum += y * (log(y) - log_p);
            }
        }
    }
    bool isNone = (reduction && strcmp(reduction, "none") == 0);
    bool isSum = (reduction && strcmp(reduction, "sum") == 0);
    if (isNone || isSum) {
        out->data[0] = sum;
    } else {
        out->data[0] = count > 0 ? (sum / (double)count) : 0.0;
    }
    if (pred->requiresGrad || target->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_KL_DIV_LOSS;
        out->prev1 = pred;
        out->prev2 = target;
    }
    return out;
}

ObjTensor* autogradCosineEmbeddingLoss(ObjTensor* input1, ObjTensor* input2, ObjTensor* target, double margin) {
    if (input1 == NULL || input2 == NULL) return NULL;
    if (input1->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(input1);
    if (input2->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(input2);
    if (target && target->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(target);
    const double* a = input1->data ? input1->data : tensorGetDataOrDequant(input1);
    const double* b = input2->data ? input2->data : tensorGetDataOrDequant(input2);
    const double* y = target ? (target->data ? target->data : tensorGetDataOrDequant(target)) : NULL;
    int64_t count = input1->totalElements < input2->totalElements ? input1->totalElements : input2->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double dot = 0.0, normA = 0.0, normB = 0.0;
    for (int64_t i = 0; i < count; i++) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    double cosSim = dot / (sqrt(normA * normB) + 1e-12);
    double label = y ? y[0] : 1.0;
    double loss = 0.0;
    if (label >= 0.0) {
        loss = 1.0 - cosSim;
    } else {
        loss = cosSim - margin;
        if (loss < 0.0) loss = 0.0;
    }
    out->data[0] = loss;
    return out;
}

ObjTensor* autogradTripletMarginLoss(ObjTensor* anchor, ObjTensor* positive, ObjTensor* negative, double margin) {
    if (anchor == NULL || positive == NULL || negative == NULL) return NULL;
    if (anchor->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(anchor);
    if (positive->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(positive);
    if (negative->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(negative);
    const double* a = anchor->data ? anchor->data : tensorGetDataOrDequant(anchor);
    const double* p = positive->data ? positive->data : tensorGetDataOrDequant(positive);
    const double* n = negative->data ? negative->data : tensorGetDataOrDequant(negative);
    int64_t count = anchor->totalElements;
    if (positive->totalElements < count) count = positive->totalElements;
    if (negative->totalElements < count) count = negative->totalElements;

    double dPos = 0.0, dNeg = 0.0;
    for (int64_t i = 0; i < count; i++) {
        double diffP = a[i] - p[i];
        dPos += diffP * diffP;
        double diffN = a[i] - n[i];
        dNeg += diffN * diffN;
    }
    dPos = sqrt(dPos);
    dNeg = sqrt(dNeg);

    double loss = dPos - dNeg + margin;
    if (loss < 0.0) loss = 0.0;

    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    out->data[0] = loss;
    return out;
}

ObjTensor* autogradNLLLoss(ObjTensor* log_probs, ObjTensor* target) {
    if (log_probs == NULL || target == NULL) return NULL;
    if (log_probs->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(log_probs);
    if (target->onGpu && cudaAutogradIsAvailable()) cudaTensorSyncToHost(target);
    const double* lpData = log_probs->data ? log_probs->data : tensorGetDataOrDequant(log_probs);
    const double* tgData = target->data ? target->data : tensorGetDataOrDequant(target);

    int64_t N = log_probs->ndim >= 2 ? log_probs->shape[0] : 1;
    int64_t C = log_probs->ndim >= 2 ? log_probs->shape[1] : log_probs->totalElements;

    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double sum = 0.0;
    int64_t validCount = 0;

    for (int64_t i = 0; i < N; i++) {
        int64_t c = (tgData && i < target->totalElements) ? (int64_t)tgData[i] : 0;
        if (c >= 0 && c < C) {
            sum += -lpData[i * C + c];
            validCount++;
        }
    }
    out->data[0] = validCount > 0 ? (sum / (double)validCount) : 0.0;
    if (log_probs->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_NLL_LOSS;
        out->prev1 = log_probs;
        out->prev2 = target;
    }
    return out;
}

#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_X64)))
#include <immintrin.h>
#endif

ObjTensor* autogradQuantizeTernarySTE(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    int64_t count = a->totalElements;

    if (aData != NULL && count > 0) {
        double absSum = 0.0;
        int64_t i = 0;
#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_X64)))
        if (simdIsAvx2Supported() && count >= 4) {
            __m256d vSignMask = _mm256_set1_pd(-0.0);
            __m256d vSum = _mm256_setzero_pd();
            for (; i + 3 < count; i += 4) {
                __m256d val = _mm256_loadu_pd(aData + i);
                __m256d valAbs = _mm256_andnot_pd(vSignMask, val);
                vSum = _mm256_add_pd(vSum, valAbs);
            }
            double tmp[4];
            _mm256_storeu_pd(tmp, vSum);
            absSum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        }
#endif
        for (; i < count; i++) {
            absSum += fabs(aData[i]);
        }
        double meanAbs = absSum / (double)count;
        double tau = 0.5 * meanAbs;

        double activeSum = 0.0;
        int64_t activeCount = 0;
        i = 0;
#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_X64)))
        if (simdIsAvx2Supported() && count >= 4) {
            __m256d vSignMask = _mm256_set1_pd(-0.0);
            __m256d vTau = _mm256_set1_pd(tau);
            __m256d vActSum = _mm256_setzero_pd();
            __m256d vActCnt = _mm256_setzero_pd();
            __m256d vOne = _mm256_set1_pd(1.0);
            for (; i + 3 < count; i += 4) {
                __m256d val = _mm256_loadu_pd(aData + i);
                __m256d valAbs = _mm256_andnot_pd(vSignMask, val);
                __m256d mask = _mm256_cmp_pd(valAbs, vTau, _CMP_GE_OQ);
                __m256d activeVals = _mm256_and_pd(mask, valAbs);
                vActSum = _mm256_add_pd(vActSum, activeVals);
                vActCnt = _mm256_add_pd(vActCnt, _mm256_and_pd(mask, vOne));
            }
            double tmpSum[4], tmpCnt[4];
            _mm256_storeu_pd(tmpSum, vActSum);
            _mm256_storeu_pd(tmpCnt, vActCnt);
            activeSum = tmpSum[0] + tmpSum[1] + tmpSum[2] + tmpSum[3];
            activeCount = (int64_t)(tmpCnt[0] + tmpCnt[1] + tmpCnt[2] + tmpCnt[3]);
        }
#endif
        for (; i < count; i++) {
            double v = fabs(aData[i]);
            if (v >= tau) {
                activeSum += v;
                activeCount++;
            }
        }
        double scale = (activeCount > 0) ? (activeSum / (double)activeCount) : (meanAbs > 1e-7 ? meanAbs : 1.0);

        i = 0;
#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_X64)))
        if (simdIsAvx2Supported() && count >= 4) {
            __m256d vTau = _mm256_set1_pd(tau);
            __m256d vNegTau = _mm256_set1_pd(-tau);
            __m256d vScale = _mm256_set1_pd(scale);
            __m256d vNegScale = _mm256_set1_pd(-scale);
            __m256d vZero = _mm256_setzero_pd();
            for (; i + 3 < count; i += 4) {
                __m256d val = _mm256_loadu_pd(aData + i);
                __m256d maskPos = _mm256_cmp_pd(val, vTau, _CMP_GT_OQ);
                __m256d maskNeg = _mm256_cmp_pd(val, vNegTau, _CMP_LT_OQ);
                __m256d res = _mm256_blendv_pd(vZero, vScale, maskPos);
                res = _mm256_blendv_pd(res, vNegScale, maskNeg);
                _mm256_storeu_pd(out->data + i, res);
            }
        }
#endif
        for (; i < count; i++) {
            double v = aData[i];
            if (v > tau) {
                out->data[i] = scale;
            } else if (v < -tau) {
                out->data[i] = -scale;
            } else {
                out->data[i] = 0.0;
            }
        }
    }

    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_TERNARY_STE;
        out->prev1 = a;
    }
    return out;
}

void autogradBackwardTernarySTE(ObjTensor* node) {
    if (node == NULL || node->prev1 == NULL || !node->prev1->requiresGrad) return;
    if (node->prev1->grad == NULL) {
        node->prev1->grad = newTensor(node->prev1->ndim, node->prev1->shape);
        memset(node->prev1->grad->data, 0, sizeof(double) * (size_t)node->prev1->totalElements);
    }
    int64_t n = node->grad->totalElements < node->prev1->totalElements ? node->grad->totalElements : node->prev1->totalElements;
    const double* wData = node->prev1->data;
    const double* gData = node->grad->data;
    double* targetGrad = node->prev1->grad->data;
    int64_t i = 0;

#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_X64)))
    if (simdIsAvx2Supported() && n >= 4) {
        __m256d vSignMask = _mm256_set1_pd(-0.0);
        __m256d vOne = _mm256_set1_pd(1.0);
        for (; i + 3 < n; i += 4) {
            __m256d w = _mm256_loadu_pd(wData + i);
            __m256d g = _mm256_loadu_pd(gData + i);
            __m256d curG = _mm256_loadu_pd(targetGrad + i);
            __m256d wAbs = _mm256_andnot_pd(vSignMask, w);
            __m256d mask = _mm256_cmp_pd(wAbs, vOne, _CMP_LE_OQ);
            __m256d passG = _mm256_and_pd(mask, g);
            _mm256_storeu_pd(targetGrad + i, _mm256_add_pd(curG, passG));
        }
    }
#endif

    for (; i < n; i++) {
        if (fabs(wData[i]) <= 1.0) {
            targetGrad[i] += gData[i];
        }
    }
}



