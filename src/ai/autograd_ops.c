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

    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorAdd(aData, bData, out->data, (size_t)count);
    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_ADD;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}

ObjTensor* autogradSub(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorSub(aData, bData, out->data, (size_t)count);
    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SUB;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}

ObjTensor* autogradMul(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorMul(aData, bData, out->data, (size_t)count);
    if (a->requiresGrad || b->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_MUL;
        out->prev1 = a;
        out->prev2 = b;
    }
    return out;
}

ObjTensor* autogradDiv(ObjTensor* a, ObjTensor* b) {
    if (a == NULL || b == NULL) return NULL;
    int64_t count = a->totalElements < b->totalElements ? a->totalElements : b->totalElements;
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    const int64_t* shape = a->ndim >= b->ndim ? a->shape : b->shape;

    ObjTensor* out = newTensor(ndim, shape);
    const double* aData = tensorGetDataOrDequant(a);
    const double* bData = tensorGetDataOrDequant(b);
    simdVectorDiv(aData, bData, out->data, (size_t)count);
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
    ObjTensor* out = newTensor(2, outShape);

    if (cudaAutogradIsAvailable() && (a->onGpu || b->onGpu || ((int64_t)M * K * N >= 131072))) {
        if (cudaLinearForward(a, b, NULL, out)) {
            if (a->requiresGrad || b->requiresGrad) {
                out->requiresGrad = true;
                out->op = AUTOGRAD_MATMUL;
                out->prev1 = a;
                out->prev2 = b;
            }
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
    return out;
}

ObjTensor* autogradPow(ObjTensor* a, double power) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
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
    return out;
}

ObjTensor* autogradReLU(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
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
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = a->data[i] + scalar;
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
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = scalarFirst ? (scalar - a->data[i]) : (a->data[i] - scalar);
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
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = a->data[i] * scalar;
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
    for (int64_t i = 0; i < a->totalElements; i++) {
        if (scalarFirst) {
            out->data[i] = a->data[i] != 0.0 ? (scalar / a->data[i]) : 0.0;
        } else {
            out->data[i] = scalar != 0.0 ? (a->data[i] / scalar) : 0.0;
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
    simdVectorScale(a->data, -1.0, out->data, (size_t)a->totalElements);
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

ObjTensor* autogradQuantizeTernarySTE(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    int64_t count = a->totalElements;

    if (aData != NULL && count > 0) {
        double absSum = 0.0;
        for (int64_t i = 0; i < count; i++) {
            absSum += fabs(aData[i]);
        }
        double meanAbs = absSum / (double)count;
        double tau = 0.5 * meanAbs;

        double activeSum = 0.0;
        int64_t activeCount = 0;
        for (int64_t i = 0; i < count; i++) {
            double v = fabs(aData[i]);
            if (v >= tau) {
                activeSum += v;
                activeCount++;
            }
        }
        double scale = (activeCount > 0) ? (activeSum / (double)activeCount) : (meanAbs > 1e-7 ? meanAbs : 1.0);

        for (int64_t i = 0; i < count; i++) {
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


