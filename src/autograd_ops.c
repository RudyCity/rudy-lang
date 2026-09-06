#include "rudy/autograd.h"
#include "rudy/memory.h"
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
    for (int64_t i = 0; i < count; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }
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
    for (int64_t i = 0; i < count; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }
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
    for (int64_t i = 0; i < count; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }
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
    for (int64_t i = 0; i < count; i++) {
        out->data[i] = b->data[i] != 0.0 ? (a->data[i] / b->data[i]) : 0.0;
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
    ObjTensor* out = newTensor(2, outShape);

    // Cache-friendly i-k-j loop ordering: inner loop over j accesses b and out contiguously with unit stride
    for (int64_t i = 0; i < M; i++) {
        const double* a_row = &a->data[i * K];
        double* out_row = &out->data[i * N];
        for (int64_t k = 0; k < K; k++) {
            double a_ik = a_row[k];
            const double* b_row = &b->data[k * N];
            for (int64_t j = 0; j < N; j++) {
                out_row[j] += a_ik * b_row[j];
            }
        }
    }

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
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = pow(a->data[i], power);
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
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = a->data[i] > 0.0 ? a->data[i] : 0.0;
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_RELU;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradSigmoid(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = 1.0 / (1.0 + exp(-a->data[i]));
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_SIGMOID;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradTanh(ObjTensor* a) {
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = tanh(a->data[i]);
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_TANH;
        out->prev1 = a;
    }
    return out;
}

ObjTensor* autogradSoftmax(ObjTensor* a, int dim) {
    (void)dim;
    if (a == NULL) return NULL;
    ObjTensor* out = newTensor(a->ndim, a->shape);
    if (a->ndim == 2) {
        int64_t rows = a->shape[0];
        int64_t cols = a->shape[1];
        for (int64_t r = 0; r < rows; r++) {
            double maxVal = a->data[r * cols];
            for (int64_t c = 1; c < cols; c++) {
                if (a->data[r * cols + c] > maxVal) maxVal = a->data[r * cols + c];
            }
            double sumExp = 0.0;
            for (int64_t c = 0; c < cols; c++) {
                out->data[r * cols + c] = exp(a->data[r * cols + c] - maxVal);
                sumExp += out->data[r * cols + c];
            }
            for (int64_t c = 0; c < cols; c++) {
                out->data[r * cols + c] /= (sumExp > 0.0 ? sumExp : 1.0);
            }
        }
    } else {
        double maxVal = a->data[0];
        for (int64_t i = 1; i < a->totalElements; i++) {
            if (a->data[i] > maxVal) maxVal = a->data[i];
        }
        double sumExp = 0.0;
        for (int64_t i = 0; i < a->totalElements; i++) {
            out->data[i] = exp(a->data[i] - maxVal);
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
    double sum = 0.0;
    for (int64_t i = 0; i < a->totalElements; i++) {
        sum += a->data[i];
    }
    out->data[0] = sum;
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
    double sum = 0.0;
    for (int64_t i = 0; i < a->totalElements; i++) {
        sum += a->data[i];
    }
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
    int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double sumSq = 0.0;
    for (int64_t i = 0; i < count; i++) {
        double diff = pred->data[i] - target->data[i];
        sumSq += diff * diff;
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
    int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double loss = 0.0;
    for (int64_t i = 0; i < count; i++) {
        double p = pred->data[i];
        if (p < 1e-12) p = 1e-12;
        if (p > 1.0 - 1e-12) p = 1.0 - 1e-12;
        double t = target ? target->data[i] : 0.0;
        loss -= (t * log(p) + (1.0 - t) * log(1.0 - p));
    }
    out->data[0] = count > 0 ? (loss / (double)count) : 0.0;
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
    for (int64_t i = 0; i < a->totalElements; i++) {
        out->data[i] = -a->data[i];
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
    const double sqrt2_pi = 0.7978845608;
    for (int64_t i = 0; i < a->totalElements; i++) {
        double x = a->data[i];
        out->data[i] = 0.5 * x * (1.0 + tanh(sqrt2_pi * (x + 0.044715 * x * x * x)));
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_GELU;
        out->prev1 = a;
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
    int64_t count = pred->totalElements < target->totalElements ? pred->totalElements : target->totalElements;
    int64_t shape[] = {1};
    ObjTensor* out = newTensor(1, shape);
    double sum = 0.0;
    for (int64_t i = 0; i < count; i++) {
        sum += fabs(pred->data[i] - target->data[i]);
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

