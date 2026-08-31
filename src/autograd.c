#include "rudy/autograd.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void ensureGrad(ObjTensor* t) {
    if (t == NULL) return;
    if (t->grad == NULL) {
        push(OBJ_VAL(t));
        t->grad = tensorZeros(t->ndim, t->shape);
        pop();
        gcWriteBarrier((Obj*)t, OBJ_VAL(t->grad));
    }
}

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

    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            double sum = 0.0;
            for (int64_t k = 0; k < K; k++) {
                sum += a->data[i * K + k] * b->data[k * N + j];
            }
            out->data[i * N + j] = sum;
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
        out->op = AUTOGRAD_NONE;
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

void autogradZeroGrad(ObjTensor* tensor) {
    if (tensor == NULL || tensor->grad == NULL) return;
    for (int64_t i = 0; i < tensor->grad->totalElements; i++) {
        tensor->grad->data[i] = 0.0;
    }
}

void autogradAccumulateGrad(ObjTensor* target, const double* gradData, int64_t count) {
    if (target == NULL || !target->requiresGrad) return;
    ensureGrad(target);
    int64_t n = target->totalElements < count ? target->totalElements : count;
    for (int64_t i = 0; i < n; i++) {
        target->grad->data[i] += gradData[i];
    }
}

typedef struct {
    ObjTensor** items;
    int count;
    int capacity;
    ObjTensor** visited;
    int visitedCount;
    int visitedCapacity;
} TensorList;

static bool isVisited(ObjTensor* node, TensorList* list) {
    for (int i = 0; i < list->visitedCount; i++) {
        if (list->visited[i] == node) return true;
    }
    return false;
}

static void markVisited(ObjTensor* node, TensorList* list) {
    if (list->visitedCount >= list->visitedCapacity) {
        int oldCap = list->visitedCapacity;
        list->visitedCapacity = oldCap < 8 ? 8 : oldCap * 2;
        list->visited = (ObjTensor**)realloc(list->visited, sizeof(ObjTensor*) * list->visitedCapacity);
    }
    list->visited[list->visitedCount++] = node;
}

static void buildTopo(ObjTensor* node, TensorList* list) {
    if (node == NULL || isVisited(node, list)) return;
    markVisited(node, list);

    if (node->prev1) buildTopo(node->prev1, list);
    if (node->prev2) buildTopo(node->prev2, list);
    if (node->prev3) buildTopo(node->prev3, list);

    if (list->count >= list->capacity) {
        int oldCap = list->capacity;
        list->capacity = oldCap < 8 ? 8 : oldCap * 2;
        list->items = (ObjTensor**)realloc(list->items, sizeof(ObjTensor*) * list->capacity);
    }
    list->items[list->count++] = node;
}

void autogradBackward(ObjTensor* root) {
    if (root == NULL || !root->requiresGrad) return;

    ensureGrad(root);
    for (int64_t i = 0; i < root->grad->totalElements; i++) {
        root->grad->data[i] = 1.0;
    }

    TensorList list = {NULL, 0, 0, NULL, 0, 0};
    buildTopo(root, &list);

    for (int i = 0; i < list.count; i++) {
        push(OBJ_VAL(list.items[i]));
    }

    for (int i = list.count - 1; i >= 0; i--) {
        ObjTensor* node = list.items[i];
        if (node->grad == NULL) continue;

        switch (node->op) {
            case AUTOGRAD_ADD: {
                if (node->prev1) autogradAccumulateGrad(node->prev1, node->grad->data, node->grad->totalElements);
                if (node->prev2) autogradAccumulateGrad(node->prev2, node->grad->data, node->grad->totalElements);
                break;
            }
            case AUTOGRAD_SUB: {
                if (node->prev1) autogradAccumulateGrad(node->prev1, node->grad->data, node->grad->totalElements);
                if (node->prev2 && node->prev2->requiresGrad) {
                    ensureGrad(node->prev2);
                    int64_t n = node->prev2->totalElements < node->grad->totalElements ? node->prev2->totalElements : node->grad->totalElements;
                    for (int64_t k = 0; k < n; k++) node->prev2->grad->data[k] -= node->grad->data[k];
                }
                break;
            }
            case AUTOGRAD_MUL: {
                if (node->prev1 && node->prev1->requiresGrad && node->prev2) {
                    ensureGrad(node->prev1);
                    int64_t n = node->prev1->totalElements;
                    for (int64_t k = 0; k < n; k++) {
                        node->prev1->grad->data[k] += node->grad->data[k] * node->prev2->data[k];
                    }
                }
                if (node->prev2 && node->prev2->requiresGrad && node->prev1) {
                    ensureGrad(node->prev2);
                    int64_t n = node->prev2->totalElements;
                    for (int64_t k = 0; k < n; k++) {
                        node->prev2->grad->data[k] += node->grad->data[k] * node->prev1->data[k];
                    }
                }
                break;
            }
            case AUTOGRAD_DIV: {
                if (node->prev1 && node->prev1->requiresGrad && node->prev2) {
                    ensureGrad(node->prev1);
                    int64_t n = node->prev1->totalElements;
                    for (int64_t k = 0; k < n; k++) {
                        double denom = node->prev2->data[k];
                        node->prev1->grad->data[k] += (denom != 0.0 ? (node->grad->data[k] / denom) : 0.0);
                    }
                }
                if (node->prev2 && node->prev2->requiresGrad && node->prev1) {
                    ensureGrad(node->prev2);
                    int64_t n = node->prev2->totalElements;
                    for (int64_t k = 0; k < n; k++) {
                        double denom = node->prev2->data[k];
                        if (denom != 0.0) {
                            node->prev2->grad->data[k] -= node->grad->data[k] * node->prev1->data[k] / (denom * denom);
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_MATMUL: {
                ObjTensor* A = node->prev1;
                ObjTensor* B = node->prev2;
                if (A && B && A->ndim == 2 && B->ndim == 2) {
                    int64_t M = A->shape[0];
                    int64_t K = A->shape[1];
                    int64_t N = B->shape[1];
                    if (A->requiresGrad) {
                        ensureGrad(A);
                        for (int64_t m = 0; m < M; m++) {
                            for (int64_t k = 0; k < K; k++) {
                                double acc = 0.0;
                                for (int64_t n = 0; n < N; n++) {
                                    acc += node->grad->data[m * N + n] * B->data[k * N + n];
                                }
                                A->grad->data[m * K + k] += acc;
                            }
                        }
                    }
                    if (B->requiresGrad) {
                        ensureGrad(B);
                        for (int64_t k = 0; k < K; k++) {
                            for (int64_t n = 0; n < N; n++) {
                                double acc = 0.0;
                                for (int64_t m = 0; m < M; m++) {
                                    acc += A->data[m * K + k] * node->grad->data[m * N + n];
                                }
                                B->grad->data[k * N + n] += acc;
                            }
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_POW: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    double p = node->scalarParam;
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += node->grad->data[k] * p * pow(node->prev1->data[k], p - 1.0);
                    }
                }
                break;
            }
            case AUTOGRAD_RELU: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        if (node->prev1->data[k] > 0.0) {
                            node->prev1->grad->data[k] += node->grad->data[k];
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_SIGMOID: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double s = node->data[k];
                        node->prev1->grad->data[k] += node->grad->data[k] * s * (1.0 - s);
                    }
                }
                break;
            }
            case AUTOGRAD_TANH: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double th = node->data[k];
                        node->prev1->grad->data[k] += node->grad->data[k] * (1.0 - th * th);
                    }
                }
                break;
            }
            case AUTOGRAD_SUM: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    double g = node->grad->data[0];
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += g;
                    }
                }
                break;
            }
            case AUTOGRAD_MEAN: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    double g = node->grad->data[0] / (double)(node->prev1->totalElements > 0 ? node->prev1->totalElements : 1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += g;
                    }
                }
                break;
            }
            case AUTOGRAD_MSE_LOSS: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureGrad(pred);
                    int64_t count = pred->totalElements;
                    double g = node->grad->data[0];
                    double factor = 2.0 * g / (double)(count > 0 ? count : 1);
                    for (int64_t k = 0; k < count; k++) {
                        double t = (target && k < target->totalElements) ? target->data[k] : 0.0;
                        pred->grad->data[k] += factor * (pred->data[k] - t);
                    }
                }
                break;
            }
            case AUTOGRAD_CROSS_ENTROPY:
            case AUTOGRAD_BCE_LOSS: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureGrad(pred);
                    int64_t count = pred->totalElements;
                    double g = node->grad->data[0];
                    for (int64_t k = 0; k < count; k++) {
                        double p = pred->data[k];
                        if (p < 1e-12) p = 1e-12;
                        if (p > 1.0 - 1e-12) p = 1.0 - 1e-12;
                        double t = (target && k < target->totalElements) ? target->data[k] : 0.0;
                        pred->grad->data[k] += g * (p - t) / (double)(count > 0 ? count : 1);
                    }
                }
                break;
            }
            case AUTOGRAD_SCALAR_ADD: {
                if (node->prev1) autogradAccumulateGrad(node->prev1, node->grad->data, node->grad->totalElements);
                break;
            }
            case AUTOGRAD_SCALAR_SUB: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    double sign = node->scalarParam;
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += node->grad->data[k] * sign;
                    }
                }
                break;
            }
            case AUTOGRAD_SCALAR_MUL: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    double s = node->scalarParam;
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += node->grad->data[k] * s;
                    }
                }
                break;
            }
            case AUTOGRAD_SCALAR_DIV: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += node->grad->data[k] * node->scalarParam;
                    }
                }
                break;
            }
            case AUTOGRAD_NEG: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] -= node->grad->data[k];
                    }
                }
                break;
            }
            case AUTOGRAD_EXP: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += node->grad->data[k] * node->data[k];
                    }
                }
                break;
            }
            case AUTOGRAD_LOG: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double val = node->prev1->data[k];
                        node->prev1->grad->data[k] += (val != 0.0 ? (node->grad->data[k] / val) : 0.0);
                    }
                }
                break;
            }
            case AUTOGRAD_SQRT: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double y = node->data[k];
                        node->prev1->grad->data[k] += (y != 0.0 ? (node->grad->data[k] / (2.0 * y)) : 0.0);
                    }
                }
                break;
            }
            case AUTOGRAD_ABS: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double val = node->prev1->data[k];
                        double s = val > 0.0 ? 1.0 : (val < 0.0 ? -1.0 : 0.0);
                        node->prev1->grad->data[k] += node->grad->data[k] * s;
                    }
                }
                break;
            }
            case AUTOGRAD_SIN: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += node->grad->data[k] * cos(node->prev1->data[k]);
                    }
                }
                break;
            }
            case AUTOGRAD_COS: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] -= node->grad->data[k] * sin(node->prev1->data[k]);
                    }
                }
                break;
            }
            case AUTOGRAD_GELU: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    const double sqrt2_pi = 0.7978845608;
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double x = node->prev1->data[k];
                        double u = sqrt2_pi * (x + 0.044715 * x * x * x);
                        double tanh_u = tanh(u);
                        double sech2_u = 1.0 - tanh_u * tanh_u;
                        double d_gelu = 0.5 * (1.0 + tanh_u) + 0.5 * x * sech2_u * sqrt2_pi * (1.0 + 3.0 * 0.044715 * x * x);
                        node->prev1->grad->data[k] += node->grad->data[k] * d_gelu;
                    }
                }
                break;
            }
            case AUTOGRAD_LEAKY_RELU: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureGrad(node->prev1);
                    double slope = node->scalarParam;
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double s = node->prev1->data[k] > 0.0 ? 1.0 : slope;
                        node->prev1->grad->data[k] += node->grad->data[k] * s;
                    }
                }
                break;
            }
            case AUTOGRAD_L1_LOSS: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureGrad(pred);
                    int64_t count = pred->totalElements;
                    double g = node->grad->data[0];
                    double scale = g / (double)(count > 0 ? count : 1);
                    for (int64_t k = 0; k < count; k++) {
                        double t = (target && k < target->totalElements) ? target->data[k] : 0.0;
                        double diff = pred->data[k] - t;
                        double sign = diff > 0.0 ? 1.0 : (diff < 0.0 ? -1.0 : 0.0);
                        pred->grad->data[k] += scale * sign;
                    }
                }
                break;
            }
            case AUTOGRAD_EMBEDDING: {
                ObjTensor* W = node->prev1;
                ObjTensor* idxTensor = node->prev2;
                int64_t D = (int64_t)node->intParam1;
                if (W && W->requiresGrad && idxTensor && node->grad) {
                    ensureGrad(W);
                    int64_t V = W->shape[0];
                    for (int64_t n = 0; n < idxTensor->totalElements; n++) {
                        int64_t idx = (int64_t)idxTensor->data[n];
                        if (idx >= 0 && idx < V) {
                            for (int64_t d = 0; d < D; d++) {
                                W->grad->data[idx * D + d] += node->grad->data[n * D + d];
                            }
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_LAYERNORM:
            case AUTOGRAD_RMSNORM: {
                ObjTensor* X = node->prev1;
                ObjTensor* gamma = node->prev2;
                ObjTensor* beta = node->prev3;
                int64_t D = (int64_t)node->intParam1;
                if (gamma && gamma->requiresGrad && node->grad && D > 0) {
                    ensureGrad(gamma);
                    int64_t batches = node->totalElements / D;
                    for (int64_t b = 0; b < batches; b++) {
                        for (int64_t d = 0; d < D; d++) gamma->grad->data[d] += node->grad->data[b * D + d];
                    }
                }
                if (beta && beta->requiresGrad && node->grad && D > 0) {
                    ensureGrad(beta);
                    int64_t batches = node->totalElements / D;
                    for (int64_t b = 0; b < batches; b++) {
                        for (int64_t d = 0; d < D; d++) beta->grad->data[d] += node->grad->data[b * D + d];
                    }
                }
                if (X && X->requiresGrad && node->grad && gamma && D > 0) {
                    ensureGrad(X);
                    int64_t batches = node->totalElements / D;
                    for (int64_t b = 0; b < batches; b++) {
                        for (int64_t d = 0; d < D; d++) X->grad->data[b * D + d] += node->grad->data[b * D + d] * gamma->data[d];
                    }
                }
                break;
            }
            case AUTOGRAD_CONV2D: {
                ObjTensor* X = node->prev1;
                ObjTensor* W = node->prev2;
                ObjTensor* bias = node->prev3;
                int64_t stride = node->intParam1 > 0 ? node->intParam1 : 1;
                int64_t padding = node->intParam2;
                if (bias && bias->requiresGrad && node->grad && W) {
                    ensureGrad(bias);
                    int64_t N = (X && X->ndim == 4) ? X->shape[0] : 1;
                    int64_t C_out = W->shape[0];
                    int64_t H_out = node->ndim == 4 ? node->shape[2] : 1;
                    int64_t W_out = node->ndim == 4 ? node->shape[3] : 1;
                    for (int64_t b = 0; b < N; b++) {
                        for (int64_t co = 0; co < C_out; co++) {
                            for (int64_t oh = 0; oh < H_out; oh++) {
                                for (int64_t ow = 0; ow < W_out; ow++) {
                                    int64_t out_idx = ((b * C_out + co) * H_out + oh) * W_out + ow;
                                    bias->grad->data[co] += node->grad->data[out_idx];
                                }
                            }
                        }
                    }
                }
                if (W && W->requiresGrad && X && node->grad) {
                    ensureGrad(W);
                    int64_t N = (X->ndim == 4) ? X->shape[0] : 1;
                    int64_t C_in = (X->ndim == 4) ? X->shape[1] : 1;
                    int64_t H = (X->ndim == 4) ? X->shape[2] : X->shape[0];
                    int64_t W_in = (X->ndim == 4) ? X->shape[3] : X->shape[1];
                    int64_t C_out = W->shape[0];
                    int64_t K = W->shape[2];
                    int64_t H_out = node->ndim == 4 ? node->shape[2] : 1;
                    int64_t W_out = node->ndim == 4 ? node->shape[3] : 1;
                    for (int64_t b = 0; b < N; b++) {
                        for (int64_t co = 0; co < C_out; co++) {
                            for (int64_t oh = 0; oh < H_out; oh++) {
                                for (int64_t ow = 0; ow < W_out; ow++) {
                                    int64_t out_idx = ((b * C_out + co) * H_out + oh) * W_out + ow;
                                    double g = node->grad->data[out_idx];
                                    int64_t h_start = oh * stride - padding;
                                    int64_t w_start = ow * stride - padding;
                                    for (int64_t ci = 0; ci < C_in; ci++) {
                                        for (int64_t kh = 0; kh < K; kh++) {
                                            int64_t ih = h_start + kh;
                                            if (ih < 0 || ih >= H) continue;
                                            for (int64_t kw = 0; kw < K; kw++) {
                                                int64_t iw = w_start + kw;
                                                if (iw < 0 || iw >= W_in) continue;
                                                int64_t in_idx = ((b * C_in + ci) * H + ih) * W_in + iw;
                                                int64_t w_idx = ((co * C_in + ci) * K + kh) * K + kw;
                                                W->grad->data[w_idx] += g * X->data[in_idx];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_TRANSPOSE: {
                if (node->prev1 && node->prev1->requiresGrad && node->grad) {
                    ensureGrad(node->prev1);
                    int64_t rows = node->shape[0], cols = node->shape[1];
                    for (int64_t r = 0; r < rows; r++) {
                        for (int64_t c = 0; c < cols; c++) {
                            node->prev1->grad->data[c * rows + r] += node->grad->data[r * cols + c];
                        }
                    }
                }
                break;
            }
            default:
                break;
        }
    }

    for (int k = 0; k < list.count; k++) {
        pop();
    }

    if (list.items) free(list.items);
    if (list.visited) free(list.visited);
}