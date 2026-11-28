#include "rudy/ai/autograd.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/ai_quant_stream.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


static void ensureGrad(ObjTensor* t) {
    if (t == NULL) return;
    if (t->grad == NULL) {
        push(OBJ_VAL(t));
        if (t->onGpu && cudaAutogradIsAvailable()) {
            t->grad = tensorZerosGpu(t->ndim, t->shape);
        } else {
            t->grad = tensorZeros(t->ndim, t->shape);
        }
        pop();
        gcWriteBarrier((Obj*)t, OBJ_VAL(t->grad));
    }
}

void autogradZeroGrad(ObjTensor* tensor) {
    if (tensor == NULL || tensor->grad == NULL) return;
    if (tensor->grad->onGpu && tensor->grad->gpuPointer != NULL && cudaAutogradIsAvailable()) {
        cudaAutogradMemset(tensor->grad->gpuPointer, 0, (size_t)tensor->grad->totalElements * sizeof(double));
        if (tensor->grad->data != NULL) {
            FREE_ARRAY(double, tensor->grad->data, tensor->grad->totalElements > 0 ? tensor->grad->totalElements : 1);
            tensor->grad->data = NULL;
        }
        return;
    }
    if (tensor->grad->data != NULL) {
        for (int64_t i = 0; i < tensor->grad->totalElements; i++) {
            tensor->grad->data[i] = 0.0;
        }
    }
}

void autogradAccumulateGrad(ObjTensor* target, const double* gradData, int64_t count) {
    if (target == NULL || !target->requiresGrad || gradData == NULL) return;
    ensureGrad(target);
    if (target->grad->onGpu && target->grad->data == NULL) {
        cudaTensorSyncToHost(target->grad);
    }
    if (target->grad->data != NULL) {
        if (target->totalElements == count) {
            for (int64_t i = 0; i < count; i++) {
                target->grad->data[i] += gradData[i];
            }
        } else if (target->totalElements > 0 && count % target->totalElements == 0) {
            int64_t T = target->totalElements;
            for (int64_t i = 0; i < count; i++) {
                target->grad->data[i % T] += gradData[i];
            }
        } else {
            int64_t n = target->totalElements < count ? target->totalElements : count;
            for (int64_t i = 0; i < n; i++) {
                target->grad->data[i] += gradData[i];
            }
        }
        if (target->grad->onGpu && target->grad->gpuPointer != NULL) {
            cudaTensorSyncToDevice(target->grad);
        }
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

static inline void syncHostData(ObjTensor* t) {
    if (t != NULL && t->onGpu && cudaAutogradIsAvailable()) {
        cudaTensorSyncToHost(t);
    }
}

static inline void syncHostGrad(ObjTensor* t) {
    if (t != NULL && t->grad != NULL && t->grad->onGpu && cudaAutogradIsAvailable()) {
        cudaTensorSyncToHost(t->grad);
    }
}

static inline void ensureHostGrad(ObjTensor* t) {
    if (t == NULL) return;
    ensureGrad(t);
    if (t->grad != NULL && t->grad->onGpu && t->grad->data == NULL && cudaAutogradIsAvailable()) {
        cudaTensorSyncToHost(t->grad);
    }
}

static inline void syncDeviceGrad(ObjTensor* t) {
    if (t != NULL && t->grad != NULL && t->grad->onGpu && cudaAutogradIsAvailable()) {
        if (t->grad->gpuPointer == NULL) cudaTensorEnsureGpuBuffer(t->grad);
        if (t->grad->gpuPointer != NULL && t->grad->data != NULL) cudaTensorSyncToDevice(t->grad);
    }
}

void autogradBackward(ObjTensor* root) {
    if (root == NULL || !root->requiresGrad) return;

    ensureGrad(root);
    if (root->grad->onGpu && root->grad->gpuPointer != NULL && cudaAutogradIsAvailable()) {
        int64_t n = root->grad->totalElements;
        if (n == 1) {
            double one = 1.0;
            cudaAutogradMemcpyH2D(root->grad->gpuPointer, &one, sizeof(double));
        } else {
            double ones[64];
            if (n <= 64) {
                for (int64_t i = 0; i < n; i++) ones[i] = 1.0;
                cudaAutogradMemcpyH2D(root->grad->gpuPointer, ones, (size_t)n * sizeof(double));
            } else {
                double* h_ones = (double*)malloc(sizeof(double) * n);
                if (h_ones) {
                    for (int64_t i = 0; i < n; i++) h_ones[i] = 1.0;
                    cudaAutogradMemcpyH2D(root->grad->gpuPointer, h_ones, (size_t)n * sizeof(double));
                    free(h_ones);
                }
            }
        }
    }
    if (root->grad->data != NULL) {
        for (int64_t i = 0; i < root->grad->totalElements; i++) {
            root->grad->data[i] = 1.0;
        }
    }

    TensorList list = {NULL, 0, 0, NULL, 0, 0};
    buildTopo(root, &list);

    for (int i = 0; i < list.count; i++) {
        push(OBJ_VAL(list.items[i]));
    }

    for (int i = list.count - 1; i >= 0; i--) {
        ObjTensor* node = list.items[i];
        if (node == NULL || node->grad == NULL || node->op == AUTOGRAD_NONE) {
            continue;
        }

        // For operations that don't have dedicated CUDA kernels, ensure host buffers
        if (node->op != AUTOGRAD_MATMUL &&
            node->op != AUTOGRAD_CROSS_ENTROPY &&
            node->op != AUTOGRAD_EMBEDDING &&
            node->op != AUTOGRAD_RMSNORM &&
            node->op != AUTOGRAD_LAYERNORM &&
            node->op != AUTOGRAD_TRANSPOSE &&
            node->op != AUTOGRAD_RESHAPE) {
            syncHostGrad(node);
            if (node->prev1) {
                syncHostData(node->prev1);
                if (node->prev1->requiresGrad) ensureHostGrad(node->prev1);
            }
            if (node->prev2) {
                syncHostData(node->prev2);
                if (node->prev2->requiresGrad) ensureHostGrad(node->prev2);
            }
            if (node->prev3) {
                syncHostData(node->prev3);
                if (node->prev3->requiresGrad) ensureHostGrad(node->prev3);
            }
            syncHostData(node);
        }

        switch (node->op) {
            case AUTOGRAD_TERNARY_STE: {
                autogradBackwardTernarySTE(node);
                break;
            }
            case AUTOGRAD_ADD: {
                if (node->prev1) autogradAccumulateGrad(node->prev1, node->grad->data, node->grad->totalElements);
                if (node->prev2) autogradAccumulateGrad(node->prev2, node->grad->data, node->grad->totalElements);
                break;
            }
            case AUTOGRAD_SUB: {
                if (node->prev1) autogradAccumulateGrad(node->prev1, node->grad->data, node->grad->totalElements);
                if (node->prev2 && node->prev2->requiresGrad) {
                    ensureHostGrad(node->prev2);
                    int64_t n2 = node->prev2->totalElements;
                    int64_t nG = node->grad->totalElements;
                    if (n2 == 1 && nG > 1) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < nG; k++) acc -= node->grad->data[k];
                        node->prev2->grad->data[0] += acc;
                    } else if (n2 > 0 && nG % n2 == 0) {
                        for (int64_t k = 0; k < nG; k++) node->prev2->grad->data[k % n2] -= node->grad->data[k];
                    } else {
                        int64_t n = n2 < nG ? n2 : nG;
                        for (int64_t k = 0; k < n; k++) node->prev2->grad->data[k] -= node->grad->data[k];
                    }
                }
                break;
            }
            case AUTOGRAD_MUL: {
                if (node->prev1 && node->prev1->requiresGrad && node->prev2) {
                    ensureHostGrad(node->prev1);
                    int64_t n1 = node->prev1->totalElements;
                    int64_t n2 = node->prev2->totalElements;
                    if (n2 > 0) {
                        for (int64_t k = 0; k < n1; k++) {
                            double g = (k < node->grad->totalElements) ? node->grad->data[k] : 0.0;
                            node->prev1->grad->data[k] += g * node->prev2->data[k % n2];
                        }
                    }
                }
                if (node->prev2 && node->prev2->requiresGrad && node->prev1) {
                    ensureHostGrad(node->prev2);
                    int64_t n1 = node->prev1->totalElements;
                    int64_t n2 = node->prev2->totalElements;
                    int64_t nG = node->grad->totalElements;
                    if (n2 == 1 && n1 > 1) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < n1; k++) {
                            double g = (k < nG) ? node->grad->data[k] : 0.0;
                            acc += g * node->prev1->data[k];
                        }
                        node->prev2->grad->data[0] += acc;
                    } else if (n2 > 0 && nG % n2 == 0) {
                        for (int64_t k = 0; k < nG; k++) {
                            double v1 = (n1 > 0) ? node->prev1->data[k % n1] : 0.0;
                            node->prev2->grad->data[k % n2] += node->grad->data[k] * v1;
                        }
                    } else if (n2 > 0) {
                        int64_t n = n2 < n1 ? n2 : n1;
                        for (int64_t k = 0; k < n; k++) {
                            double g = (k < nG) ? node->grad->data[k] : 0.0;
                            node->prev2->grad->data[k] += g * node->prev1->data[k];
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_DIV: {
                if (node->prev1 && node->prev1->requiresGrad && node->prev2) {
                    ensureHostGrad(node->prev1);
                    int64_t n1 = node->prev1->totalElements;
                    int64_t n2 = node->prev2->totalElements;
                    if (n2 > 0) {
                        for (int64_t k = 0; k < n1; k++) {
                            double denom = node->prev2->data[k % n2];
                            if (denom != 0.0) {
                                double g = (k < node->grad->totalElements) ? node->grad->data[k] : 0.0;
                                node->prev1->grad->data[k] += g / denom;
                            }
                        }
                    }
                }
                if (node->prev2 && node->prev2->requiresGrad && node->prev1) {
                    ensureHostGrad(node->prev2);
                    int64_t n1 = node->prev1->totalElements;
                    int64_t n2 = node->prev2->totalElements;
                    int64_t nG = node->grad->totalElements;
                    if (n2 == 1 && n1 > 1) {
                        double denom = node->prev2->data[0];
                        if (denom != 0.0) {
                            double acc = 0.0;
                            for (int64_t k = 0; k < n1; k++) {
                                double g = (k < nG) ? node->grad->data[k] : 0.0;
                                acc -= g * node->prev1->data[k] / (denom * denom);
                            }
                            node->prev2->grad->data[0] += acc;
                        }
                    } else if (n2 > 0 && nG % n2 == 0) {
                        for (int64_t k = 0; k < nG; k++) {
                            double denom = node->prev2->data[k % n2];
                            if (denom != 0.0) {
                                double v1 = (n1 > 0) ? node->prev1->data[k % n1] : 0.0;
                                node->prev2->grad->data[k % n2] -= node->grad->data[k] * v1 / (denom * denom);
                            }
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_MATMUL: {
                ObjTensor* A = node->prev1;
                ObjTensor* B = node->prev2;
                ObjTensor* bias = node->prev3;
                if (A && B && A->ndim == 2 && B->ndim == 2) {
                    int64_t M = A->shape[0];
                    int64_t K = A->shape[1];
                    int64_t N = B->shape[1];
                    cudaAutogradResidentPin3(node, A, B); /* P2-2c residency pin */
                    if ((node->onGpu || A->onGpu || B->onGpu) && cudaAutogradIsAvailable()) {
                        if (A->requiresGrad) ensureGrad(A);
                        if (B->requiresGrad) ensureGrad(B);
                        if (bias && bias->requiresGrad) ensureGrad(bias);
                        if (cudaLinearBackward(A, B, node->grad,
                                               A->requiresGrad ? A->grad : NULL,
                                               B->requiresGrad ? B->grad : NULL,
                                               (bias && bias->requiresGrad) ? bias->grad : NULL)) {
                            break;
                        }
                    }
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
                    ensureHostGrad(node->prev1);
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
                    cudaAutogradResidentPin2(node->prev1, node); /* P2-2c residency pin */
                    if ((node->onGpu || node->prev1->onGpu) && cudaAutogradIsAvailable()) {
                        cudaActivationBackward(node->prev1, node->grad, node->prev1->grad, 0);
                        break;
                    }
                    ensureHostGrad(node->prev1);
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
                    cudaAutogradResidentPin2(node->prev1, node); /* P2-2c residency pin */
                    if ((node->onGpu || node->prev1->onGpu) && cudaAutogradIsAvailable()) {
                        cudaActivationBackward(node->prev1, node->grad, node->prev1->grad, 3);
                        break;
                    }
                    ensureHostGrad(node->prev1);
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
                    cudaAutogradResidentPin2(node->prev1, node); /* P2-2c residency pin */
                    if ((node->onGpu || node->prev1->onGpu) && cudaAutogradIsAvailable()) {
                        cudaActivationBackward(node->prev1, node->grad, node->prev1->grad, 4);
                        break;
                    }
                    ensureHostGrad(node->prev1);
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        double th = node->data[k];
                        node->prev1->grad->data[k] += node->grad->data[k] * (1.0 - th * th);
                    }
                }
                break;
            }
            case AUTOGRAD_SUM: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureHostGrad(node->prev1);
                    double g = node->grad->data[0];
                    for (int64_t k = 0; k < node->prev1->totalElements; k++) {
                        node->prev1->grad->data[k] += g;
                    }
                }
                break;
            }
            case AUTOGRAD_MEAN: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureHostGrad(node->prev1);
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
                    ensureHostGrad(pred);
                    syncHostData(pred);
                    syncHostData(target);
                    int64_t count = pred->totalElements;
                    double g = (node->grad && node->grad->data) ? node->grad->data[0] : 1.0;
                    double factor = 2.0 * g / (double)(count > 0 ? count : 1);
                    const double* pData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
                    const double* tData = target ? (target->data ? target->data : tensorGetDataOrDequant(target)) : NULL;
                    if (pData != NULL) {
                        for (int64_t k = 0; k < count; k++) {
                            double t = (tData && k < target->totalElements) ? tData[k] : 0.0;
                            pred->grad->data[k] += factor * (pData[k] - t);
                        }
                    }
                    syncDeviceGrad(pred);
                }
                break;
            }
            case AUTOGRAD_SOFTMAX: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureHostGrad(node->prev1);
                    if (node->ndim==2 && node->onGpu &&
                        node->grad && node->grad->onGpu &&
                        cudaSoftmaxRowsBackward(node,node->grad,node->prev1->grad))
                        break; /* Native CUDA row softmax gradient accumulated */
                    if (node->ndim == 2) {
                        int64_t rows = node->shape[0];
                        int64_t cols = node->shape[1];
                        for (int64_t r = 0; r < rows; r++) {
                            double dot = 0.0;
                            for (int64_t c = 0; c < cols; c++) {
                                int64_t idx = r * cols + c;
                                dot += node->grad->data[idx] * node->data[idx];
                            }
                            for (int64_t c = 0; c < cols; c++) {
                                int64_t idx = r * cols + c;
                                double g = node->data[idx] * (node->grad->data[idx] - dot);
                                if (!isfinite(g)) g = 0.0;
                                if (g > 1000.0) g = 1000.0;
                                else if (g < -1000.0) g = -1000.0;
                                node->prev1->grad->data[idx] += g;
                            }
                        }
                    } else {
                        double dot = 0.0;
                        for (int64_t k = 0; k < node->totalElements; k++) {
                            dot += node->grad->data[k] * node->data[k];
                        }
                        for (int64_t k = 0; k < node->totalElements; k++) {
                            double g = node->data[k] * (node->grad->data[k] - dot);
                            if (!isfinite(g)) g = 0.0;
                            if (g > 1000.0) g = 1000.0;
                            else if (g < -1000.0) g = -1000.0;
                            node->prev1->grad->data[k] += g;
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_CROSS_ENTROPY: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureGrad(pred);
                    cudaAutogradResidentPin2(node, pred); /* P2-2c residency pin */
                    if ((node->onGpu || pred->onGpu || (target && target->onGpu)) &&
                        cudaAutogradIsAvailable() && pred->ndim == 2 && target && target->ndim == 1) {
                        cudaCrossEntropyBackward(pred, target, node->grad, pred->grad);
                        break;
                    }
                    double g = node->grad->data[0];
                    if (pred->ndim == 2 && target && target->ndim == 1 && pred->shape[0] == target->shape[0]) {
                        int64_t seq = pred->shape[0];
                        int64_t vocab = pred->shape[1];
                        for (int64_t r = 0; r < seq; r++) {
                            int64_t c = (int64_t)target->data[r];
                            if (c < 0) c = 0;
                            if (c >= vocab) c = vocab - 1;
                            double maxVal = -1e30;
                            for (int64_t k = 0; k < vocab; k++) {
                                if (pred->data[r * vocab + k] > maxVal) maxVal = pred->data[r * vocab + k];
                            }
                            double sumExp = 0.0;
                            for (int64_t k = 0; k < vocab; k++) {
                                sumExp += exp(pred->data[r * vocab + k] - maxVal);
                            }
                            double invSum = sumExp > 0.0 ? (1.0 / sumExp) : 1.0;
                            for (int64_t k = 0; k < vocab; k++) {
                                double p = exp(pred->data[r * vocab + k] - maxVal) * invSum;
                                double t = (k == c) ? 1.0 : 0.0;
                                double grad_val = g * (p - t) / (double)(seq > 0 ? seq : 1);
                                if (!isfinite(grad_val)) grad_val = 0.0;
                                pred->grad->data[r * vocab + k] += grad_val;
                            }
                        }
                    } else if (pred->ndim == 2 && target && target->ndim == 2 && pred->shape[0] == target->shape[0] && pred->shape[1] == target->shape[1]) {
                        int64_t seq = pred->shape[0];
                        int64_t vocab = pred->shape[1];
                        for (int64_t r = 0; r < seq; r++) {
                            double maxVal = -1e30;
                            for (int64_t k = 0; k < vocab; k++) {
                                if (pred->data[r * vocab + k] > maxVal) maxVal = pred->data[r * vocab + k];
                            }
                            double sumExp = 0.0;
                            for (int64_t k = 0; k < vocab; k++) {
                                sumExp += exp(pred->data[r * vocab + k] - maxVal);
                            }
                            double invSum = sumExp > 0.0 ? (1.0 / sumExp) : 1.0;
                            for (int64_t k = 0; k < vocab; k++) {
                                double p = exp(pred->data[r * vocab + k] - maxVal) * invSum;
                                double t = target->data[r * vocab + k];
                                double grad_val = g * (p - t) / (double)(seq > 0 ? seq : 1);
                                if (!isfinite(grad_val)) grad_val = 0.0;
                                pred->grad->data[r * vocab + k] += grad_val;
                            }
                        }
                    } else {
                        int64_t count = pred->totalElements;
                        double maxVal = -1e30;
                        for (int64_t k = 0; k < count; k++) {
                            if (pred->data[k] > maxVal) maxVal = pred->data[k];
                        }
                        double sumExp = 0.0;
                        for (int64_t k = 0; k < count; k++) {
                            sumExp += exp(pred->data[k] - maxVal);
                        }
                        double invSum = sumExp > 0.0 ? (1.0 / sumExp) : 1.0;
                        for (int64_t k = 0; k < count; k++) {
                            double p = exp(pred->data[k] - maxVal) * invSum;
                            double t = (target && k < target->totalElements) ? target->data[k] : 0.0;
                            double grad_val = g * (p - t) / (double)(count > 0 ? count : 1);
                            if (!isfinite(grad_val)) grad_val = 0.0;
                            pred->grad->data[k] += grad_val;
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_BCE_LOSS: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureHostGrad(pred);
                    syncHostData(pred);
                    syncHostData(target);
                    int64_t count = pred->totalElements;
                    double g = (node->grad && node->grad->data) ? node->grad->data[0] : 1.0;
                    const double* pData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
                    const double* tData = target ? (target->data ? target->data : tensorGetDataOrDequant(target)) : NULL;
                    if (pData != NULL) {
                        for (int64_t k = 0; k < count; k++) {
                            double p = pData[k];
                            if (p < 1e-12) p = 1e-12;
                            if (p > 1.0 - 1e-12) p = 1.0 - 1e-12;
                            double t = (tData && k < target->totalElements) ? tData[k] : 0.0;
                            double grad_val = g * (p - t) / (double)(count > 0 ? count : 1);
                            if (!isfinite(grad_val)) grad_val = 0.0;
                            pred->grad->data[k] += grad_val;
                        }
                    }
                    syncDeviceGrad(pred);
                }
                break;
            }
            case AUTOGRAD_SMOOTH_L1_LOSS: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureHostGrad(pred);
                    syncHostData(pred);
                    syncHostData(target);
                    int64_t count = pred->totalElements < (target ? target->totalElements : pred->totalElements)
                                  ? pred->totalElements : (target ? target->totalElements : pred->totalElements);
                    double g = (node->grad && node->grad->data) ? node->grad->data[0] : 1.0;
                    double beta = node->scalarParam > 0.0 ? node->scalarParam : 1.0;
                    double invN = count > 0 ? (g / (double)count) : 0.0;
                    const double* pData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
                    const double* tData = target ? (target->data ? target->data : tensorGetDataOrDequant(target)) : NULL;
                    if (pData != NULL) {
                        for (int64_t k = 0; k < count; k++) {
                            double t = (tData && k < target->totalElements) ? tData[k] : 0.0;
                            double diff = pData[k] - t;
                            double dL;
                            if (fabs(diff) < beta) {
                                dL = diff / beta;
                            } else {
                                dL = (diff > 0.0) ? 1.0 : -1.0;
                            }
                            double grad_val = dL * invN;
                            if (!isfinite(grad_val)) grad_val = 0.0;
                            pred->grad->data[k] += grad_val;
                        }
                    }
                    syncDeviceGrad(pred);
                }
                break;
            }
            case AUTOGRAD_KL_DIV_LOSS: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureHostGrad(pred);
                    syncHostData(pred);
                    syncHostData(target);
                    int64_t count = pred->totalElements < (target ? target->totalElements : pred->totalElements)
                                  ? pred->totalElements : (target ? target->totalElements : pred->totalElements);
                    double g = (node->grad && node->grad->data) ? node->grad->data[0] : 1.0;
                    double invN = count > 0 ? (g / (double)count) : 0.0;
                    const double* tData = target ? (target->data ? target->data : tensorGetDataOrDequant(target)) : NULL;
                    for (int64_t k = 0; k < count; k++) {
                        double y = (tData && k < target->totalElements) ? tData[k] : 0.0;
                        double grad_val = -y * invN;
                        if (!isfinite(grad_val)) grad_val = 0.0;
                        pred->grad->data[k] += grad_val;
                    }
                    syncDeviceGrad(pred);
                }
                break;
            }
            case AUTOGRAD_NLL_LOSS: {
                ObjTensor* pred = node->prev1;
                ObjTensor* target = node->prev2;
                if (pred && pred->requiresGrad) {
                    ensureHostGrad(pred);
                    syncHostData(pred);
                    syncHostData(target);
                    int64_t N = pred->ndim >= 2 ? pred->shape[0] : 1;
                    int64_t C = pred->ndim >= 2 ? pred->shape[1] : pred->totalElements;
                    double g = (node->grad && node->grad->data) ? node->grad->data[0] : 1.0;
                    double invN = N > 0 ? (g / (double)N) : 0.0;
                    const double* tgData = target ? (target->data ? target->data : tensorGetDataOrDequant(target)) : NULL;
                    for (int64_t ri = 0; ri < N; ri++) {
                        int64_t c = (tgData && ri < target->totalElements) ? (int64_t)tgData[ri] : 0;
                        if (c >= 0 && c < C) {
                            pred->grad->data[ri * C + c] -= invN;
                        }
                    }
                    syncDeviceGrad(pred);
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
                        double denom = val;
                        if (denom > -1e-4 && denom < 1e-4) {
                            denom = (denom >= 0.0) ? 1e-4 : -1e-4;
                        }
                        double g = node->grad->data[k] / denom;
                        if (!isfinite(g)) g = 0.0;
                        if (g > 1000.0) g = 1000.0;
                        else if (g < -1000.0) g = -1000.0;
                        node->prev1->grad->data[k] += g;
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
                    cudaAutogradResidentPin2(node->prev1, node); /* P2-2c residency pin */
                    if ((node->onGpu || node->prev1->onGpu) && cudaAutogradIsAvailable()) {
                        cudaActivationBackward(node->prev1, node->grad, node->prev1->grad, 1);
                        break;
                    }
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
                    ensureHostGrad(pred);
                    syncHostData(pred);
                    syncHostData(target);
                    int64_t count = pred->totalElements;
                    double g = (node->grad && node->grad->data) ? node->grad->data[0] : 1.0;
                    double scale = g / (double)(count > 0 ? count : 1);
                    const double* pData = pred->data ? pred->data : tensorGetDataOrDequant(pred);
                    const double* tData = target ? (target->data ? target->data : tensorGetDataOrDequant(target)) : NULL;
                    if (pData != NULL) {
                        for (int64_t k = 0; k < count; k++) {
                            double t = (tData && k < target->totalElements) ? tData[k] : 0.0;
                            double diff = pData[k] - t;
                            double sign = diff > 0.0 ? 1.0 : (diff < 0.0 ? -1.0 : 0.0);
                            pred->grad->data[k] += scale * sign;
                        }
                    }
                    syncDeviceGrad(pred);
                }
                break;
            }
            case AUTOGRAD_EMBEDDING: {
                ObjTensor* W = node->prev1;
                ObjTensor* idxTensor = node->prev2;
                int64_t D = (int64_t)node->intParam1;
                if (W && W->requiresGrad && idxTensor && node->grad) {
                    ensureGrad(W);
                    cudaAutogradResidentPin2(node, W); /* P2-2c residency pin */
                    if ((node->onGpu || W->onGpu) && cudaAutogradIsAvailable()) {
                        if (cudaEmbeddingBackward(node->grad, idxTensor, W->grad)) {
                            break;
                        }
                    }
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
            case AUTOGRAD_RMSNORM: {
                ObjTensor* X = node->prev1;
                ObjTensor* gamma = node->prev2;
                int64_t D = (int64_t)node->intParam1;
                cudaAutogradResidentPin3(node, X, gamma); /* P2-2c residency pin */
                if ((node->onGpu || (X && X->onGpu) || (gamma && gamma->onGpu)) && cudaAutogradIsAvailable()) {
                    if (gamma && gamma->requiresGrad) ensureGrad(gamma);
                    if (X && X->requiresGrad) ensureGrad(X);
                    if (cudaRMSNormBackward(X, gamma, node->grad,
                                            X && X->requiresGrad ? X->grad : NULL,
                                            gamma && gamma->requiresGrad ? gamma->grad : NULL,
                                            node->scalarParam)) {
                        break;
                    }
                }
                if (gamma && gamma->requiresGrad && node->grad && D > 0) {
                    ensureGrad(gamma);
                    int64_t batches = node->totalElements / D;
                    for (int64_t b = 0; b < batches; b++) {
                        for (int64_t d = 0; d < D; d++) gamma->grad->data[d] += node->grad->data[b * D + d];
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
            case AUTOGRAD_LAYERNORM: {
                ObjTensor* X = node->prev1;
                ObjTensor* gamma = node->prev2;
                ObjTensor* beta = node->prev3;
                int64_t D = (int64_t)node->intParam1;
                cudaAutogradResidentPin3(node, X, gamma); /* P2-2c residency pin */
                if (X && (node->onGpu || X->onGpu || (gamma && gamma->onGpu)) && cudaAutogradIsAvailable()) {
                    if (X->requiresGrad) ensureGrad(X);
                    if (gamma && gamma->requiresGrad) ensureGrad(gamma);
                    if (beta && beta->requiresGrad) ensureGrad(beta);
                    double eps = node->scalarParam > 0.0 ? node->scalarParam : 1e-5;
                    if (cudaLayerNormBackward(X, gamma, node->grad,
                                              X->requiresGrad ? X->grad : NULL,
                                              (gamma && gamma->requiresGrad) ? gamma->grad : NULL,
                                              (beta && beta->requiresGrad) ? beta->grad : NULL,
                                              eps)) {
                        break;
                    }
                }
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
                    if (node->grad->onGpu && node->prev1->grad->onGpu && cudaAutogradIsAvailable()) {
                        cudaTranspose(node->grad, node->prev1->grad);
                    } else {
                        syncHostGrad(node);
                        syncHostGrad(node->prev1);
                        if (node->grad->data && node->prev1->grad->data) {
                            int64_t rows = node->shape[0], cols = node->shape[1];
                            for (int64_t r = 0; r < rows; r++) {
                                for (int64_t c = 0; c < cols; c++) {
                                    node->prev1->grad->data[c * rows + r] += node->grad->data[r * cols + c];
                                }
                            }
                        }
                    }
                }
                break;
            }
            case AUTOGRAD_RESHAPE: {
                if (node->prev1 && node->prev1->requiresGrad && node->grad) {
                    ensureGrad(node->prev1);
                    if (node->grad->onGpu && node->prev1->grad->onGpu && cudaAutogradIsAvailable()) {
                        cudaAutogradMemcpyD2D(node->prev1->grad->gpuPointer, node->grad->gpuPointer, (size_t)node->grad->totalElements * sizeof(double));
                    } else {
                        syncHostGrad(node);
                        syncHostGrad(node->prev1);
                        if (node->grad->data && node->prev1->grad->data) {
                            int64_t n = node->grad->totalElements < node->prev1->grad->totalElements ? node->grad->totalElements : node->prev1->grad->totalElements;
                            for (int64_t k = 0; k < n; k++) {
                                node->prev1->grad->data[k] += node->grad->data[k];
                            }
                        }
                        if (node->prev1->grad->onGpu && node->prev1->grad->gpuPointer) {
                            cudaTensorSyncToDevice(node->prev1->grad);
                        }
                    }
                }
                break;
            }
            default:
                break;
        }

        if (node->op != AUTOGRAD_MATMUL &&
            node->op != AUTOGRAD_CROSS_ENTROPY &&
            node->op != AUTOGRAD_EMBEDDING &&
            node->op != AUTOGRAD_RMSNORM &&
            node->op != AUTOGRAD_LAYERNORM &&
            node->op != AUTOGRAD_TRANSPOSE &&
            node->op != AUTOGRAD_RESHAPE) {
            if (node->prev1 && node->prev1->requiresGrad) syncDeviceGrad(node->prev1);
            if (node->prev2 && node->prev2->requiresGrad) syncDeviceGrad(node->prev2);
            if (node->prev3 && node->prev3->requiresGrad) syncDeviceGrad(node->prev3);
            syncDeviceGrad(node);
        }
    }

    for (int k = 0; k < list.count; k++) {
        pop();
    }

    if (list.items) free(list.items);
    if (list.visited) free(list.visited);
}