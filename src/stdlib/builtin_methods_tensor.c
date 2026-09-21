#include "rudy/stdlib/builtin_internal.h"
#include "rudy/runtime/simd_vector.h"
#include "rudy/ai/torch_tensor_ops.h"
#include "rudy/ai/torch_ops.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/ai/ai_quant_stream.h"

bool callTensorMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_TENSOR(receiver)) {
        ObjTensor* t = AS_TENSOR(receiver);

        if (strcmp(methodName, "matmul") == 0) {
            if (argCount < 1 || !IS_TENSOR(args[0])) {
                runtimeError("matmul() requires a tensor argument.");
                return false;
            }
            ObjTensor* res = tensorMatmul(t, AS_TENSOR(args[0]));
            if (res == NULL) return false;
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "transpose") == 0 || strcmp(methodName, "T") == 0) {
            ObjTensor* res = tensorTranspose(t);
            if (res == NULL) return false;
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "sum") == 0) {
            *outResult = OBJ_VAL(autogradSum(t));
            return true;
        }

        if (strcmp(methodName, "mean") == 0) {
            *outResult = OBJ_VAL(autogradMean(t));
            return true;
        }

        if (strcmp(methodName, "max") == 0) {
            *outResult = FLOAT_VAL(tensorMax(t));
            return true;
        }

        if (strcmp(methodName, "min") == 0) {
            *outResult = FLOAT_VAL(tensorMin(t));
            return true;
        }

        if (strcmp(methodName, "shape") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < t->ndim; i++) listAppend(list, INT_VAL(t->shape[i]));
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "to_gpu") == 0 || strcmp(methodName, "cuda") == 0) {
            *outResult = OBJ_VAL(tensorToGpu(t));
            return true;
        }

        if (strcmp(methodName, "to_cpu") == 0 || strcmp(methodName, "cpu") == 0) {
            *outResult = OBJ_VAL(tensorToCpu(t));
            return true;
        }

        if (strcmp(methodName, "is_gpu") == 0 || strcmp(methodName, "is_cuda") == 0) {
            *outResult = BOOL_VAL(t->onGpu);
            return true;
        }

        if (strcmp(methodName, "relu") == 0) {
            *outResult = OBJ_VAL(tensorRelu(t));
            return true;
        }

        if (strcmp(methodName, "sigmoid") == 0) {
            *outResult = OBJ_VAL(tensorSigmoid(t));
            return true;
        }

        if (strcmp(methodName, "backward") == 0) {
            autogradBackward(t);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "zero_grad") == 0) {
            autogradZeroGrad(t);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "grad") == 0) {
            *outResult = t->grad != NULL ? OBJ_VAL(t->grad) : NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "item") == 0) {
            if (t->totalElements != 1) {
                runtimeError("only one element tensors can be converted to Python/Rudy scalars.");
                return false;
            }
            if (t->onGpu && cudaAutogradIsAvailable()) {
                cudaTensorSyncToHost(t);
            }
            const double* tData = t->data ? t->data : tensorGetDataOrDequant(t);
            *outResult = FLOAT_VAL(tData ? tData[0] : 0.0);
            return true;
        }

        if (strcmp(methodName, "tolist") == 0 || strcmp(methodName, "numpy") == 0 || strcmp(methodName, "data") == 0) {
            if (t->onGpu && cudaAutogradIsAvailable()) {
                cudaTensorSyncToHost(t);
            }
            const double* tData = t->data ? t->data : tensorGetDataOrDequant(t);
            ObjList* list = newList();
            push(OBJ_VAL(list));
            if (tData != NULL) {
                if (t->ndim == 2) {
                    int64_t rows = t->shape[0];
                    int64_t cols = t->shape[1];
                    for (int64_t r = 0; r < rows; r++) {
                        ObjList* row = newList();
                        push(OBJ_VAL(row));
                        for (int64_t c = 0; c < cols; c++) {
                            listAppend(row, FLOAT_VAL(tData[r * cols + c]));
                        }
                        pop();
                        listAppend(list, OBJ_VAL(row));
                    }
                } else {
                    for (int64_t i = 0; i < t->totalElements; i++) {
                        listAppend(list, FLOAT_VAL(tData[i]));
                    }
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "numel") == 0) {
            *outResult = INT_VAL(t->totalElements);
            return true;
        }

        if (strcmp(methodName, "dim") == 0 || strcmp(methodName, "ndim") == 0) {
            *outResult = INT_VAL(t->ndim);
            return true;
        }

        if (strcmp(methodName, "size") == 0) {
            if (argCount >= 1 && IS_INT(args[0])) {
                int d = (int)AS_INT(args[0]);
                if (d < 0) d = t->ndim + d;
                if (d >= 0 && d < t->ndim) {
                    *outResult = INT_VAL(t->shape[d]);
                    return true;
                }
                runtimeError("Dimension out of range.");
                return false;
            }
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < t->ndim; i++) listAppend(list, INT_VAL(t->shape[i]));
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "clone") == 0) {
            *outResult = OBJ_VAL(tensorClone(t));
            return true;
        }

        if (strcmp(methodName, "detach") == 0) {
            *outResult = OBJ_VAL(tensorDetach(t));
            return true;
        }

        if (strcmp(methodName, "clamp") == 0 || strcmp(methodName, "clip") == 0) {
            double minV = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : -1e9;
            double maxV = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e9;
            *outResult = OBJ_VAL(tensorClamp(t, minV, maxV));
            return true;
        }

        if (strcmp(methodName, "view") == 0 || strcmp(methodName, "reshape") == 0) {
            int ndim = 0;
            int64_t shape[8];
            if (argCount == 1 && IS_LIST(args[0])) {
                ObjList* l = AS_LIST(args[0]);
                ndim = l->items.count;
                for (int i = 0; i < ndim && i < 8; i++) shape[i] = (int64_t)AS_NUMBER(l->items.values[i]);
            } else {
                ndim = argCount < 8 ? argCount : 8;
                for (int i = 0; i < ndim; i++) shape[i] = (int64_t)AS_NUMBER(args[i]);
            }
            *outResult = OBJ_VAL(tensorReshape(t, ndim, shape));
            return true;
        }

        if (strcmp(methodName, "flatten") == 0) {
            int startDim = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
            *outResult = OBJ_VAL(tensorFlatten(t, startDim));
            return true;
        }

        if (strcmp(methodName, "squeeze") == 0) {
            int dim = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : -1;
            *outResult = OBJ_VAL(tensorSqueeze(t, dim));
            return true;
        }

        if (strcmp(methodName, "unsqueeze") == 0) {
            int dim = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
            *outResult = OBJ_VAL(tensorUnsqueeze(t, dim));
            return true;
        }

        if (strcmp(methodName, "row") == 0) {
            if (argCount < 1 || !IS_NUMBER(args[0])) {
                runtimeError("tensor.row(index) requires an integer index.");
                return false;
            }
            if (t->onGpu && cudaAutogradIsAvailable()) {
                cudaTensorSyncToHost(t);
            }
            const double* tData = t->data ? t->data : tensorGetDataOrDequant(t);
            int64_t r = (int64_t)AS_NUMBER(args[0]);
            if (t->ndim == 2) {
                int64_t rows = t->shape[0];
                int64_t cols = t->shape[1];
                if (r < 0) r += rows;
                if (r < 0 || r >= rows) {
                    runtimeError("Row index out of bounds.");
                    return false;
                }
                int64_t outShape[] = {cols};
                ObjTensor* out = newTensor(1, outShape);
                if (tData && out->data) memcpy(out->data, tData + r * cols, (size_t)cols * sizeof(double));
                *outResult = OBJ_VAL(out);
                return true;
            } else if (t->ndim == 1) {
                *outResult = OBJ_VAL(t);
                return true;
            }
            runtimeError("tensor.row() requires a 1D or 2D tensor.");
            return false;
        }

        if (strcmp(methodName, "get_at") == 0 || strcmp(methodName, "get") == 0) {
            if (t->onGpu && cudaAutogradIsAvailable()) {
                cudaTensorSyncToHost(t);
            }
            const double* tData = t->data ? t->data : tensorGetDataOrDequant(t);
            if (argCount == 1 && IS_NUMBER(args[0])) {
                int64_t idx = (int64_t)AS_NUMBER(args[0]);
                if (idx < 0) idx += t->totalElements;
                if (idx >= 0 && idx < t->totalElements) {
                    *outResult = FLOAT_VAL(tData ? tData[idx] : 0.0);
                    return true;
                }
            } else if (argCount >= 2 && IS_NUMBER(args[0]) && IS_NUMBER(args[1]) && t->ndim == 2) {
                int64_t r = (int64_t)AS_NUMBER(args[0]);
                int64_t c = (int64_t)AS_NUMBER(args[1]);
                if (r < 0) r += t->shape[0];
                if (c < 0) c += t->shape[1];
                if (r >= 0 && r < t->shape[0] && c >= 0 && c < t->shape[1]) {
                    *outResult = FLOAT_VAL(tData ? tData[r * t->shape[1] + c] : 0.0);
                    return true;
                }
            }
            *outResult = FLOAT_VAL(0.0);
            return true;
        }

        if (strcmp(methodName, "set_at") == 0 || strcmp(methodName, "set") == 0) {
            if (argCount == 2 && IS_NUMBER(args[0]) && IS_NUMBER(args[1])) {
                int64_t idx = (int64_t)AS_NUMBER(args[0]);
                if (idx < 0) idx += t->totalElements;
                if (idx >= 0 && idx < t->totalElements) {
                    t->data[idx] = AS_NUMBER(args[1]);
                    *outResult = NONE_VAL;
                    return true;
                }
            } else if (argCount >= 3 && IS_NUMBER(args[0]) && IS_NUMBER(args[1]) && IS_NUMBER(args[2]) && t->ndim == 2) {
                int64_t r = (int64_t)AS_NUMBER(args[0]);
                int64_t c = (int64_t)AS_NUMBER(args[1]);
                if (r < 0) r += t->shape[0];
                if (c < 0) c += t->shape[1];
                if (r >= 0 && r < t->shape[0] && c >= 0 && c < t->shape[1]) {
                    t->data[r * t->shape[1] + c] = AS_NUMBER(args[2]);
                    *outResult = NONE_VAL;
                    return true;
                }
            }
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "norm") == 0) {
            double p = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 2.0;
            *outResult = FLOAT_VAL(tensorNorm(t, p));
            return true;
        }

        if (strcmp(methodName, "t") == 0 || strcmp(methodName, "transpose") == 0) {
            *outResult = OBJ_VAL(tensorTranspose(t));
            return true;
        }

        if (strcmp(methodName, "softmax") == 0) {
            int dim = (argCount >= 1 && IS_NUMBER(args[0])) ? (int)AS_NUMBER(args[0]) : -1;
            *outResult = OBJ_VAL(autogradSoftmax(t, dim));
            return true;
        }

        if (strcmp(methodName, "relu") == 0) { *outResult = OBJ_VAL(autogradReLU(t)); return true; }
        if (strcmp(methodName, "sigmoid") == 0) { *outResult = OBJ_VAL(autogradSigmoid(t)); return true; }
        if (strcmp(methodName, "gelu") == 0) { *outResult = OBJ_VAL(autogradGELU(t)); return true; }

        if (strcmp(methodName, "to") == 0) {
            if (argCount >= 1) {
                const char* target = NULL;
                if (IS_STRING(args[0])) {
                    target = AS_CSTRING(args[0]);
                } else if (IS_DICT(args[0])) {
                    Value dtVal;
                    if (dictGetByCString(AS_DICT(args[0]), "device_type", &dtVal) && IS_STRING(dtVal)) {
                        target = AS_CSTRING(dtVal);
                    }
                }
                if (target != NULL) {
                    if (strstr(target, "cuda") || strstr(target, "gpu")) {
                        *outResult = OBJ_VAL(tensorToGpu(t));
                        return true;
                    } else if (strstr(target, "cpu")) {
                        *outResult = OBJ_VAL(tensorToCpu(t));
                        return true;
                    }
                }
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "device") == 0) {
            const char* dName = t->onGpu ? "cuda:0" : "cpu";
            *outResult = OBJ_VAL(copyString(dName, (int)strlen(dName)));
            return true;
        }

        if (strcmp(methodName, "exp") == 0) { *outResult = OBJ_VAL(autogradExp(t)); return true; }
        if (strcmp(methodName, "log") == 0) { *outResult = OBJ_VAL(autogradLog(t)); return true; }
        if (strcmp(methodName, "sqrt") == 0) { *outResult = OBJ_VAL(autogradSqrt(t)); return true; }
        if (strcmp(methodName, "abs") == 0) { *outResult = OBJ_VAL(autogradAbs(t)); return true; }
        if (strcmp(methodName, "sin") == 0) { *outResult = OBJ_VAL(autogradSin(t)); return true; }
        if (strcmp(methodName, "cos") == 0) { *outResult = OBJ_VAL(autogradCos(t)); return true; }
        if (strcmp(methodName, "tanh") == 0) { *outResult = OBJ_VAL(autogradTanh(t)); return true; }

        if (strcmp(methodName, "requires_grad_") == 0) {
            t->requiresGrad = (argCount >= 1 && IS_BOOL(args[0])) ? AS_BOOL(args[0]) : true;
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "requires_grad") == 0 || strcmp(methodName, "requiresGrad") == 0) {
            if (argCount >= 1 && IS_BOOL(args[0])) {
                t->requiresGrad = AS_BOOL(args[0]);
            }
            *outResult = BOOL_VAL(t->requiresGrad);
            return true;
        }

        if (strcmp(methodName, "add") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) { *outResult = OBJ_VAL(autogradAdd(t, AS_TENSOR(args[0]))); return true; }
            if (IS_NUMBER(args[0])) {
                double s = AS_NUMBER(args[0]);
                ObjTensor* out = newTensor(t->ndim, t->shape);
                for (int64_t i = 0; i < t->totalElements; i++) out->data[i] = t->data[i] + s;
                *outResult = OBJ_VAL(out);
                return true;
            }
            return false;
        }

        if (strcmp(methodName, "sub") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) { *outResult = OBJ_VAL(autogradSub(t, AS_TENSOR(args[0]))); return true; }
            if (IS_NUMBER(args[0])) {
                double s = AS_NUMBER(args[0]);
                ObjTensor* out = newTensor(t->ndim, t->shape);
                for (int64_t i = 0; i < t->totalElements; i++) out->data[i] = t->data[i] - s;
                *outResult = OBJ_VAL(out);
                return true;
            }
            return false;
        }

        if (strcmp(methodName, "mul") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) { *outResult = OBJ_VAL(autogradMul(t, AS_TENSOR(args[0]))); return true; }
            if (IS_NUMBER(args[0])) {
                ObjTensor* out = newTensor(t->ndim, t->shape);
                simdVectorScale(t->data, AS_NUMBER(args[0]), out->data, (size_t)t->totalElements);
                *outResult = OBJ_VAL(out);
                return true;
            }
            return false;
        }

        if (strcmp(methodName, "div") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) { *outResult = OBJ_VAL(autogradDiv(t, AS_TENSOR(args[0]))); return true; }
            if (IS_NUMBER(args[0])) {
                double s = AS_NUMBER(args[0]);
                double inv = fabs(s) > 1e-15 ? (1.0 / s) : 0.0;
                ObjTensor* out = newTensor(t->ndim, t->shape);
                simdVectorScale(t->data, inv, out->data, (size_t)t->totalElements);
                *outResult = OBJ_VAL(out);
                return true;
            }
            return false;
        }

        if (strcmp(methodName, "dot") == 0) {
            if (argCount < 1 || !IS_TENSOR(args[0])) return false;
            ObjTensor* b = AS_TENSOR(args[0]);
            int64_t count = t->totalElements < b->totalElements ? t->totalElements : b->totalElements;
            *outResult = FLOAT_VAL(simdVectorDot(t->data, b->data, (size_t)count));
            return true;
        }

        if (strcmp(methodName, "neg") == 0) {
            *outResult = OBJ_VAL(autogradNeg(t));
            return true;
        }

        if (strcmp(methodName, "argmax") == 0) {
            *outResult = INT_VAL(simdVectorArgmax(t->data, (size_t)t->totalElements));
            return true;
        }

        if (strcmp(methodName, "argmin") == 0) {
            *outResult = INT_VAL(simdVectorArgmin(t->data, (size_t)t->totalElements));
            return true;
        }

        if (strcmp(methodName, "topk") == 0) {
            int64_t k = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 1;
            if (k > t->totalElements) k = t->totalElements;
            if (k < 0) k = 0;
            int64_t shape[1] = { k };
            ObjTensor* vals = newTensor(1, shape);
            push(OBJ_VAL(vals));
            int64_t* idxs = (int64_t*)malloc(sizeof(int64_t) * (k > 0 ? (size_t)k : 1));
            if (idxs) simdVectorTopK(t->data, (size_t)t->totalElements, (size_t)k, vals->data, idxs);
            ObjList* idxList = newList();
            push(OBJ_VAL(idxList));
            for (int64_t i = 0; i < k; i++) listAppend(idxList, INT_VAL(idxs ? idxs[i] : 0));
            free(idxs);
            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSet(res, OBJ_VAL(copyString("values", 6)), OBJ_VAL(vals));
            dictSet(res, OBJ_VAL(copyString("indices", 7)), OBJ_VAL(idxList));
            pop(); pop(); pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "fill_") == 0) {
            double v = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
            for (int64_t i = 0; i < t->totalElements; i++) t->data[i] = v;
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "zero_") == 0) {
            memset(t->data, 0, sizeof(double) * (size_t)t->totalElements);
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "add_") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) {
                ObjTensor* b = AS_TENSOR(args[0]);
                int64_t count = t->totalElements < b->totalElements ? t->totalElements : b->totalElements;
                simdVectorAdd(t->data, b->data, t->data, (size_t)count);
            } else if (IS_NUMBER(args[0])) {
                double s = AS_NUMBER(args[0]);
                for (int64_t i = 0; i < t->totalElements; i++) t->data[i] += s;
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "sub_") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) {
                ObjTensor* b = AS_TENSOR(args[0]);
                int64_t count = t->totalElements < b->totalElements ? t->totalElements : b->totalElements;
                simdVectorSub(t->data, b->data, t->data, (size_t)count);
            } else if (IS_NUMBER(args[0])) {
                double s = AS_NUMBER(args[0]);
                for (int64_t i = 0; i < t->totalElements; i++) t->data[i] -= s;
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "mul_") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) {
                ObjTensor* b = AS_TENSOR(args[0]);
                int64_t count = t->totalElements < b->totalElements ? t->totalElements : b->totalElements;
                simdVectorMul(t->data, b->data, t->data, (size_t)count);
            } else if (IS_NUMBER(args[0])) {
                simdVectorScale(t->data, AS_NUMBER(args[0]), t->data, (size_t)t->totalElements);
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "div_") == 0) {
            if (argCount < 1) return false;
            if (IS_TENSOR(args[0])) {
                ObjTensor* b = AS_TENSOR(args[0]);
                int64_t count = t->totalElements < b->totalElements ? t->totalElements : b->totalElements;
                simdVectorDiv(t->data, b->data, t->data, (size_t)count);
            } else if (IS_NUMBER(args[0])) {
                double s = AS_NUMBER(args[0]);
                double inv = fabs(s) > 1e-15 ? (1.0 / s) : 0.0;
                simdVectorScale(t->data, inv, t->data, (size_t)t->totalElements);
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "pow") == 0) {
            double p = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 1.0;
            ObjTensor* out = newTensor(t->ndim, t->shape);
            push(OBJ_VAL(out));
            simdVectorPow(t->data, p, out->data, (size_t)t->totalElements);
            pop();
            *outResult = OBJ_VAL(out);
            return true;
        }

        if (strcmp(methodName, "var") == 0) {
            bool unbiased = (argCount >= 1 && IS_BOOL(args[0])) ? AS_BOOL(args[0]) : true;
            *outResult = FLOAT_VAL(simdVectorVariance(t->data, (size_t)t->totalElements, unbiased));
            return true;
        }

        if (strcmp(methodName, "std") == 0) {
            bool unbiased = (argCount >= 1 && IS_BOOL(args[0])) ? AS_BOOL(args[0]) : true;
            *outResult = FLOAT_VAL(simdVectorStd(t->data, (size_t)t->totalElements, unbiased));
            return true;
        }

        if (strcmp(methodName, "cumsum") == 0) {
            ObjTensor* out = newTensor(t->ndim, t->shape);
            push(OBJ_VAL(out));
            simdVectorCumsum(t->data, out->data, (size_t)t->totalElements);
            pop();
            *outResult = OBJ_VAL(out);
            return true;
        }

        if (strcmp(methodName, "triu") == 0) {
            Value fArgs[2] = { receiver, argCount >= 1 ? args[0] : INT_VAL(0) };
            *outResult = torchTriuNative(argCount >= 1 ? 2 : 1, fArgs);
            return true;
        }

        if (strcmp(methodName, "tril") == 0) {
            Value fArgs[2] = { receiver, argCount >= 1 ? args[0] : INT_VAL(0) };
            *outResult = torchTrilNative(argCount >= 1 ? 2 : 1, fArgs);
            return true;
        }

        if (strcmp(methodName, "masked_fill") == 0) {
            if (argCount < 2) return false;
            Value fArgs[3] = { receiver, args[0], args[1] };
            *outResult = torchMaskedFillNative(3, fArgs);
            return true;
        }

        if (strcmp(methodName, "permute") == 0) {
            Value fArgs[9];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 8; i++) fArgs[i + 1] = args[i];
            *outResult = torchPermuteNative(argCount + 1, fArgs);
            return true;
        }

        if (strcmp(methodName, "gather") == 0) {
            if (argCount < 2) return false;
            Value fArgs[3] = { receiver, args[0], args[1] };
            *outResult = torchGatherNative(3, fArgs);
            return true;
        }

        // Advanced Math & Elementwise Ops
        if (strcmp(methodName, "rsqrt") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchRsqrtNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "sign") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchSignNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "round") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchRoundNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "floor") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchFloorNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "ceil") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchCeilNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "trunc") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchTruncNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "log1p") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchLog1pNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "expm1") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchExpm1Native(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "square") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchSquareNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "reciprocal") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchReciprocalNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "clamp_min") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchClampMinNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "clamp_max") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchClampMaxNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "maximum") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchMaximumNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "minimum") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchMinimumNative(2, fArgs);
            return true;
        }

        // Boolean & Inspection Ops
        if (strcmp(methodName, "isnan") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchIsNanNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "isinf") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchIsInfNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "isfinite") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchIsFiniteNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "all") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchAllNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "any") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchAnyNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "allclose") == 0) {
            if (argCount < 1) return false;
            Value fArgs[4];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 3; i++) fArgs[i + 1] = args[i];
            *outResult = torchAllCloseNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "eq") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchEqNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "ne") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchNeNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "gt") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchGtNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "ge") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchGeNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "lt") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchLtNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "le") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchLeNative(2, fArgs);
            return true;
        }

        // Tensor Manipulation, Indexing & Slicing
        if (strcmp(methodName, "repeat") == 0 || strcmp(methodName, "tile") == 0) {
            Value fArgs[9];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 8; i++) fArgs[i + 1] = args[i];
            *outResult = torchRepeatNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "expand") == 0) {
            Value fArgs[9];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 8; i++) fArgs[i + 1] = args[i];
            *outResult = torchExpandNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "roll") == 0) {
            if (argCount < 1) return false;
            Value fArgs[3];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 2; i++) fArgs[i + 1] = args[i];
            *outResult = torchRollNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "flip") == 0) {
            if (argCount < 1) return false;
            Value fArgs[2] = { receiver, args[0] };
            *outResult = torchFlipNative(2, fArgs);
            return true;
        }
        if (strcmp(methodName, "index_select") == 0) {
            if (argCount < 2) return false;
            Value fArgs[3] = { receiver, args[0], args[1] };
            *outResult = torchIndexSelectNative(3, fArgs);
            return true;
        }
        if (strcmp(methodName, "scatter") == 0) {
            if (argCount < 3) return false;
            Value fArgs[4] = { receiver, args[0], args[1], args[2] };
            *outResult = torchScatterNative(4, fArgs);
            return true;
        }
        if (strcmp(methodName, "diag") == 0 || strcmp(methodName, "diagonal") == 0) {
            Value fArgs[2] = { receiver, argCount >= 1 ? args[0] : INT_VAL(0) };
            *outResult = torchDiagNative(argCount >= 1 ? 2 : 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "trace") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchTraceNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "nonzero") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchNonzeroNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "sort") == 0) {
            Value fArgs[3];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 2; i++) fArgs[i + 1] = args[i];
            *outResult = torchSortNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "argsort") == 0) {
            Value fArgs[3];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 2; i++) fArgs[i + 1] = args[i];
            *outResult = torchArgsortNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "narrow") == 0) {
            if (argCount < 3) return false;
            Value fArgs[4] = { receiver, args[0], args[1], args[2] };
            *outResult = torchNarrowNative(4, fArgs);
            return true;
        }
        if (strcmp(methodName, "unbind") == 0) {
            Value fArgs[2] = { receiver, argCount >= 1 ? args[0] : INT_VAL(0) };
            *outResult = torchUnbindNative(argCount >= 1 ? 2 : 1, fArgs);
            return true;
        }

        // Activations as Methods
        if (strcmp(methodName, "mish") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = nnMishNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "softplus") == 0) {
            Value fArgs[3];
            fArgs[0] = receiver;
            for (int i = 0; i < argCount && i < 2; i++) fArgs[i + 1] = args[i];
            *outResult = nnSoftplusNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "elu") == 0) {
            Value fArgs[2] = { receiver, argCount >= 1 ? args[0] : FLOAT_VAL(1.0) };
            *outResult = nnELUNative(argCount >= 1 ? 2 : 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "selu") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = nnSELUNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "hardswish") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = nnHardswishNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "hardsigmoid") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = nnHardsigmoidNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "huber_loss") == 0) {
            if (argCount < 1) return false;
            Value fArgs[3] = { receiver, args[0], argCount >= 2 ? args[1] : FLOAT_VAL(1.0) };
            *outResult = nnHuberLossNative(argCount >= 2 ? 3 : 2, fArgs);
            return true;
        }
        if (strcmp(methodName, "split") == 0) {
            if (argCount < 1) return false;
            Value fArgs[3] = { receiver, args[0], argCount >= 2 ? args[1] : INT_VAL(0) };
            *outResult = torchSplitNative(argCount >= 2 ? 3 : 2, fArgs);
            return true;
        }
        if (strcmp(methodName, "chunk") == 0) {
            if (argCount < 1) return false;
            Value fArgs[3] = { receiver, args[0], argCount >= 2 ? args[1] : INT_VAL(0) };
            *outResult = torchChunkNative(argCount >= 2 ? 3 : 2, fArgs);
            return true;
        }
        if (strcmp(methodName, "unique") == 0) {
            Value fArgs[3] = { receiver, argCount >= 1 ? args[0] : BOOL_VAL(true), argCount >= 2 ? args[1] : BOOL_VAL(false) };
            *outResult = torchUniqueNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "bincount") == 0) {
            Value fArgs[3] = { receiver, argCount >= 1 ? args[0] : NONE_VAL, argCount >= 2 ? args[1] : INT_VAL(0) };
            *outResult = torchBincountNative(argCount + 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "erf") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchErfNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "cumprod") == 0) {
            Value fArgs[2] = { receiver, argCount >= 1 ? args[0] : INT_VAL(0) };
            *outResult = torchCumprodNative(argCount >= 1 ? 2 : 1, fArgs);
            return true;
        }
        if (strcmp(methodName, "qr") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchLinalgQrNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "cholesky") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchLinalgCholeskyNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "svd") == 0) {
            Value fArgs[1] = { receiver };
            *outResult = torchLinalgSvdNative(1, fArgs);
            return true;
        }
        if (strcmp(methodName, "pinv") == 0) {
            Value fArgs[2] = { receiver, argCount >= 1 ? args[0] : FLOAT_VAL(1e-15) };
            *outResult = torchLinalgPinvNative(argCount >= 1 ? 2 : 1, fArgs);
            return true;
        }
    }

    return false;
}
