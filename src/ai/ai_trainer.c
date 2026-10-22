#include "rudy/ai/ai_training.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/autograd.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/ai/ai_device.h"
#include "rudy/stdlib/builtin.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define kStr copyCString

// ============================================================================
// 1. Mixed-Precision Simulation: torch.cuda.amp.GradScaler
// ============================================================================

Value ampGradScalerNative(int argCount, Value* args) {
    double initScale = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 65536.0;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(kStr("type")), OBJ_VAL(kStr("GradScaler")));
    dictSet(d, OBJ_VAL(kStr("scale_factor")), FLOAT_VAL(initScale));
    dictSet(d, OBJ_VAL(kStr("growth_factor")), FLOAT_VAL(2.0));
    dictSet(d, OBJ_VAL(kStr("backoff_factor")), FLOAT_VAL(0.5));
    pop();
    return OBJ_VAL(d);
}

bool ampGradScalerDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* d = AS_DICT(receiver);
    Value tVal;
    if (!dictGetByCString(d, "type", &tVal) || !IS_STRING(tVal)) return false;
    if (strcmp(AS_CSTRING(tVal), "GradScaler") != 0) return false;

    Value sfVal;
    double scale = (dictGetByCString(d, "scale_factor", &sfVal) && IS_NUMBER(sfVal)) ? AS_NUMBER(sfVal) : 65536.0;

    if (strcmp(methodName, "scale") == 0) {
        if (argCount >= 1 && IS_TENSOR(args[0])) {
            ObjTensor* loss = AS_TENSOR(args[0]);
            ObjTensor* scaled = newTensor(loss->ndim, loss->shape);
            for (int64_t i = 0; i < loss->totalElements; i++) scaled->data[i] = loss->data[i] * scale;
            if (loss->requiresGrad) {
                scaled->requiresGrad = true;
                scaled->op = AUTOGRAD_MUL;
                scaled->prev1 = loss;
                scaled->scalarParam = scale;
            }
            if (loss->onGpu) tensorToGpu(scaled);
            *outResult = OBJ_VAL(scaled);
            return true;
        }
        *outResult = argCount > 0 ? args[0] : NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "step") == 0) {
        if (argCount >= 1 && IS_DICT(args[0])) {
            ObjDict* opt = AS_DICT(args[0]);
            // Unscale gradients
            Value pVal;
            if (dictGetByCString(opt, "parameters", &pVal) && IS_LIST(pVal) && scale > 0.0) {
                ObjList* pList = AS_LIST(pVal);
                double inv = 1.0 / scale;
                for (int i = 0; i < pList->items.count; i++) {
                    if (IS_TENSOR(pList->items.values[i])) {
                        ObjTensor* p = AS_TENSOR(pList->items.values[i]);
                        if (p->grad != NULL) {
                            for (int64_t k = 0; k < p->totalElements; k++) p->grad->data[k] *= inv;
                        }
                    }
                }
            }
            // Step optimizer
            optimStepNative(1, args);
            *outResult = NONE_VAL;
            return true;
        }
        return false;
    }

    if (strcmp(methodName, "update") == 0) {
        *outResult = NONE_VAL;
        return true;
    }

    return false;
}

// ============================================================================
// 2. High-Level Training Engine: torch.training.Trainer
// ============================================================================

Value trainingTrainerNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_DICT(args[0]) || !IS_DICT(args[1]) || !IS_DICT(args[2])) {
        runtimeError("Trainer(model, optimizer, criterion, [scheduler=None, device='cpu', clip_grad_norm=0.0]) requires model, optimizer, criterion.");
        return NONE_VAL;
    }

    ObjDict* model = AS_DICT(args[0]);
    ObjDict* optimizer = AS_DICT(args[1]);
    ObjDict* criterion = AS_DICT(args[2]);
    Value schedulerVal = (argCount >= 4) ? args[3] : NONE_VAL;
    Value deviceVal = (argCount >= 5) ? args[4] : OBJ_VAL(kStr("cpu"));
    double clipNorm = (argCount >= 6 && IS_NUMBER(args[5])) ? AS_NUMBER(args[5]) : 0.0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(kStr("type")), OBJ_VAL(kStr("Trainer")));
    dictSet(d, OBJ_VAL(kStr("model")), OBJ_VAL(model));
    dictSet(d, OBJ_VAL(kStr("optimizer")), OBJ_VAL(optimizer));
    dictSet(d, OBJ_VAL(kStr("criterion")), OBJ_VAL(criterion));
    dictSet(d, OBJ_VAL(kStr("scheduler")), schedulerVal);
    dictSet(d, OBJ_VAL(kStr("device")), deviceVal);
    dictSet(d, OBJ_VAL(kStr("clip_grad_norm")), FLOAT_VAL(clipNorm));

    ObjDict* history = newDict();
    push(OBJ_VAL(history));
    dictSet(history, OBJ_VAL(kStr("train_loss")), OBJ_VAL(newList()));
    dictSet(history, OBJ_VAL(kStr("val_loss")), OBJ_VAL(newList()));
    dictSet(history, OBJ_VAL(kStr("lr")), OBJ_VAL(newList()));
    dictSet(d, OBJ_VAL(kStr("history")), OBJ_VAL(history));
    pop(); // history
    pop(); // d

    return OBJ_VAL(d);
}

bool trainerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (!IS_DICT(receiver)) return false;
    ObjDict* t = AS_DICT(receiver);
    Value tVal;
    if (!dictGetByCString(t, "type", &tVal) || !IS_STRING(tVal)) return false;
    if (strcmp(AS_CSTRING(tVal), "Trainer") != 0) return false;

    Value modelVal, optVal, critVal, devVal, clipVal, schedVal, histVal;
    dictGetByCString(t, "model", &modelVal);
    dictGetByCString(t, "optimizer", &optVal);
    dictGetByCString(t, "criterion", &critVal);
    dictGetByCString(t, "device", &devVal);
    dictGetByCString(t, "clip_grad_norm", &clipVal);
    dictGetByCString(t, "scheduler", &schedVal);
    dictGetByCString(t, "history", &histVal);

    ObjDict* model = IS_DICT(modelVal) ? AS_DICT(modelVal) : NULL;
    ObjDict* optimizer = IS_DICT(optVal) ? AS_DICT(optVal) : NULL;
    ObjDict* criterion = IS_DICT(critVal) ? AS_DICT(critVal) : NULL;
    double clipNorm = IS_NUMBER(clipVal) ? AS_NUMBER(clipVal) : 0.0;

    if (strcmp(methodName, "train_epoch") == 0) {
        if (argCount < 1 || (!IS_LIST(args[0]) && !IS_DICT(args[0])) || model == NULL || optimizer == NULL || criterion == NULL) {
            *outResult = FLOAT_VAL(0.0);
            return true;
        }

        modelSetTraining(model, true);
        modelToDevice(model, devVal);

        const char* devStr = IS_STRING(devVal) ? AS_CSTRING(devVal) : "cpu";
        bool isGpu = (strstr(devStr, "cuda") != NULL || strstr(devStr, "gpu") != NULL);

        double epochLoss = 0.0;
        int64_t numBatches = 0;

        if (IS_LIST(args[0])) {
            ObjList* dl = AS_LIST(args[0]);
            numBatches = dl->items.count;
            for (int64_t b = 0; b < numBatches; b++) {
                Value batchVal = dl->items.values[b];
                if (!IS_LIST(batchVal)) continue;
                ObjList* batch = AS_LIST(batchVal);
                if (batch->items.count < 2 || !IS_TENSOR(batch->items.values[0]) || !IS_TENSOR(batch->items.values[1])) continue;

                ObjTensor* bx = AS_TENSOR(batch->items.values[0]);
                ObjTensor* by = AS_TENSOR(batch->items.values[1]);

                if (isGpu) {
                    tensorToGpu(bx);
                    tensorToGpu(by);
                }

                optimZeroGradNative(1, &optVal);

                Value fwdArgs[1] = { OBJ_VAL(bx) };
                Value predVal = nnForwardDict(model, 1, fwdArgs);
                push(predVal);

                if (IS_TENSOR(predVal)) {
                    ObjTensor* pred = AS_TENSOR(predVal);
                    Value critArgs[2] = { OBJ_VAL(pred), OBJ_VAL(by) };
                    Value lossVal = nnForwardDict(criterion, 2, critArgs);
                    push(lossVal);

                    if (IS_TENSOR(lossVal)) {
                        ObjTensor* loss = AS_TENSOR(lossVal);
                        epochLoss += loss->data[0];

                        autogradBackward(loss);

                        if (clipNorm > 0.0) {
                            Value clipArgs[2] = { modelVal, FLOAT_VAL(clipNorm) };
                            torchClipGradNormNative(2, clipArgs);
                        }

                        optimStepNative(1, &optVal);
                    }
                    pop(); // lossVal
                }
                pop(); // predVal
            }
        } else if (IS_DICT(args[0])) {
            ObjDict* dl = AS_DICT(args[0]);
            Value dsVal;
            if (dictGetByCString(dl, "dataset", &dsVal) && IS_DICT(dsVal)) {
                dl = AS_DICT(dsVal);
            }
            Value xVal, yVal;
            if (dictGetByCString(dl, "x", &xVal) && IS_TENSOR(xVal) &&
                dictGetByCString(dl, "y", &yVal) && IS_TENSOR(yVal)) {
                ObjTensor* X = AS_TENSOR(xVal);
                ObjTensor* Y = AS_TENSOR(yVal);

                Value bzVal;
                int64_t bz = (dictGetByCString(AS_DICT(args[0]), "batch_size", &bzVal) && IS_NUMBER(bzVal)) ? (int64_t)AS_NUMBER(bzVal) : 32;
                if (bz <= 0) bz = 32;
                int64_t totalSamples = X->shape[0];
                numBatches = (totalSamples + bz - 1) / bz;
                if (numBatches <= 0) numBatches = 1;

                for (int64_t b = 0; b < numBatches; b++) {
                    int64_t start = b * bz;
                    int64_t count = (start + bz <= totalSamples) ? bz : (totalSamples - start);
                    if (count <= 0) break;

                    int64_t bxShape[] = {count, X->shape[1]};
                    ObjTensor* bx = newTensor(2, bxShape);
                    push(OBJ_VAL(bx));
                    for (int64_t r = 0; r < count; r++) {
                        for (int64_t c = 0; c < X->shape[1]; c++) {
                            bx->data[r * X->shape[1] + c] = X->data[(start + r) * X->shape[1] + c];
                        }
                    }

                    int64_t byShape[] = {count, Y->shape[1]};
                    ObjTensor* by = newTensor(2, byShape);
                    push(OBJ_VAL(by));
                    for (int64_t r = 0; r < count; r++) {
                        for (int64_t c = 0; c < Y->shape[1]; c++) {
                            by->data[r * Y->shape[1] + c] = Y->data[(start + r) * Y->shape[1] + c];
                        }
                    }

                    if (isGpu) {
                        tensorToGpu(bx);
                        tensorToGpu(by);
                    }

                    optimZeroGradNative(1, &optVal);

                    Value fwdArgs[1] = { OBJ_VAL(bx) };
                    Value predVal = nnForwardDict(model, 1, fwdArgs);
                    push(predVal);

                    if (IS_TENSOR(predVal)) {
                        ObjTensor* pred = AS_TENSOR(predVal);
                        Value critArgs[2] = { OBJ_VAL(pred), OBJ_VAL(by) };
                        Value lossVal = nnForwardDict(criterion, 2, critArgs);
                        push(lossVal);

                        if (IS_TENSOR(lossVal)) {
                            ObjTensor* loss = AS_TENSOR(lossVal);
                            epochLoss += loss->data[0];

                            autogradBackward(loss);

                            if (clipNorm > 0.0) {
                                Value clipArgs[2] = { modelVal, FLOAT_VAL(clipNorm) };
                                torchClipGradNormNative(2, clipArgs);
                            }

                            optimStepNative(1, &optVal);
                        }
                        pop(); // lossVal
                    }
                    pop(); // predVal
                    pop(); // by
                    pop(); // bx
                }
            }
        }

        double avgLoss = (numBatches > 0) ? (epochLoss / (double)numBatches) : 0.0;
        *outResult = FLOAT_VAL(avgLoss);
        return true;
    }

    if (strcmp(methodName, "evaluate") == 0) {
        if (argCount < 1 || (!IS_LIST(args[0]) && !IS_DICT(args[0])) || model == NULL || criterion == NULL) {
            *outResult = FLOAT_VAL(0.0);
            return true;
        }

        modelSetTraining(model, false);
        double totalLoss = 0.0;
        int64_t numBatches = 0;

        if (IS_LIST(args[0])) {
            ObjList* dl = AS_LIST(args[0]);
            numBatches = dl->items.count;
            for (int64_t b = 0; b < numBatches; b++) {
                Value batchVal = dl->items.values[b];
                if (!IS_LIST(batchVal)) continue;
                ObjList* batch = AS_LIST(batchVal);
                if (batch->items.count < 2 || !IS_TENSOR(batch->items.values[0]) || !IS_TENSOR(batch->items.values[1])) continue;

                ObjTensor* bx = AS_TENSOR(batch->items.values[0]);
                ObjTensor* by = AS_TENSOR(batch->items.values[1]);

                Value fwdArgs[1] = { OBJ_VAL(bx) };
                Value predVal = nnForwardDict(model, 1, fwdArgs);
                push(predVal);

                if (IS_TENSOR(predVal)) {
                    ObjTensor* pred = AS_TENSOR(predVal);
                    Value critArgs[2] = { OBJ_VAL(pred), OBJ_VAL(by) };
                    Value lossVal = nnForwardDict(criterion, 2, critArgs);
                    if (IS_TENSOR(lossVal)) {
                        totalLoss += AS_TENSOR(lossVal)->data[0];
                    }
                }
                pop(); // predVal
            }
        } else if (IS_DICT(args[0])) {
            ObjDict* dl = AS_DICT(args[0]);
            Value dsVal;
            if (dictGetByCString(dl, "dataset", &dsVal) && IS_DICT(dsVal)) {
                dl = AS_DICT(dsVal);
            }
            Value xVal, yVal;
            if (dictGetByCString(dl, "x", &xVal) && IS_TENSOR(xVal) &&
                dictGetByCString(dl, "y", &yVal) && IS_TENSOR(yVal)) {
                ObjTensor* X = AS_TENSOR(xVal);
                ObjTensor* Y = AS_TENSOR(yVal);

                Value bzVal;
                int64_t bz = (dictGetByCString(AS_DICT(args[0]), "batch_size", &bzVal) && IS_NUMBER(bzVal)) ? (int64_t)AS_NUMBER(bzVal) : 32;
                if (bz <= 0) bz = 32;
                int64_t totalSamples = X->shape[0];
                numBatches = (totalSamples + bz - 1) / bz;
                if (numBatches <= 0) numBatches = 1;

                for (int64_t b = 0; b < numBatches; b++) {
                    int64_t start = b * bz;
                    int64_t count = (start + bz <= totalSamples) ? bz : (totalSamples - start);
                    if (count <= 0) break;

                    int64_t bxShape[] = {count, X->shape[1]};
                    ObjTensor* bx = newTensor(2, bxShape);
                    push(OBJ_VAL(bx));
                    for (int64_t r = 0; r < count; r++) {
                        for (int64_t c = 0; c < X->shape[1]; c++) {
                            bx->data[r * X->shape[1] + c] = X->data[(start + r) * X->shape[1] + c];
                        }
                    }

                    int64_t byShape[] = {count, Y->shape[1]};
                    ObjTensor* by = newTensor(2, byShape);
                    push(OBJ_VAL(by));
                    for (int64_t r = 0; r < count; r++) {
                        for (int64_t c = 0; c < Y->shape[1]; c++) {
                            by->data[r * Y->shape[1] + c] = Y->data[(start + r) * Y->shape[1] + c];
                        }
                    }

                    Value fwdArgs[1] = { OBJ_VAL(bx) };
                    Value predVal = nnForwardDict(model, 1, fwdArgs);
                    push(predVal);

                    if (IS_TENSOR(predVal)) {
                        ObjTensor* pred = AS_TENSOR(predVal);
                        Value critArgs[2] = { OBJ_VAL(pred), OBJ_VAL(by) };
                        Value lossVal = nnForwardDict(criterion, 2, critArgs);
                        if (IS_TENSOR(lossVal)) {
                            totalLoss += AS_TENSOR(lossVal)->data[0];
                        }
                    }
                    pop(); // predVal
                    pop(); // by
                    pop(); // bx
                }
            }
        }

        double avgLoss = (numBatches > 0) ? (totalLoss / (double)numBatches) : 0.0;
        *outResult = FLOAT_VAL(avgLoss);
        return true;
    }

    if (strcmp(methodName, "fit") == 0) {
        if (argCount < 2 || (!IS_LIST(args[0]) && !IS_DICT(args[0])) || !IS_NUMBER(args[1])) {
            runtimeError("trainer.fit(train_loader, epochs, [val_loader=None]) requires train_loader and epochs.");
            return false;
        }
        Value trainLoader = args[0];
        int64_t epochs = (int64_t)AS_NUMBER(args[1]);
        Value valLoader = (argCount >= 3 && (IS_LIST(args[2]) || IS_DICT(args[2]))) ? args[2] : NONE_VAL;

        printf("======================================================================\n");
        printf("                Rudy AI High-Performance Model Trainer               \n");
        printf("======================================================================\n");

        for (int64_t ep = 1; ep <= epochs; ep++) {
            Value trainLoss = FLOAT_VAL(0.0);
            trainerDispatchMethod(receiver, "train_epoch", 1, &trainLoader, &trainLoss);

            Value valLoss = FLOAT_VAL(0.0);
            if (!IS_NONE(valLoader)) {
                trainerDispatchMethod(receiver, "evaluate", 1, &valLoader, &valLoss);
            }

            // Scheduler step
            if (IS_DICT(schedVal)) {
                schedulerStepNative(1, &schedVal);
            }

            Value curLrVal;
            double curLr = 0.001;
            if (dictGetByCString(optimizer, "lr", &curLrVal) && IS_NUMBER(curLrVal)) {
                curLr = AS_NUMBER(curLrVal);
            }

            // Append history
            if (IS_DICT(histVal)) {
                ObjDict* h = AS_DICT(histVal);
                Value tlList, vlList, lrList;
                if (dictGetByCString(h, "train_loss", &tlList) && IS_LIST(tlList)) listAppend(AS_LIST(tlList), trainLoss);
                if (dictGetByCString(h, "val_loss", &vlList) && IS_LIST(vlList)) listAppend(AS_LIST(vlList), valLoss);
                if (dictGetByCString(h, "lr", &lrList) && IS_LIST(lrList)) listAppend(AS_LIST(lrList), FLOAT_VAL(curLr));
            }

            if (!IS_NONE(valLoader)) {
                printf("Epoch [%2lld/%2lld] | Train Loss: %8.4f | Val Loss: %8.4f | LR: %.6f\n",
                    (long long)ep, (long long)epochs, AS_NUMBER(trainLoss), AS_NUMBER(valLoss), curLr);
            } else {
                printf("Epoch [%2lld/%2lld] | Train Loss: %8.4f | LR: %.6f\n",
                    (long long)ep, (long long)epochs, AS_NUMBER(trainLoss), curLr);
            }
        }
        printf("======================================================================\n\n");

        *outResult = histVal;
        return true;
    }

    if (strcmp(methodName, "history") == 0) {
        *outResult = histVal;
        return true;
    }

    if (strcmp(methodName, "save_checkpoint") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("save_checkpoint(filepath) requires filepath string.");
            return false;
        }
        Value sd = modelStateDict(model);
        push(sd);
        Value saveArgs[2] = { sd, args[0] };
        safetensorsSaveNative(2, saveArgs);
        pop();
        *outResult = TRUE_VAL;
        return true;
    }

    if (strcmp(methodName, "load_checkpoint") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("load_checkpoint(filepath) requires filepath string.");
            return false;
        }
        Value loadArgs[1] = { args[0] };
        Value sd = safetensorsLoadNative(1, loadArgs);
        push(sd);
        if (IS_DICT(sd)) {
            modelLoadStateDict(model, AS_DICT(sd));
            pop();
            *outResult = TRUE_VAL;
            return true;
        }
        pop();
        *outResult = FALSE_VAL;
        return true;
    }

    if (strcmp(methodName, "export_asm") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("export_asm(filepath) requires filepath string.");
            return false;
        }
        const char* path = AS_CSTRING(args[0]);
        ObjDict* meta = (argCount >= 2 && IS_DICT(args[1])) ? AS_DICT(args[1]) : NULL;
        bool ok = rasmExportModelFromDict(model, path, meta);
        *outResult = BOOL_VAL(ok);
        return true;
    }

    if (strcmp(methodName, "export_model") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("export_model(filepath) requires filepath string.");
            return false;
        }
        const char* path = AS_CSTRING(args[0]);
        ObjDict* meta = NULL;
        uint32_t flags = 0;
        if (argCount >= 2) {
            if (IS_DICT(args[1])) {
                meta = AS_DICT(args[1]);
                if (argCount >= 3 && IS_STRING(args[2])) {
                    const char* ps = AS_CSTRING(args[2]);
                    if (strcmp(ps, "fp32") == 0 || strcmp(ps, "float32") == 0) flags = RMDL_FLAG_FP32;
                    else if (strcmp(ps, "int8") == 0 || strcmp(ps, "qint8") == 0) flags = RMDL_FLAG_INT8;
                    else if (strcmp(ps, "fp64") == 0 || strcmp(ps, "float64") == 0) flags = RMDL_FLAG_FP64;
                }
            } else if (IS_STRING(args[1])) {
                const char* ps = AS_CSTRING(args[1]);
                if (strcmp(ps, "fp32") == 0 || strcmp(ps, "float32") == 0) flags = RMDL_FLAG_FP32;
                else if (strcmp(ps, "int8") == 0 || strcmp(ps, "qint8") == 0) flags = RMDL_FLAG_INT8;
                else if (strcmp(ps, "fp64") == 0 || strcmp(ps, "float64") == 0) flags = RMDL_FLAG_FP64;
            }
        }
        const char* ext = strrchr(path, '.');
        bool ok;
        if (ext && strcmp(ext, ".rasm") == 0) {
            ok = rasmExportModelFromDict(model, path, meta);
        } else {
            ok = rmdlExportModelEx(model, path, meta, flags);
        }
        *outResult = BOOL_VAL(ok);
        return true;
    }

    if (strcmp(methodName, "load_model") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("load_model(filepath) requires filepath string.");
            return false;
        }
        Value loaded = rmdlLoadModel(AS_CSTRING(args[0]));
        if (IS_DICT(loaded)) {
            // Update trainer's model reference and transfer parameters
            dictSet(AS_DICT(receiver), OBJ_VAL(copyString("model", 5)), loaded);
            *outResult = TRUE_VAL;
            return true;
        }
        *outResult = FALSE_VAL;
        return true;
    }

    return false;
}

// ============================================================================
// 3. Module Registration under torchMod
// ============================================================================

static Value torchStateDictWrapper(int argCount, Value* args) {
    if (argCount >= 1 && IS_DICT(args[0])) {
        return modelStateDict(AS_DICT(args[0]));
    }
    return NONE_VAL;
}

static Value torchLoadStateDictWrapper(int argCount, Value* args) {
    if (argCount >= 2 && IS_DICT(args[0]) && IS_DICT(args[1])) {
        return modelLoadStateDict(AS_DICT(args[0]), AS_DICT(args[1]));
    }
    return NONE_VAL;
}

void registerAiTrainingModules(ObjModule* torchMod) {
    // Model methods exported to torch
    defineNativeInTable(&torchMod->globals, "state_dict", torchStateDictWrapper, 1);
    defineNativeInTable(&torchMod->globals, "load_state_dict", torchLoadStateDictWrapper, 2);

    // torch.nn layers & losses
    Value nnVal;
    if (tableGet(&torchMod->globals, copyString("nn", 2), &nnVal) && IS_MODULE(nnVal)) {
        ObjModule* nnMod = AS_MODULE(nnVal);
        defineNativeInTable(&nnMod->globals, "BatchNorm1d", nnBatchNorm1dNative, -1);
        defineNativeInTable(&nnMod->globals, "Identity", nnIdentityNative, 0);
        defineNativeInTable(&nnMod->globals, "SmoothL1Loss", nnSmoothL1LossNative, -1);
        defineNativeInTable(&nnMod->globals, "KLDivLoss", nnKLDivLossNative, -1);

        // torch.nn.utils submodule
        ObjModule* utilsMod = getOrCreateModule("torch.nn.utils");
        defineNativeInTable(&utilsMod->globals, "clip_grad_norm_", torchClipGradNormNative, -1);
        defineNativeInTable(&utilsMod->globals, "clip_grad_value_", torchClipGradValueNative, -1);
        tableSet(&nnMod->globals, copyString("utils", 5), OBJ_VAL(utilsMod));
    }

    // torch.optim optimizers
    Value optVal;
    if (tableGet(&torchMod->globals, copyString("optim", 5), &optVal) && IS_MODULE(optVal)) {
        ObjModule* optMod = AS_MODULE(optVal);
        defineNativeInTable(&optMod->globals, "Lion", optimLionNative, -1);
        defineNativeInTable(&optMod->globals, "Adagrad", optimAdagradNative, -1);
        defineNativeInTable(&optMod->globals, "Adafactor", optimAdafactorNative, -1);

        // Schedulers
        Value schedVal;
        if (tableGet(&optMod->globals, copyString("lr_scheduler", 12), &schedVal) && IS_MODULE(schedVal)) {
            ObjModule* sMod = AS_MODULE(schedVal);
            defineNativeInTable(&sMod->globals, "WarmupCosineLR", schedulerWarmupCosineLRNative, -1);
            defineNativeInTable(&sMod->globals, "ExponentialLR", schedulerExponentialLRNative, -1);
            defineNativeInTable(&sMod->globals, "ReduceLROnPlateau", schedulerReduceLROnPlateauNative, -1);
        }
    }

    // torch.cuda.amp submodule
    ObjModule* ampMod = getOrCreateModule("torch.cuda.amp");
    defineNativeInTable(&ampMod->globals, "GradScaler", ampGradScalerNative, -1);
    Value cudaVal;
    if (tableGet(&torchMod->globals, copyString("cuda", 4), &cudaVal) && IS_MODULE(cudaVal)) {
        tableSet(&AS_MODULE(cudaVal)->globals, copyString("amp", 3), OBJ_VAL(ampMod));
    }
    tableSet(&torchMod->globals, copyString("amp", 3), OBJ_VAL(ampMod));

    // torch.training submodule
    ObjModule* trainMod = getOrCreateModule("torch.training");
    defineNativeInTable(&trainMod->globals, "Trainer", trainingTrainerNative, -1);
    tableSet(&torchMod->globals, copyString("training", 8), OBJ_VAL(trainMod));
}
