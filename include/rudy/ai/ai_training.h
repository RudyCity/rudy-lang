#ifndef RUDY_AI_TRAINING_H
#define RUDY_AI_TRAINING_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Model Lifecycle & Recursive Parameter Management
Value modelToDevice(ObjDict* model, Value deviceVal);
Value modelSetTraining(ObjDict* model, bool isTraining);
Value modelStateDict(ObjDict* model);
Value modelLoadStateDict(ObjDict* model, ObjDict* stateDict);
ObjList* modelCollectParameters(ObjDict* model);
void modelZeroGrad(ObjDict* model);

// Additional Neural Network Layers & Losses
Value nnBatchNorm1dNative(int argCount, Value* args);
Value nnIdentityNative(int argCount, Value* args);
Value nnSmoothL1LossNative(int argCount, Value* args);
Value nnKLDivLossNative(int argCount, Value* args);

// Forward execution helper for AI training layers (BatchNorm, Identity, Dropout train vs eval)
bool nnForwardTrainingLayers(const char* typeName, ObjDict* dict, int argCount, Value* args, Value* outResult);

// Gradient Clipping (torch.nn.utils.clip_grad_norm_ & clip_grad_value_)
Value torchClipGradNormNative(int argCount, Value* args);
Value torchClipGradValueNative(int argCount, Value* args);

// Modern Optimizers: Lion, Adagrad & Adafactor
Value optimLionNative(int argCount, Value* args);
Value optimAdagradNative(int argCount, Value* args);
Value optimAdafactorNative(int argCount, Value* args);
bool optimStepTraining(ObjDict* opt, const char* typeStr);

// Advanced Learning Rate Schedulers: WarmupCosineLR, ExponentialLR, ReduceLROnPlateau
Value schedulerWarmupCosineLRNative(int argCount, Value* args);
Value schedulerExponentialLRNative(int argCount, Value* args);
Value schedulerReduceLROnPlateauNative(int argCount, Value* args);
bool schedulerStepTraining(ObjDict* sched, const char* typeStr, int argCount, Value* args);

// Mixed-Precision Simulation: torch.cuda.amp.GradScaler
Value ampGradScalerNative(int argCount, Value* args);
bool ampGradScalerDispatch(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// High-Level Training Engine: torch.training.Trainer
Value trainingTrainerNative(int argCount, Value* args);
bool trainerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Module Registration under torchMod
void registerAiTrainingModules(ObjModule* torchMod);

#endif // RUDY_AI_TRAINING_H
