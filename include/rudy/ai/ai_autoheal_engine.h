// include/rudy/ai_autoheal_engine.h
// Rudy Dedicated AI Code Check & Autonomous Auto-Healing Training Framework
#ifndef RUDY_AI_AUTOHEAL_ENGINE_H
#define RUDY_AI_AUTOHEAL_ENGINE_H

#include "rudy/core/value.h"
#include "rudy/core/object.h"

#ifdef __cplusplus
extern "C" {
#endif

// Generates synthetic codebase anomaly and healing training dataset
// autoheal.generate_dataset(options) -> list of training pair dicts
Value autohealGenerateDatasetNative(int argCount, Value* args);

// Trains neural auto-healing model on dataset with loss & accuracy tracking
// autoheal.train(dataset, config) -> model dict
Value autohealTrainNative(int argCount, Value* args);

// Exports trained auto-healing model to binary .rmdl format
// autoheal.save_model(model, filepath) -> bool
Value autohealSaveModelNative(int argCount, Value* args);

// Loads auto-healing model from binary .rmdl format
// autoheal.load_model(filepath) -> model dict
Value autohealLoadModelNative(int argCount, Value* args);

// Predicts healed code patch for a given codebase anomaly
// autoheal.predict(model, anomaly) -> patch dict
Value autohealPredictNative(int argCount, Value* args);

// Benchmarks model performance across diverse defect test suites
// autoheal.evaluate(model, test_cases) -> evaluation metrics dict
Value autohealEvaluateNative(int argCount, Value* args);

// Returns the AutoHeal framework engine version
// autoheal.version() -> string
Value autohealVersionNative(int argCount, Value* args);

// Registers the 'autoheal' module in the Rudy runtime
void registerBuiltinAutoHeal(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_AUTOHEAL_ENGINE_H
