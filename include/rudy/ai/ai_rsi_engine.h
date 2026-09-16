// include/rudy/ai/ai_rsi_engine.h
// Rudy Dedicated AI Recursive Self-Improvement (RSI) Framework Engine
#ifndef RUDY_AI_RSI_ENGINE_H
#define RUDY_AI_RSI_ENGINE_H

#include "rudy/core/value.h"
#include "rudy/core/object.h"

#ifdef __cplusplus
extern "C" {
#endif

// Creates an RSI session with target hyperparameters & guardrails
// rsi.create_session(config) -> session dict
Value rsiCreateSessionNative(int argCount, Value* args);

// Executes a single recursive improvement step (generate -> evaluate -> curate -> update -> guard)
// rsi.step(session, tasks) -> step result dict
Value rsiStepNative(int argCount, Value* args);

// Executes the complete self-improvement loop until convergence or max generations
// rsi.run(session, tasks) -> loop summary dict
Value rsiRunNative(int argCount, Value* args);

// Evaluates a candidate model or session against benchmark tasks
// rsi.evaluate(model_or_session, tasks) -> metrics dict
Value rsiEvaluateNative(int argCount, Value* args);

// Filters and synthesizes verified high-quality trajectories into fine-tuning dataset
// rsi.curate_dataset(trajectories, [min_score]) -> list of training pairs
Value rsiCurateDatasetNative(int argCount, Value* args);

// Exports curated trajectories to disk as structured JSON fine-tuning dataset
// rsi.export_dataset(curated_list, file_path) -> number of exported samples
Value rsiExportDatasetNative(int argCount, Value* args);

// Trains and exports a real LoRA adapter (.lora) from an RSI curated dataset
// rsi.train_lora(model_path, out_lora_path, [options]) -> dict
Value rsiTrainLoraNative(int argCount, Value* args);

// Retrains model weights and exports an RMDL model (.rmdl) from an RSI curated dataset
// rsi.retrain_model(model_path, out_rmdl_path, [options]) -> dict
Value rsiRetrainModelNative(int argCount, Value* args);

// Retrieves generation progression telemetry and rollback history
// rsi.get_telemetry(session) -> telemetry dict
Value rsiGetTelemetryNative(int argCount, Value* args);

// Returns the RSI Framework engine version
// rsi.version() -> string
Value rsiVersionNative(int argCount, Value* args);

// Curates positive (chosen) and negative (rejected) preference pairs for Direct Preference Optimization
// rsi.curate_preference_dataset(trajectories, [min_margin]) -> list of preference pairs
Value rsiCuratePreferenceDatasetNative(int argCount, Value* args);

// Exports preference pairs to disk as structured JSON for DPO training
// rsi.export_preference_dataset(preference_pairs, file_path) -> number of exported samples
Value rsiExportPreferenceDatasetNative(int argCount, Value* args);

// Trains and exports a DPO-aligned adapter (.lora) directly from an RSI preference dataset
// rsi.train_dpo(model_path, out_adapter_path, [options]) -> dict
Value rsiTrainDpoNative(int argCount, Value* args);

// Fuses/merges a LoRA adapter directly into a base model (.rmdl) without full retraining
// rsi.merge_lora(base_model_path, lora_adapter_path, out_model_path, [options]) -> dict
Value rsiMergeLoraNative(int argCount, Value* args);

// Exports an interactive HTML & SVG visualizer dashboard from an RSI session
// rsi.export_dashboard(session, out_html_path) -> int/bool
Value rsiExportDashboardNative(int argCount, Value* args);

// Registers the 'rsi' module in the Rudy runtime
void registerBuiltinRsi(void);

// CLI handler for 'rudy rsi' subcommand
int handleRsiCommand(int argc, const char** argv);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_RSI_ENGINE_H
