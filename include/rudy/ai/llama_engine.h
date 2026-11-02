#ifndef RUDY_LLAMA_ENGINE_H
#define RUDY_LLAMA_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Public Constructor / Destructors
ObjLlamaModel* newLlamaModel(const char* path, int nGpuLayers);
/* Use llama.cpp mmap + supported per-tensor lazy reads for NVMe-backed tiers.
   GPU layers still use native device allocation; lazy applies to marked tensors only. */
ObjLlamaModel* newLlamaModelTiered(const char* path, int nGpuLayers, bool tiered);
/* Experimental native state-preserving migration at a completed decode-token
   boundary. Never invoke while a backend graph is running. Requires matching
   llama.cpp ABI and an opt-in caller; returns false on restore failure. */
bool llamaMigrateNativeContextAtToken(ObjLlamaContext* ctx, int targetGpuLayers);
void closeLlamaModel(ObjLlamaModel* model);
void freeLlamaModel(ObjLlamaModel* model);

/* Clear the static engine caches. VM teardown bulk-frees the heap without
 * walking per-type close paths, so these caches would dangle into the next
 * VM lifetime (found by ASan in the CI sanitizer run). */
void llamaEngineResetCaches(void);
/* Set the native model cache capacity (1..8 slots, LRU eviction; default 1
 * reproduces the historical single-model behavior). The multi-model serving
 * registry raises this so hot models stay resident. */
void llamaEngineSetCacheCapacity(int capacity);

ObjLlamaContext* newLlamaContext(ObjLlamaModel* model, int nCtx, int nBatch, int nThreads,
                                 double temp, double topP, int topK, double minP, double repeatPenalty);
void closeLlamaContext(ObjLlamaContext* ctx);
void freeLlamaContext(ObjLlamaContext* ctx);
void llamaContextUpdateSampler(ObjLlamaContext* ctx, double temp, double topP, int topK, double minP, double repeatPenalty);

// Module Initialization
void initLlamaEngineModules(void);

// Native API functions for 'llama' module
Value llamaIsAvailableNative(int argc, Value* args);
Value llamaVersionNative(int argc, Value* args);
Value llamaLoadNative(int argc, Value* args);
Value llamaBackendsNative(int argc, Value* args);

// Operations on Model & Context
Value llamaModelTokenize(ObjLlamaModel* model, const char* text, bool addSpecial);
Value llamaModelDetokenize(ObjLlamaModel* model, ObjList* tokens);
Value llamaModelInfo(ObjLlamaModel* model);
Value llamaModelGenerate(ObjLlamaModel* model, const char* prompt, int maxTokens, double temp, double topP, ObjList* stopTokens, const char* grammar);
Value llamaModelGenerateWithImages(ObjLlamaModel* model, ObjList* imagePaths,
                                   const char* prompt, const char* mmprojPath,
                                   int maxTokens, double temp, double topP,
                                   int topK, double minP, double repeatPenalty,
                                   ObjList* stopTokens, bool noThink);
Value llamaModelLoadLora(ObjLlamaModel* model, const char* loraPath, double scale);

Value llamaContextGenerate(ObjLlamaContext* ctx, const char* prompt, int maxTokens, double temp, double topP, ObjList* stopTokens);
Value llamaContextGenerateEx(ObjLlamaContext* ctx, const char* prompt, int maxTokens, double temp, double topP, ObjList* stopTokens, const char* grammar);
Value llamaContextStream(ObjLlamaContext* ctx, const char* prompt, int maxTokens, double temp, double topP);
typedef bool (*LlamaStreamTokenCallback)(const char* piece, int pieceLen, void* userData);
int llamaContextStreamWithCallback(ObjLlamaContext* ctx, const char* prompt, int maxTokens,
                                   double temp, double topP, ObjList* stopTokens,
                                   LlamaStreamTokenCallback callback, void* userData);
Value llamaContextEmbeddings(ObjLlamaContext* ctx, const char* text);
Value llamaContextTopLogits(ObjLlamaContext* ctx, const char* prompt, int topK);
Value llamaContextStats(ObjLlamaContext* ctx);
Value llamaContextClearKV(ObjLlamaContext* ctx);
Value llamaContextLoadLora(ObjLlamaContext* ctx, const char* loraPath, double scale);

#endif // RUDY_LLAMA_ENGINE_H
