#ifndef RUDY_AI_RMDL_LORA_H
#define RUDY_AI_RMDL_LORA_H

#include "rudy/common.h"
#include <stdint.h>
#include <stdbool.h>

#define RMDL_LORA_MAX_LAYERS 64

typedef struct {
    float* a;       /* [rank * in_dim] down-projection matrix (Row-major) */
    float* b;       /* [out_dim * rank] up-projection matrix (Row-major) */
    int32_t in_dim;
    int32_t out_dim;
    int32_t rank;
    float scale;    /* alpha / rank */
} RmdlLoraProjection;

typedef struct {
    RmdlLoraProjection q_proj;
    RmdlLoraProjection k_proj;
    RmdlLoraProjection v_proj;
    RmdlLoraProjection qkv_proj;
    RmdlLoraProjection out_proj;
    RmdlLoraProjection ssm_out;
    RmdlLoraProjection gate_proj;
    RmdlLoraProjection up_proj;
    RmdlLoraProjection down_proj;
} RmdlLoraLayer;

typedef struct RmdlLoraAdapter {
    char name[128];
    int32_t rank;
    float alpha;
    int32_t n_layers;
    RmdlLoraLayer layers[RMDL_LORA_MAX_LAYERS];
} RmdlLoraAdapter;

/* Lifecycle */
RmdlLoraAdapter* rmdlLoraCreate(int32_t nLayers, int32_t defaultRank, float alpha);
void rmdlLoraFree(RmdlLoraAdapter* adapter);

/* Loading from file (.rmdl or binary .lora) */
RmdlLoraAdapter* rmdlLoraLoad(const char* path);

/* Save to binary .lora */
bool rmdlLoraSave(const RmdlLoraAdapter* adapter, const char* path);
bool rmdlLoraSaveGguf(const RmdlLoraAdapter* adapter, const char* path, const char* arch);

/* Hugging Face PEFT & Apple MLX LoRA interoperability */
bool rmdlLoraExportPeft(const RmdlLoraAdapter* adapter, const char* outDir, const char* baseModelName);
RmdlLoraAdapter* rmdlLoraImportPeft(const char* inDirOrPath);

/* Evaluation: adds alpha/rank * B * (A * in) to out (in-place accumulation).
 * Unbounded: the caller guarantees in/out hold the projection's widths. */
void rmdlLoraApply(const RmdlLoraProjection* proj, const float* in, float* out);

/* Bounds-checked evaluation: `inCapacity`/`outCapacity` are the element counts
 * actually available at `in`/`out`. A projection wider than either buffer (or a
 * non-positive capacity) applies nothing instead of reading/writing past it. */
void rmdlLoraApplyBounded(const RmdlLoraProjection* proj, const float* in, float* out,
                          int64_t inCapacity, int64_t outCapacity);

/* Direct matrix fusion: W += scale * (B * A) */
bool rmdlLoraFuseTensor(float* w, int inDim, int outDim, const char* tensorName, const RmdlLoraAdapter* adapter, float userScaling);

/* Initialization helper for a single projection */
void rmdlLoraInitProjection(RmdlLoraProjection* proj, int32_t in_dim, int32_t out_dim, int32_t rank, float scale);
void rmdlLoraFreeProjection(RmdlLoraProjection* proj);

struct ObjModule;
void registerAiLoraModules(struct ObjModule* torchMod);

#endif // RUDY_AI_RMDL_LORA_H
