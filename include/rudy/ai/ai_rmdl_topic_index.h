#ifndef RUDY_AI_RMDL_TOPIC_INDEX_H
#define RUDY_AI_RMDL_TOPIC_INDEX_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#include <stdint.h>
#include <stdbool.h>

#define RMDL_MAX_TOPICS 16
#define RMDL_TOPIC_CENTROID_DIM 64
#define RMDL_TOPIC_NAME_MAX 32
#define RMDL_TOPIC_INDEX_MAGIC 0x544F5043 // "TOPC"

typedef struct {
    char name[RMDL_TOPIC_NAME_MAX];
    int64_t startNeuron;
    int64_t neuronCount;
    float centroid[RMDL_TOPIC_CENTROID_DIM];
    float lastScore;
} RmdlTopicCategory;

#ifndef RMDL_CEREBELLUM_DEFAULT_RANK
#define RMDL_CEREBELLUM_DEFAULT_RANK 16
#endif

typedef struct {
    int32_t rank;          // Low-rank bottleneck dimension (default 16)
    int32_t numBlocks;     // Total 32-neuron blocks in FFN = intermediateDim / 32
    int64_t hiddenDim;     // Input dimension (e.g. 2048)
    float threshold;       // Activation gate threshold (default 0.05)
    float* weightA;        // [hiddenDim * rank] projection weights
    float* weightB;        // [rank * numBlocks] projection weights
} RmdlCerebellumGate;

typedef struct {
    uint32_t magic;
    int32_t numTopics;
    int32_t centroidDim;
    int32_t topK;
    int64_t hiddenDim;
    int64_t intermediateDim;
    int64_t universalCount; // Number of universal core neurons (always active)
    float coreRatio;
    float threshold;
    float activeGain;       // Precomputed lateral excitatory neuromodulation gain
    float inactiveGain;     // Precomputed resting baseline manifold gain
    RmdlTopicCategory categories[RMDL_MAX_TOPICS];
    float* projMatrix;      // [hiddenDim * centroidDim] projection weights
    RmdlCerebellumGate* cerebellum; // Optional micro-cerebellar dynamic gating network
} RmdlTopicIndex;

#ifdef __cplusplus
extern "C" {
#endif

// Create an initialized Topic Index with standard semantic categories
RmdlTopicIndex* rmdlTopicIndexCreate(int64_t hiddenDim, int64_t intermediateDim, int numTopics, float coreRatio);

// Destroy topic index and free allocated resources
void rmdlTopicIndexFree(RmdlTopicIndex* idx);

// Create an initialized Cerebellar Micro-Router Gating Network
RmdlCerebellumGate* rmdlCerebellumCreate(int64_t hiddenDim, int64_t intermediateDim, int rank, float threshold);

// Destroy cerebellar micro-router and free allocated weights
void rmdlCerebellumFree(RmdlCerebellumGate* cb);

// Predict active blocks using low-rank AVX2 projection: WA -> ReLU -> WB -> blockMask
// blockMask: byte array of size cb->numBlocks (1 = compute, 0 = skip)
void rmdlCerebellumPredict(const RmdlCerebellumGate* cb, const float* hiddenState, uint8_t* blockMask, int64_t coreBlocks);

// Attach a cerebellar micro-router to a topic index
void rmdlTopicIndexAttachCerebellum(RmdlTopicIndex* idx, RmdlCerebellumGate* cb);

// Route a hidden state vector to active topic categories and generate active neuron mask
// activeMask: byte array of size intermediateDim (1 = compute, 0 = skip)
// outScores: optional float array of size numTopics to receive affinity scores
void rmdlTopicIndexRoute(RmdlTopicIndex* idx, const float* hiddenState, uint8_t* activeMask, float* outScores);

// Binary serialization / deserialization for RMDL storage
size_t rmdlTopicIndexSerialize(const RmdlTopicIndex* idx, uint8_t* buffer, size_t maxLen);
RmdlTopicIndex* rmdlTopicIndexDeserialize(const uint8_t* data, size_t len);

// Format human-readable info string for CLI output
void rmdlTopicIndexGetSummary(const RmdlTopicIndex* idx, char* outBuf, size_t maxLen);

// Category-aware Sparse GEMV kernel: only compute outputs for active rows/neurons
void rmdlDispatchSparseGemv(const float* in, ObjTensor* t, float* out, int64_t inDim, int64_t outDim, const uint8_t* activeMask);

// Category-aware Sparse SwiGLU activation & fusion with precomputed lateral gains
void rmdlSparseSwiglu(float* gateBuf, const float* upBuf, int64_t ffnDim, const uint8_t* activeMask, float activeGain, float inactiveGain);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_RMDL_TOPIC_INDEX_H
