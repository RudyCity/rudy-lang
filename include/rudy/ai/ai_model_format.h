#ifndef RUDY_AI_MODEL_FORMAT_H
#define RUDY_AI_MODEL_FORMAT_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#define RMDL_MAGIC "RMDL"
#define RMDL_TRAILER "ENDR"
#define RMDL_VERSION 1

// File format flags
#define RMDL_FLAG_FP64    0x0001
#define RMDL_FLAG_FP32    0x0002
#define RMDL_FLAG_INT8    0x0004
#define RMDL_FLAG_INT4    0x0008
#define RMDL_FLAG_BIT1    0x0010
#define RMDL_FLAG_TERNARY 0x0020
#define RMDL_FLAG_INT2    0x0040
#define RMDL_FLAG_INT3    0x0080
#define RMDL_FLAG_INT5    0x0100
#define RMDL_FLAG_INT6    0x0200
#define RMDL_FLAG_INT7    0x0400
#define RMDL_FLAG_FP16    0x0800
#define RMDL_FLAG_BF16    0x1000
#define RMDL_FLAG_BIT05   0x2000 // 0.5-bit  (16 weights / byte via Vector Quantization)
#define RMDL_FLAG_BIT025  0x4000 // 0.25-bit (32 weights / byte via Vector Quantization)
#define RMDL_FLAG_BIT0125 0x8000 // 0.125-bit (64 weights / byte via Vector Quantization)

// Noise-Reduction & Optimization Flags (Upper 16 bits)
#define RMDL_FLAG_MIXED_PRECISION 0x00010000 // Sensitive layers (embedding, lm_head, norms) preserved at INT8/FP16
#define RMDL_FLAG_BLOCK_SCALED    0x00020000 // Fine-grained block/group scaling (e.g. 64 or 128 elements per scale)
#define RMDL_FLAG_OUTLIER_FILTER  0x00040000 // Outlier deadzone & clipping applied
#define RMDL_FLAG_NOISE_OPTIMIZED 0x00080000 // Full noise-reduction pipeline active
#define RMDL_FLAG_PRUNED          0x00100000 // Model has magnitude or structured weight pruning applied
#define RMDL_FLAG_Q8_0            0x00200000 // Block-level 32-element INT8 with FP16 scale (GGML Q8_0 parity)
#define RMDL_FLAG_Q4_0            0x00400000 // Block-level 32-element 4-bit with FP16 scale (GGML Q4_0 parity)
#define RMDL_FLAG_Q3_0            0x00800000 // Block-level 32-element 3-bit with FP16 scale (14 bytes/block)
#define RMDL_FLAG_Q2_0            0x01000000 // Block-level 32-element 2-bit with FP16 scale (10 bytes/block)
#define RMDL_FLAG_Q1_0            0x02000000 // Block-level 32-element 1-bit with FP16 scale (6 bytes/block)
#define RMDL_FLAG_Q05_0           0x04000000 // Block-level 64-element 0.5-bit with FP16 scale (6 bytes/block)
#define RMDL_FLAG_Q025_0          0x08000000 // Block-level 128-element 0.25-bit with FP16 scale (6 bytes/block)
#define RMDL_FLAG_Q1_58_0         0x10000000 // Block-level 32-element BitNet b1.58 Ternary with FP16 scale (10 bytes/block)
#define RMDL_FLAG_TOPIC_INDEXED   0x20000000 // Semantic topic/category indexed neural clusters (Sparse FFN)
#define RMDL_FLAG_CEREBELLUM      0x40000000 // Dynamic Cerebellar micro-router gating network (Sparse FFN)
#define RMDL_FLAG_MMAP            0x80000000 // Zero-Copy Memory-Mapped NVMe SSD Streaming
#define RMDL_CEREBELLUM_DEFAULT_RANK 16       // Low-rank bottleneck dimension for cerebellar micro-router
#define RMDL_FLAG_OPTIMIZED_MASK  0x000F0000 // Mask for all optimization flags

#define RMDL_QK8_0 32
#define RMDL_QK4_0 32
#define RMDL_QK3_0 32
#define RMDL_QK2_0 32
#define RMDL_QK1_0 32
#define RMDL_QK1_58_0 32
#define RMDL_QK05_0 64
#define RMDL_QK025_0 128

#pragma pack(push, 1)
typedef struct {
    uint16_t d;          // FP16 delta scale
    int8_t   qs[32];     // 32 quantized int8 weights
} RmdlBlockQ8_0;

typedef struct {
    uint16_t d;          // FP16 delta scale (2 bytes)
    uint8_t  qs[16];     // 32 nibbles / 4-bit weights (16 bytes)
} RmdlBlockQ4_0;

typedef struct {
    uint16_t d;          // FP16 delta scale (2 bytes)
    uint8_t  qs[12];     // 32 3-bit weights (12 bytes)
} RmdlBlockQ3_0;

typedef struct {
    uint16_t d;          // FP16 delta scale (2 bytes)
    uint8_t  qs[8];      // 32 2-bit weights (8 bytes)
} RmdlBlockQ2_0;

typedef struct {
    uint16_t d;          // FP16 delta scale (2 bytes)
    uint8_t  qs[8];      // 32 2-bit ternary weights: 0=0, 1=+1, 2=-1 (8 bytes)
} RmdlBlockQ1_58_0;

typedef struct {
    uint16_t d;          // FP16 delta scale (2 bytes)
    uint8_t  qs[4];      // 32 1-bit weights (4 bytes)
} RmdlBlockQ1_0;

typedef struct {
    uint16_t d;          // FP16 delta scale (2 bytes)
    uint8_t  qs[4];      // 64 weights @ 0.5 bpw (4 bytes)
} RmdlBlockQ05_0;

typedef struct {
    uint16_t d;          // FP16 delta scale (2 bytes)
    uint8_t  qs[4];      // 128 weights @ 0.25 bpw (4 bytes)
} RmdlBlockQ025_0;
#pragma pack(pop)

// Header layout: 64 bytes total
#pragma pack(push, 1)
typedef struct {
    char magic[4];              // "RMDL"
    uint32_t version;           // 1
    uint32_t flags;             // Flags (data type, etc.)
    uint64_t timestamp;         // Creation unix timestamp
    uint32_t layerCount;        // Number of computational layers
    uint32_t tensorCount;       // Number of parameter tensors
    uint64_t totalElements;     // Total scalar parameters
    uint32_t metadataLen;       // Length of metadata section
    uint32_t graphLen;          // Length of graph description
    uint64_t weightsLen;        // Length of raw weights payload
    uint32_t checksum;          // Checksum of payload
    uint32_t vocabCount;        // Number of embedded vocabulary tokens (0 if none)
    uint32_t vocabLen;          // Byte length of embedded vocabulary payload
} RmdlHeader;
#pragma pack(pop)

// C API Core Functions
bool rmdlExportModel(ObjDict* model, const char* filepath, ObjDict* extraMeta);
bool rmdlExportModelEx(ObjDict* model, const char* filepath, ObjDict* extraMeta, uint32_t flags);
Value rmdlLoadModel(const char* filepath);
Value rmdlLoadModelMmap(const char* filepath);
bool rmdlUnmapModel(ObjDict* modelDict);
Value rmdlGetModelInfo(const char* filepath);
bool rmdlCompressModel(const char* inputPath, const char* outputPath, uint32_t targetFlags);

// Native bindings for Rudy language (torch.export_model, torch.load_model, etc.)
Value torchExportModelNative(int argCount, Value* args);
Value torchLoadModelNative(int argCount, Value* args);
Value torchLoadModelMmapNative(int argCount, Value* args);
Value torchCloseModelNative(int argCount, Value* args);
Value torchModelInfoNative(int argCount, Value* args);
Value torchCompressModelNative(int argCount, Value* args);

// CLI handler for `rudy run-model` and `rudy model`
int handleModelCommand(int argc, const char** argv);

// Universal model format converter CLI: `rudy convert <in> -o <out> [options]`
int handleConvertCommand(int argc, const char** argv);

#endif // RUDY_AI_MODEL_FORMAT_H
