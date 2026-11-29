#include "rudy/ai/ai_rmdl_to_mlx.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/ai_rmdl_to_safetensors.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_rmdl_vocab.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/core/memory.h"
#include "rudy/core/tempfile.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#ifdef _WIN32
#include <direct.h>
#define MKDIR(dir) _mkdir(dir)
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#include <sys/stat.h>
#define MKDIR(dir) mkdir(dir, 0777)
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

typedef struct {
    char typeName[64];
    int32_t inFeatures;
    int32_t outFeatures;
    uint8_t hasBias;
    double eps;
    double momentum;
    double dropoutP;
    int32_t weightTensorIdx;
    int32_t biasTensorIdx;
    int32_t meanTensorIdx;
    int32_t varTensorIdx;
} RmdlSerializedLayer;

typedef struct {
    char name[128];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t offset;
} RmdlTensorMeta;

static void mapGgufNameToMlx(const char* inName, char* outName, size_t maxLen) {
    if (!inName || !outName || maxLen == 0) return;

    if (strcmp(inName, "token_embd.weight") == 0) {
        strncpy(outName, "model.embed_tokens.weight", maxLen - 1);
        outName[maxLen - 1] = '\0';
        return;
    }
    if (strcmp(inName, "output_norm.weight") == 0) {
        strncpy(outName, "model.norm.weight", maxLen - 1);
        outName[maxLen - 1] = '\0';
        return;
    }
    if (strcmp(inName, "output.weight") == 0) {
        strncpy(outName, "lm_head.weight", maxLen - 1);
        outName[maxLen - 1] = '\0';
        return;
    }

    int layer = 0;
    if (sscanf(inName, "blk.%d.", &layer) == 1) {
        const char* sub = strstr(inName + 4, ".");
        if (sub) {
            sub++; // skip '.'
            if (strcmp(sub, "attn_q.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.self_attn.q_proj.weight", layer);
                return;
            }
            if (strcmp(sub, "attn_k.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.self_attn.k_proj.weight", layer);
                return;
            }
            if (strcmp(sub, "attn_v.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.self_attn.v_proj.weight", layer);
                return;
            }
            if (strcmp(sub, "attn_output.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.self_attn.o_proj.weight", layer);
                return;
            }
            if (strcmp(sub, "ffn_gate.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.mlp.gate_proj.weight", layer);
                return;
            }
            if (strcmp(sub, "ffn_up.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.mlp.up_proj.weight", layer);
                return;
            }
            if (strcmp(sub, "ffn_down.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.mlp.down_proj.weight", layer);
                return;
            }
            if (strcmp(sub, "attn_norm.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.input_layernorm.weight", layer);
                return;
            }
            if (strcmp(sub, "ffn_norm.weight") == 0) {
                snprintf(outName, maxLen, "model.layers.%d.post_attention_layernorm.weight", layer);
                return;
            }
        }
    }

    // Default: keep original name
    strncpy(outName, inName, maxLen - 1);
    outName[maxLen - 1] = '\0';
}

static void escapeJsonToken(const char* inStr, char* outBuf, size_t outMax) {
    if (!inStr || !outBuf || outMax == 0) return;
    size_t o = 0;
    for (size_t i = 0; inStr[i] && o + 8 < outMax; i++) {
        unsigned char c = (unsigned char)inStr[i];
        if (c == '\"') {
            outBuf[o++] = '\\'; outBuf[o++] = '\"';
        } else if (c == '\\') {
            outBuf[o++] = '\\'; outBuf[o++] = '\\';
        } else if (c == '\b') {
            outBuf[o++] = '\\'; outBuf[o++] = 'b';
        } else if (c == '\f') {
            outBuf[o++] = '\\'; outBuf[o++] = 'f';
        } else if (c == '\n') {
            outBuf[o++] = '\\'; outBuf[o++] = 'n';
        } else if (c == '\r') {
            outBuf[o++] = '\\'; outBuf[o++] = 'r';
        } else if (c == '\t') {
            outBuf[o++] = '\\'; outBuf[o++] = 't';
        } else if (c < 32) {
            snprintf(outBuf + o, outMax - o, "\\u%04x", c);
            o += 6;
        } else {
            outBuf[o++] = (char)c;
        }
    }
    outBuf[o] = '\0';
}

static bool readTensorDataFp32Mlx(FILE* fIn, uint32_t flags, int64_t totalElements, float* outFp32) {
    if (!fIn || !outFp32 || totalElements <= 0) return false;

    if (flags == RMDL_FLAG_FP64) {
        double* dBuf = (double*)malloc((size_t)totalElements * sizeof(double));
        if (!dBuf) return false;
        if (fread(dBuf, sizeof(double), (size_t)totalElements, fIn) != (size_t)totalElements) {
            free(dBuf);
            return false;
        }
        for (int64_t i = 0; i < totalElements; i++) outFp32[i] = (float)dBuf[i];
        free(dBuf);
        return true;
    }

    if (flags == RMDL_FLAG_FP32) {
        return fread(outFp32, sizeof(float), (size_t)totalElements, fIn) == (size_t)totalElements;
    }

    float qScale = 1.0f;
    void* rawBytes = NULL;
    size_t rawLen = 0;
    if (!rmdlReadQuantizedTensorData(fIn, flags, totalElements, &qScale, &rawBytes, &rawLen)) {
        return false;
    }

    const uint8_t* raw = (const uint8_t*)rawBytes;
    if ((flags & RMDL_FLAG_Q8_0) || (flags & RMDL_FLAG_Q4_0) ||
        (flags & RMDL_FLAG_Q3_0) || (flags & RMDL_FLAG_Q2_0) || (flags & RMDL_FLAG_Q1_58_0) ||
        (flags & RMDL_FLAG_Q1_0) || (flags & RMDL_FLAG_Q05_0) || (flags & RMDL_FLAG_Q025_0)) {
        dequantizeRowBlock(flags, raw, outFp32, totalElements);
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* sraw = (const int8_t*)raw;
        for (int64_t i = 0; i < totalElements; i++) outFp32[i] = (float)sraw[i] * qScale;
    } else if (flags & RMDL_FLAG_FP16) {
        const uint16_t* hraw = (const uint16_t*)raw;
        for (int64_t i = 0; i < totalElements; i++) outFp32[i] = rmdlFp16ToFloat(hraw[i]);
    } else {
        int nBits = rmdlFlagToBits(flags);
        if (nBits <= 0) nBits = 4;
        RudyBitReader br;
        rmdlBitReaderInit(&br, raw);
        for (int64_t i = 0; i < totalElements; i++) {
            uint32_t code = rmdlBitReaderRead(&br, nBits);
            int q = rmdlDequantizeInt(code, nBits);
            outFp32[i] = (float)q * qScale;
        }
    }

    free(rawBytes);
    return true;
}

static bool isMlxQuantizable(const char* mlxName, uint32_t ndim, const uint64_t* shape) {
    if (ndim != 2 || (shape[1] % 32 != 0)) return false;
    if (strstr(mlxName, "self_attn") || strstr(mlxName, "mlp") || strstr(mlxName, "linear")) return true;
    return false;
}

bool convertRmdlToMlx(const char* rmdlPath, const char* outDir, const char* precision, RmdlToMlxStats* stats) {
    return convertRmdlToMlxEx(rmdlPath, outDir, precision, NULL, 1.0f, stats);
}

bool convertRmdlToMlxEx(const char* rmdlPath, const char* outDir, const char* precision, const char* loraPath, float loraScale, RmdlToMlxStats* stats) {
    if (!rmdlPath || !outDir) return false;
    clock_t cStart = clock();

    FILE* fIn = fopen(rmdlPath, "rb");
    if (!fIn) {
        fprintf(stderr, "[RMDL->MLX] Error: Failed to open '%s'\n", rmdlPath);
        return false;
    }

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, fIn) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {
        fprintf(stderr, "[RMDL->MLX] Error: '%s' is not a valid RMDL container\n", rmdlPath);
        fclose(fIn);
        return false;
    }
    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */
    if (header.version > RMDL_VERSION) {
        fprintf(stderr, "[RMDL->MLX] Error: '%s' is RMDL v%u; this build supports v%d (refusing future version)\n",
                rmdlPath, header.version, RMDL_VERSION);
        fclose(fIn);
        return false;
    }

    char* metaBuf = NULL;
    if (header.metadataLen > 0) {
        metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
        if (metaBuf) {
            size_t metaGot = fread(metaBuf, 1, (size_t)header.metadataLen, fIn);
            metaBuf[metaGot] = '\0';
        }
    }

    // Skip layer graph
    if (header.layerCount > 0) {
        size_t sLayerSize = header.layerCount * sizeof(RmdlSerializedLayer);
        FSEEK64(fIn, (int64_t)sLayerSize, SEEK_CUR);
    }

    // Read tensor table
    RmdlTensorMeta* tensors = (RmdlTensorMeta*)calloc(header.tensorCount, sizeof(RmdlTensorMeta));
    if (!tensors && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        fclose(fIn);
        return false;
    }

    uint64_t totalParamSum = 0;
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        uint32_t nameLen = 0;
        if (fread(&nameLen, sizeof(uint32_t), 1, fIn) != 1) break;
        if (nameLen >= sizeof(tensors[t].name)) nameLen = (uint32_t)(sizeof(tensors[t].name) - 1);
        if (fread(tensors[t].name, 1, (size_t)nameLen, fIn) != (size_t)nameLen) break;
        tensors[t].name[nameLen] = '\0';
        if (fread(&tensors[t].ndim, sizeof(uint32_t), 1, fIn) != 1) break;
        if (fread(tensors[t].shape, sizeof(uint64_t), 8, fIn) != 8) break;
        if (fread(&tensors[t].totalElements, sizeof(uint64_t), 1, fIn) != 1) break;
        if (fread(&tensors[t].offset, sizeof(uint64_t), 1, fIn) != 1) break;
        totalParamSum += tensors[t].totalElements;
    }

    // Architecture parameters
    char arch[64] = "LlamaForCausalLM";
    char modelType[64] = "llama";
    uint32_t blockCount = header.layerCount > 2 ? header.layerCount - 2 : header.layerCount;
    if (blockCount == 0) blockCount = 1;
    uint32_t embeddingDim = 4096;
    uint32_t headCount = 32;
    uint32_t kvHeads = 8;
    uint32_t vocabSize = 32000;
    uint32_t ffnDim = 11008;

    if (metaBuf) {
        char* p = strstr(metaBuf, "architecture=");
        if (p) {
            char tempArch[64] = {0};
            sscanf(p + 13, "%63[^;]", tempArch);
            if (strstr(tempArch, "qwen") || strstr(tempArch, "Qwen")) {
                strcpy(arch, "Qwen2ForCausalLM");
                strcpy(modelType, "qwen2");
            }
        }
        p = strstr(metaBuf, "layers=");
        if (p) sscanf(p + 7, "%u", &blockCount);
        p = strstr(metaBuf, "dim=");
        if (p) sscanf(p + 4, "%u", &embeddingDim);
        p = strstr(metaBuf, "heads=");
        if (p) sscanf(p + 6, "%u", &headCount);
        p = strstr(metaBuf, "kv_heads=");
        if (p) sscanf(p + 9, "%u", &kvHeads);
        p = strstr(metaBuf, "vocab_size=");
        if (p) sscanf(p + 11, "%u", &vocabSize);
        p = strstr(metaBuf, "intermediate_dim=");
        if (p) sscanf(p + 17, "%u", &ffnDim);
    }
    if (ffnDim == 0 && embeddingDim > 0) ffnDim = embeddingDim * 4;

    bool is8Bit = (precision && (strcmp(precision, "8bit") == 0 || strcmp(precision, "int8") == 0 || strcmp(precision, "q8") == 0));
    bool is4Bit = (precision && (strcmp(precision, "4bit") == 0 || strcmp(precision, "int4") == 0 || strcmp(precision, "q4") == 0));
    bool isF32 = (precision && (strcmp(precision, "f32") == 0 || strcmp(precision, "fp32") == 0));
    bool isF16 = (!is4Bit && !is8Bit && !isF32); // default is f16
    (void)isF16;
    const char* defaultDtypeStr = isF32 ? "F32" : "F16";
    size_t defaultElemBytes = isF32 ? 4 : 2;

    // Load LoRA adapter if requested
    RmdlLoraAdapter* lora = (loraPath && loraPath[0]) ? rmdlLoraLoad(loraPath) : NULL;
    if (loraPath && loraPath[0] && !lora) {
        fprintf(stderr, "[RMDL->MLX] Warning: Failed to load LoRA adapter '%s', continuing without LoRA.\n", loraPath);
    }

    // Create target directory
    MKDIR(outDir);

    // 1. Write config.json
    char cfgPath[512];
    snprintf(cfgPath, sizeof(cfgPath), "%s/config.json", outDir);
    FILE* fCfg = rudyOpenReservedForText(cfgPath);
    if (fCfg) {
        if (is4Bit || is8Bit) {
            fprintf(fCfg, "{\n"
                          "  \"architectures\": [\n    \"%s\"\n  ],\n"
                          "  \"hidden_size\": %u,\n"
                          "  \"num_hidden_layers\": %u,\n"
                          "  \"num_attention_heads\": %u,\n"
                          "  \"num_key_value_heads\": %u,\n"
                          "  \"vocab_size\": %u,\n"
                          "  \"intermediate_size\": %u,\n"
                          "  \"model_type\": \"%s\",\n"
                          "  \"quantization\": {\n"
                          "    \"bits\": %d,\n"
                          "    \"group_size\": 32\n"
                          "  }\n"
                          "}\n",
                    arch, embeddingDim, blockCount, headCount, kvHeads, vocabSize, ffnDim, modelType,
                    is8Bit ? 8 : 4);
        } else {
            fprintf(fCfg, "{\n"
                          "  \"architectures\": [\n    \"%s\"\n  ],\n"
                          "  \"hidden_size\": %u,\n"
                          "  \"num_hidden_layers\": %u,\n"
                          "  \"num_attention_heads\": %u,\n"
                          "  \"num_key_value_heads\": %u,\n"
                          "  \"vocab_size\": %u,\n"
                          "  \"intermediate_size\": %u,\n"
                          "  \"model_type\": \"%s\"\n"
                          "}\n",
                    arch, embeddingDim, blockCount, headCount, kvHeads, vocabSize, ffnDim, modelType);
        }
        fclose(fCfg);
    }

    // 1b. Write companion tokenizer_config.json for Apple MLX / Hugging Face tools
    char tokPath[512];
    snprintf(tokPath, sizeof(tokPath), "%s/tokenizer_config.json", outDir);
    FILE* fTok = rudyOpenReservedForText(tokPath);
    if (fTok) {
        fprintf(fTok, "{\n"
                      "  \"add_bos_token\": true,\n"
                      "  \"add_eos_token\": false,\n"
                      "  \"bos_token\": \"<s>\",\n"
                      "  \"clean_up_tokenization_spaces\": false,\n"
                      "  \"eos_token\": \"</s>\",\n"
                      "  \"model_max_length\": 131072,\n"
                      "  \"tokenizer_class\": \"LlamaTokenizerFast\",\n"
                      "  \"unk_token\": \"<unk>\"\n"
                      "}\n");
        fclose(fTok);
    }

    // 1c. Write companion special_tokens_map.json
    char specPath[512];
    snprintf(specPath, sizeof(specPath), "%s/special_tokens_map.json", outDir);
    FILE* fSpec = rudyOpenReservedForText(specPath);
    if (fSpec) {
        fprintf(fSpec, "{\n"
                       "  \"bos_token\": \"<s>\",\n"
                       "  \"eos_token\": \"</s>\",\n"
                       "  \"unk_token\": \"<unk>\"\n"
                       "}\n");
        fclose(fSpec);
    }

    // 1d. Write companion vocab.json and tokenizer.json if vocabulary is present
    RmdlVocab* vocab = rmdlVocabLoad(rmdlPath);
    if (vocab && vocab->count > 0) {
        char vocabPath[512];
        snprintf(vocabPath, sizeof(vocabPath), "%s/vocab.json", outDir);
        FILE* fVoc = rudyOpenReservedForText(vocabPath);
        if (fVoc) {
            fprintf(fVoc, "{\n");
            char escTok[512];
            for (int32_t i = 0; i < vocab->count; i++) {
                const char* tok = (vocab->id_to_token && vocab->id_to_token[i]) ? vocab->id_to_token[i] : "";
                escapeJsonToken(tok, escTok, sizeof(escTok));
                fprintf(fVoc, "  \"%s\": %d%s\n", escTok, (int)i, (i + 1 < vocab->count) ? "," : "");
            }
            fprintf(fVoc, "}\n");
            fclose(fVoc);
        }

        char tokJsonPath[512];
        snprintf(tokJsonPath, sizeof(tokJsonPath), "%s/tokenizer.json", outDir);
        FILE* fTJson = rudyOpenReservedForText(tokJsonPath);
        if (fTJson) {
            fprintf(fTJson, "{\n"
                            "  \"version\": \"1.0\",\n"
                            "  \"truncation\": null,\n"
                            "  \"padding\": null,\n"
                            "  \"added_tokens\": [],\n"
                            "  \"normalizer\": null,\n"
                            "  \"pre_tokenizer\": null,\n"
                            "  \"post_processor\": null,\n"
                            "  \"decoder\": null,\n"
                            "  \"model\": {\n"
                            "    \"type\": \"BPE\",\n"
                            "    \"dropout\": null,\n"
                            "    \"unk_token\": \"<unk>\",\n"
                            "    \"continuing_subword_prefix\": null,\n"
                            "    \"end_of_word_suffix\": null,\n"
                            "    \"fuse_unk\": false,\n"
                            "    \"byte_fallback\": false,\n"
                            "    \"vocab\": {\n");
            char escTok[512];
            for (int32_t i = 0; i < vocab->count; i++) {
                const char* tok = (vocab->id_to_token && vocab->id_to_token[i]) ? vocab->id_to_token[i] : "";
                escapeJsonToken(tok, escTok, sizeof(escTok));
                fprintf(fTJson, "      \"%s\": %d%s\n", escTok, (int)i, (i + 1 < vocab->count) ? "," : "");
            }
            fprintf(fTJson, "    },\n"
                            "    \"merges\": []\n"
                            "  }\n"
                            "}\n");
            fclose(fTJson);
        }
        rmdlVocabFree(vocab);
    }

    // 2. Write model.safetensors
    char safePath[512];
    snprintf(safePath, sizeof(safePath), "%s/model.safetensors", outDir);

    size_t jsonCap = 8192;
    size_t jsonLen = 0;
    char* jsonBuf = (char*)malloc(jsonCap);
    if (!jsonBuf) {
        if (lora) rmdlLoraFree(lora);
        if (tensors) free(tensors);
        if (metaBuf) free(metaBuf);
        fclose(fIn);
        return false;
    }

    strcpy(jsonBuf, "{\"__metadata__\":{\"format\":\"mlx\",\"producer\":\"RudyLang\"}");
    jsonLen = strlen(jsonBuf);

    uint64_t currentOffset = 0;
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        char mlxName[128];
        mapGgufNameToMlx(tensors[t].name, mlxName, sizeof(mlxName));
        bool q8 = is8Bit && isMlxQuantizable(mlxName, tensors[t].ndim, tensors[t].shape);
        bool q4 = is4Bit && isMlxQuantizable(mlxName, tensors[t].ndim, tensors[t].shape);
        if (q8) {
            uint32_t rows = (uint32_t)tensors[t].shape[0];
            uint32_t cols = (uint32_t)tensors[t].shape[1];
            uint64_t wBytes = (uint64_t)rows * cols * sizeof(uint8_t);
            uint64_t sBytes = (uint64_t)rows * (cols / 32) * sizeof(uint16_t);
            uint64_t bBytes = (uint64_t)rows * (cols / 32) * sizeof(uint16_t);

            char prefix[128];
            strncpy(prefix, mlxName, sizeof(prefix) - 1);
            prefix[sizeof(prefix) - 1] = '\0';
            char* dotW = strstr(prefix, ".weight");
            if (dotW) *dotW = '\0';

            char entry[1024];
            snprintf(entry, sizeof(entry),
                     ",\"%s\":{\"dtype\":\"U8\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}"
                     ",\"%s.scales\":{\"dtype\":\"F16\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}"
                     ",\"%s.biases\":{\"dtype\":\"F16\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
                     mlxName, rows, cols, (unsigned long long)currentOffset, (unsigned long long)(currentOffset + wBytes),
                     prefix, rows, cols / 32, (unsigned long long)(currentOffset + wBytes), (unsigned long long)(currentOffset + wBytes + sBytes),
                     prefix, rows, cols / 32, (unsigned long long)(currentOffset + wBytes + sBytes), (unsigned long long)(currentOffset + wBytes + sBytes + bBytes));
            currentOffset += wBytes + sBytes + bBytes;

            size_t elen = strlen(entry);
            if (jsonLen + elen + 2 >= jsonCap) {
                jsonCap = (jsonCap + elen + 8192) * 2;
                char* nb = (char*)realloc(jsonBuf, jsonCap);
                if (!nb) {
                    free(jsonBuf);
                    if (lora) rmdlLoraFree(lora);
                    if (tensors) free(tensors);
                    if (metaBuf) free(metaBuf);
                    fclose(fIn);
                    return false;
                }
                jsonBuf = nb;
            }
            strcat(jsonBuf, entry);
            jsonLen += elen;
        } else if (q4) {
            uint32_t rows = (uint32_t)tensors[t].shape[0];
            uint32_t cols = (uint32_t)tensors[t].shape[1];
            uint64_t wBytes = (uint64_t)rows * (cols / 8) * sizeof(uint32_t);
            uint64_t sBytes = (uint64_t)rows * (cols / 32) * sizeof(uint16_t);
            uint64_t bBytes = (uint64_t)rows * (cols / 32) * sizeof(uint16_t);

            char prefix[128];
            strncpy(prefix, mlxName, sizeof(prefix) - 1);
            prefix[sizeof(prefix) - 1] = '\0';
            char* dotW = strstr(prefix, ".weight");
            if (dotW) *dotW = '\0';

            char entry[1024];
            snprintf(entry, sizeof(entry),
                     ",\"%s\":{\"dtype\":\"U32\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}"
                     ",\"%s.scales\":{\"dtype\":\"F16\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}"
                     ",\"%s.biases\":{\"dtype\":\"F16\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
                     mlxName, rows, cols / 8, (unsigned long long)currentOffset, (unsigned long long)(currentOffset + wBytes),
                     prefix, rows, cols / 32, (unsigned long long)(currentOffset + wBytes), (unsigned long long)(currentOffset + wBytes + sBytes),
                     prefix, rows, cols / 32, (unsigned long long)(currentOffset + wBytes + sBytes), (unsigned long long)(currentOffset + wBytes + sBytes + bBytes));
            currentOffset += wBytes + sBytes + bBytes;

            size_t elen = strlen(entry);
            if (jsonLen + elen + 2 >= jsonCap) {
                jsonCap = (jsonCap + elen + 8192) * 2;
                char* nb = (char*)realloc(jsonBuf, jsonCap);
                if (!nb) {
                    free(jsonBuf);
                    if (lora) rmdlLoraFree(lora);
                    if (tensors) free(tensors);
                    if (metaBuf) free(metaBuf);
                    fclose(fIn);
                    return false;
                }
                jsonBuf = nb;
            }
            strcat(jsonBuf, entry);
            jsonLen += elen;
        } else {
            uint64_t tBytes = tensors[t].totalElements * defaultElemBytes;
            uint64_t offStart = currentOffset;
            uint64_t offEnd = currentOffset + tBytes;
            currentOffset = offEnd;

            char shapeStr[128] = "[";
            uint32_t nd = tensors[t].ndim > 0 ? tensors[t].ndim : 1;
            for (uint32_t d = 0; d < nd; d++) {
                char dimBuf[32];
                snprintf(dimBuf, sizeof(dimBuf), "%llu%s", (unsigned long long)tensors[t].shape[d], (d + 1 < nd) ? "," : "");
                strncat(shapeStr, dimBuf, sizeof(shapeStr) - strlen(shapeStr) - 1);
            }
            strncat(shapeStr, "]", sizeof(shapeStr) - strlen(shapeStr) - 1);

            char entry[512];
            snprintf(entry, sizeof(entry), ",\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}",
                     mlxName, defaultDtypeStr, shapeStr, (unsigned long long)offStart, (unsigned long long)offEnd);

            size_t elen = strlen(entry);
            if (jsonLen + elen + 2 >= jsonCap) {
                jsonCap = (jsonCap + elen + 8192) * 2;
                char* nb = (char*)realloc(jsonBuf, jsonCap);
                if (!nb) {
                    free(jsonBuf);
                    if (lora) rmdlLoraFree(lora);
                    if (tensors) free(tensors);
                    if (metaBuf) free(metaBuf);
                    fclose(fIn);
                    return false;
                }
                jsonBuf = nb;
            }
            strcat(jsonBuf, entry);
            jsonLen += elen;
        }
    }
    strcat(jsonBuf, "}");
    jsonLen = strlen(jsonBuf);

    FILE* fOut = rudyOpenReservedForWrite(safePath);
    if (!fOut) {
        fprintf(stderr, "[RMDL->MLX] Error: Failed to open '%s'\n", safePath);
        free(jsonBuf);
        if (lora) rmdlLoraFree(lora);
        if (tensors) free(tensors);
        if (metaBuf) free(metaBuf);
        fclose(fIn);
        return false;
    }

    uint64_t headerLen = (uint64_t)jsonLen;
    fwrite(&headerLen, sizeof(uint64_t), 1, fOut);
    fwrite(jsonBuf, 1, jsonLen, fOut);
    free(jsonBuf);

    float* scratchFp32 = NULL;
    uint16_t* scratchFp16 = NULL;
    size_t scratchCap = 0;
    int totalLayers = (header.layerCount > 2) ? (int)header.layerCount - 2 : (int)header.layerCount;

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        size_t total = (size_t)tensors[t].totalElements;
        if (total == 0) continue;

        FSEEK64(fIn, (int64_t)tensors[t].offset, SEEK_SET);

        int layerIdx = -1;
        if (strstr(tensors[t].name, "blk.")) {
            sscanf(tensors[t].name, "blk.%d.", &layerIdx);
        }
        uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(tensors[t].name, header.flags, tensors[t].ndim, tensors[t].totalElements, layerIdx, totalLayers) :
            (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);

        if (scratchCap < total) {
            float* nfp32 = (float*)realloc(scratchFp32, (total + 4096) * sizeof(float));
            if (nfp32) scratchFp32 = nfp32;
            uint16_t* nfp16 = (uint16_t*)realloc(scratchFp16, (total + 4096) * sizeof(uint16_t));
            if (nfp16) scratchFp16 = nfp16;
            scratchCap = total + 4096;
        }

        if (!readTensorDataFp32Mlx(fIn, tFlags, (int64_t)total, scratchFp32)) {
            memset(scratchFp32, 0, total * sizeof(float));
        }

        // On-the-fly LoRA fusion into base weights
        if (lora && tensors[t].ndim == 2) {
            rmdlLoraFuseTensor(scratchFp32, (int)tensors[t].shape[0], (int)tensors[t].shape[1], tensors[t].name, lora, loraScale);
        }

        char mlxName[128];
        mapGgufNameToMlx(tensors[t].name, mlxName, sizeof(mlxName));
        bool q8 = is8Bit && isMlxQuantizable(mlxName, tensors[t].ndim, tensors[t].shape);
        bool q4 = is4Bit && isMlxQuantizable(mlxName, tensors[t].ndim, tensors[t].shape);

        if (q8) {
            uint32_t rows = (uint32_t)tensors[t].shape[0];
            uint32_t cols = (uint32_t)tensors[t].shape[1];
            uint32_t u8Count = rows * cols;
            uint32_t sbCount = rows * (cols / 32);

            uint8_t* u8Buf = (uint8_t*)malloc(u8Count * sizeof(uint8_t));
            uint16_t* scalesBuf = (uint16_t*)malloc(sbCount * sizeof(uint16_t));
            uint16_t* biasesBuf = (uint16_t*)malloc(sbCount * sizeof(uint16_t));

            for (uint32_t r = 0; r < rows; r++) {
                const float* rowPtr = scratchFp32 + (size_t)r * cols;
                for (uint32_t g = 0; g < cols / 32; g++) {
                    const float* grp = rowPtr + g * 32;
                    float minV = grp[0], maxV = grp[0];
                    for (int k = 1; k < 32; k++) {
                        if (grp[k] < minV) minV = grp[k];
                        if (grp[k] > maxV) maxV = grp[k];
                    }
                    float scale = (maxV > minV) ? (maxV - minV) / 255.0f : 0.0f;
                    float bias = minV;
                    scalesBuf[r * (cols / 32) + g] = rmdlFloatToFp16(scale);
                    biasesBuf[r * (cols / 32) + g] = rmdlFloatToFp16(bias);

                    for (int p = 0; p < 32; p++) {
                        float val = grp[p];
                        int q = (scale > 0.0f) ? (int)roundf((val - bias) / scale) : 0;
                        if (q < 0) q = 0;
                        if (q > 255) q = 255;
                        u8Buf[r * cols + g * 32 + p] = (uint8_t)q;
                    }
                }
            }

            fwrite(u8Buf, sizeof(uint8_t), u8Count, fOut);
            fwrite(scalesBuf, sizeof(uint16_t), sbCount, fOut);
            fwrite(biasesBuf, sizeof(uint16_t), sbCount, fOut);

            free(u8Buf);
            free(scalesBuf);
            free(biasesBuf);
        } else if (q4) {
            uint32_t rows = (uint32_t)tensors[t].shape[0];
            uint32_t cols = (uint32_t)tensors[t].shape[1];
            uint32_t u32Count = rows * (cols / 8);
            uint32_t sbCount = rows * (cols / 32);

            uint32_t* u32Buf = (uint32_t*)malloc(u32Count * sizeof(uint32_t));
            uint16_t* scalesBuf = (uint16_t*)malloc(sbCount * sizeof(uint16_t));
            uint16_t* biasesBuf = (uint16_t*)malloc(sbCount * sizeof(uint16_t));

            for (uint32_t r = 0; r < rows; r++) {
                const float* rowPtr = scratchFp32 + (size_t)r * cols;
                for (uint32_t g = 0; g < cols / 32; g++) {
                    const float* grp = rowPtr + g * 32;
                    float minV = grp[0], maxV = grp[0];
                    for (int k = 1; k < 32; k++) {
                        if (grp[k] < minV) minV = grp[k];
                        if (grp[k] > maxV) maxV = grp[k];
                    }
                    float scale = (maxV > minV) ? (maxV - minV) / 15.0f : 0.0f;
                    float bias = minV;
                    scalesBuf[r * (cols / 32) + g] = rmdlFloatToFp16(scale);
                    biasesBuf[r * (cols / 32) + g] = rmdlFloatToFp16(bias);

                    for (int chunk = 0; chunk < 4; chunk++) {
                        uint32_t packed = 0;
                        for (int p = 0; p < 8; p++) {
                            float val = grp[chunk * 8 + p];
                            int q = (scale > 0.0f) ? (int)roundf((val - bias) / scale) : 0;
                            if (q < 0) q = 0;
                            if (q > 15) q = 15;
                            packed |= ((uint32_t)q << (p * 4));
                        }
                        u32Buf[r * (cols / 8) + g * 4 + chunk] = packed;
                    }
                }
            }

            fwrite(u32Buf, sizeof(uint32_t), u32Count, fOut);
            fwrite(scalesBuf, sizeof(uint16_t), sbCount, fOut);
            fwrite(biasesBuf, sizeof(uint16_t), sbCount, fOut);

            free(u32Buf);
            free(scalesBuf);
            free(biasesBuf);
        } else {
            if (isF32) {
                fwrite(scratchFp32, sizeof(float), total, fOut);
            } else {
                for (size_t k = 0; k < total; k++) scratchFp16[k] = rmdlFloatToFp16(scratchFp32[k]);
                fwrite(scratchFp16, sizeof(uint16_t), total, fOut);
            }
        }
    }

    if (scratchFp32) free(scratchFp32);
    if (scratchFp16) free(scratchFp16);
    if (lora) rmdlLoraFree(lora);

    FSEEK64(fIn, 0, SEEK_END);
    int64_t inBytes = FTELL64(fIn);
    int64_t outBytes = FTELL64(fOut);

    fclose(fIn);
    fclose(fOut);

    clock_t cEnd = clock();
    double dur = ((double)(cEnd - cStart) / CLOCKS_PER_SEC) * 1000.0;

    if (stats) {
        strncpy(stats->architecture, arch, sizeof(stats->architecture) - 1);
        stats->version = header.version;
        stats->totalLayers = blockCount;
        stats->totalTensors = header.tensorCount;
        stats->totalParameters = totalParamSum;
        stats->inputBytes = (uint64_t)inBytes;
        stats->outputBytes = (uint64_t)outBytes;
        stats->durationMs = dur;
    }

    if (tensors) free(tensors);
    if (metaBuf) free(metaBuf);

    return true;
}

int handleRmdlToMlxCommand(int argc, const char** argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        printf("Usage: rudy rmdl-to-mlx <input.rmdl> -o <output_directory> [options]\n\n"
               "Options:\n"
               "  -o, --out <dir>             Output Apple MLX model directory (required)\n"
               "  -q, --quant <prec>          Precision: f16 (default), 4bit, 8bit, f32\n"
               "  --lora <adapter.lora>       Fuse LoRA adapter weights directly on the fly\n"
               "  --lora-scale <float>        Scaling multiplier for LoRA delta (default: 1.0)\n"
               "  -h, --help                  Show this help message\n");
        return 0;
    }

    const char* inPath = argv[2];
    const char* outDir = NULL;
    const char* prec = "f16";
    const char* loraPath = NULL;
    float loraScale = 1.0f;

    for (int i = 3; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) {
            outDir = argv[++i];
        } else if ((strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) && i + 1 < argc) {
            prec = argv[++i];
        } else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            loraPath = argv[++i];
        } else if (strcmp(argv[i], "--lora-scale") == 0 && i + 1 < argc) {
            loraScale = (float)atof(argv[++i]);
        }
    }

    if (!outDir) {
        fprintf(stderr, "Error: Output directory (-o <out_dir>) is required.\n");
        return 1;
    }

    RmdlToMlxStats stats;
    memset(&stats, 0, sizeof(stats));
    if (!convertRmdlToMlxEx(inPath, outDir, prec, loraPath, loraScale, &stats)) {
        fprintf(stderr, "Error: RMDL to MLX conversion failed.\n");
        return 1;
    }

    printf("[Apple MLX Export] SUCCESS: '%s' -> '%s/' (%.1f ms)\n"
           "                   Architecture: %s | Layers: %u | Tensors: %u%s\n"
           "                   Created: config.json, model.safetensors (%.2f MB)\n",
           inPath, outDir, stats.durationMs, stats.architecture, stats.totalLayers,
           stats.totalTensors, loraPath ? " | LoRA: Fused" : "", (double)stats.outputBytes / (1024.0 * 1024.0));
    return 0;
}

Value rmdlToMlxNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("rmdl.to_mlx(rmdl_path, out_dir, [options_or_precision='f16']) requires path strings.");
        return NONE_VAL;
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outDir = AS_CSTRING(args[1]);
    const char* prec = "f16";
    const char* loraPath = NULL;
    float loraScale = 1.0f;

    if (argCount >= 3) {
        if (IS_STRING(args[2])) {
            prec = AS_CSTRING(args[2]);
            if (argCount >= 4 && IS_STRING(args[3])) loraPath = AS_CSTRING(args[3]);
            if (argCount >= 5 && (IS_NUMBER(args[4]) || IS_INT(args[4]))) loraScale = (float)AS_NUMBER(args[4]);
        } else if (IS_DICT(args[2])) {
            ObjDict* opt = AS_DICT(args[2]);
            Value val;
            if (dictGetByCString(opt, "precision", &val) && IS_STRING(val)) prec = AS_CSTRING(val);
            if (dictGetByCString(opt, "lora", &val) && IS_STRING(val)) loraPath = AS_CSTRING(val);
            if (dictGetByCString(opt, "lora_scale", &val) && (IS_NUMBER(val) || IS_INT(val))) loraScale = (float)AS_NUMBER(val);
        }
    }

    RmdlToMlxStats stats;
    memset(&stats, 0, sizeof(stats));
    if (!convertRmdlToMlxEx(inPath, outDir, prec, loraPath, loraScale, &stats)) {
        return NONE_VAL;
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "status", OBJ_VAL(copyString("ok", 2)));
    dictSetByCString(d, "precision", OBJ_VAL(copyString(prec, (int)strlen(prec))));
    dictSetByCString(d, "quantization", OBJ_VAL(copyString(prec, (int)strlen(prec))));
    int qb = (strcmp(prec, "8bit") == 0 || strcmp(prec, "int8") == 0 || strcmp(prec, "q8") == 0) ? 8 : (strcmp(prec, "4bit") == 0 ? 4 : 16);
    dictSet(d, OBJ_VAL(copyString("quant_bits", 10)), NUMBER_VAL(qb));
    dictSetByCString(d, "architecture", OBJ_VAL(copyString(stats.architecture, (int)strlen(stats.architecture))));
    dictSet(d, OBJ_VAL(copyString("layers", 6)), NUMBER_VAL(stats.totalLayers));
    dictSet(d, OBJ_VAL(copyString("tensors", 7)), NUMBER_VAL(stats.totalTensors));
    dictSet(d, OBJ_VAL(copyString("parameters", 10)), NUMBER_VAL((double)stats.totalParameters));
    dictSet(d, OBJ_VAL(copyString("output_bytes", 12)), NUMBER_VAL((double)stats.outputBytes));
    dictSet(d, OBJ_VAL(copyString("duration_ms", 11)), NUMBER_VAL(stats.durationMs));
    dictSet(d, OBJ_VAL(copyString("lora_fused", 10)), BOOL_VAL(loraPath != NULL));
    pop();
    return OBJ_VAL(d);
}

Value mlxFromRmdlNative(int argCount, Value* args) {
    return rmdlToMlxNative(argCount, args);
}
