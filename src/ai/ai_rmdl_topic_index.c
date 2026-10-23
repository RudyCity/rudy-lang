#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/core/memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#define TOPIC_HAS_AVX2 1
#endif

static const char* const DEFAULT_TOPIC_NAMES[RMDL_MAX_TOPICS] = {
    // 1. Code & Software Engineering (10 categories)
    "code_algorithms",
    "code_data_structures",
    "code_web_frontend",
    "code_web_backend",
    "code_database_sql",
    "code_systems_c_rust",
    "code_python_data",
    "code_mobile_flutter",
    "code_devops_cloud",
    "code_testing_qa",

    // 2. Mathematics & Formal Computation (10 categories)
    "math_arithmetic",
    "math_algebra",
    "math_calculus_analysis",
    "math_geometry_trig",
    "math_statistics_prob",
    "math_linear_algebra",
    "math_discrete_logic",
    "math_number_theory",
    "math_optimization",
    "math_combinatorics",

    // 3. Natural Sciences & Medicine (10 categories)
    "science_physics_classical",
    "science_quantum_optics",
    "science_chemistry_organic",
    "science_biochemistry",
    "science_genetics_genomics",
    "science_cellular_biology",
    "science_medicine_clinical",
    "science_pharmacology",
    "science_astronomy_space",
    "science_earth_climate",

    // 4. Language, Linguistics & Semantics (8 categories)
    "lang_grammar_syntax",
    "lang_semantics_pragmatics",
    "lang_multilingual_asian",
    "lang_multilingual_european",
    "lang_multilingual_semitic",
    "lang_translation",
    "lang_etymology_idioms",
    "lang_phonetics_morphology",

    // 5. Logic, Reasoning & Cognition (8 categories)
    "logic_deductive",
    "logic_inductive_analogical",
    "logic_abductive_causal",
    "logic_spatial_geometric",
    "logic_temporal_sequential",
    "logic_puzzles_riddles",
    "meta_cognition_planning",
    "epistemic_uncertainty",

    // 6. Structured Data, AI & Machine Learning (8 categories)
    "data_json_yaml_formats",
    "data_tables_csv_analytics",
    "ai_neural_architectures",
    "ai_nlp_llm_inference",
    "ai_computer_vision",
    "ai_reinforcement_learning",
    "ai_agentic_tool_use",
    "ai_knowledge_graphs",

    // 7. Humanities, Arts & Society (9 categories)
    "humanities_world_history",
    "humanities_philosophy_ethics",
    "humanities_creative_literature",
    "humanities_visual_arts_music",
    "society_psychology",
    "society_sociology_culture",
    "society_geography_demography",
    "society_civics_governance",
    "society_anthropology",

    // 8. Economics, Finance, Law & Systems (9 categories)
    "econ_macroeconomics",
    "econ_microeconomics",
    "finance_banking_investing",
    "finance_accounting_audit",
    "legal_constitutional_statutes",
    "legal_contracts_compliance",
    "security_cryptography",
    "security_cyber_threats",
    "system_kernel_architecture"
};

static float fastSilu(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) return x;
    return x / (1.0f + expf(-x));
}

// Pseudo-random deterministic projection generation (stable across architectures)
static float deterministicHashFloat(uint32_t seed, int i, int j) {
    uint32_t h = seed ^ ((uint32_t)i * 0x9E3779B9) ^ ((uint32_t)j * 0x85EBCA6B);
    h ^= h >> 16;
    h *= 0x85EBCA6B;
    h ^= h >> 13;
    h *= 0xC2B2AE35;
    h ^= h >> 16;
    float val = (float)(h & 0xFFFF) / 65535.0f; // [0.0, 1.0]
    return (val * 2.0f - 1.0f) * 0.1f; // [-0.1, 0.1]
}

RmdlTopicIndex* rmdlTopicIndexCreate(int64_t hiddenDim, int64_t intermediateDim, int numTopics, float coreRatio) {
    if (hiddenDim <= 0 || intermediateDim <= 0) return NULL;
    if (numTopics <= 0 || numTopics > RMDL_MAX_TOPICS) numTopics = 8;
    if (coreRatio < 0.10f) coreRatio = 0.10f;
    if (coreRatio > 0.80f) coreRatio = 0.80f;

    RmdlTopicIndex* idx = (RmdlTopicIndex*)calloc(1, sizeof(RmdlTopicIndex));
    if (!idx) return NULL;

    idx->magic = RMDL_TOPIC_INDEX_MAGIC;
    idx->numTopics = numTopics;
    idx->centroidDim = RMDL_TOPIC_CENTROID_DIM;
    idx->topK = (numTopics >= 48) ? 8 : ((numTopics >= 16) ? 4 : 2); // Dynamic top-K scaling for fine-grained configurations
    idx->hiddenDim = hiddenDim;
    idx->intermediateDim = intermediateDim;
    idx->coreRatio = coreRatio;
    idx->threshold = 0.05f;

    // Calculate Universal Core vs Clustered Specialists
    int64_t universalNeurons = (int64_t)((float)intermediateDim * coreRatio);
    // Align to 32 elements for SIMD/block quantization friendliness
    universalNeurons = ((universalNeurons + 31) / 32) * 32;
    if (universalNeurons >= intermediateDim) universalNeurons = intermediateDim / 2;
    idx->universalCount = universalNeurons;

    int64_t specialistNeurons = intermediateDim - universalNeurons;
    int64_t basePerTopic = specialistNeurons / numTopics;
    if (basePerTopic < 1) basePerTopic = 1;
    int64_t remainder = specialistNeurons - (basePerTopic * numTopics);

    int64_t currentStart = universalNeurons;
    for (int t = 0; t < numTopics; t++) {
        RmdlTopicCategory* cat = &idx->categories[t];
        strncpy(cat->name, DEFAULT_TOPIC_NAMES[t], RMDL_TOPIC_NAME_MAX - 1);
        cat->startNeuron = currentStart;
        if (t == numTopics - 1) {
            cat->neuronCount = intermediateDim - currentStart;
        } else {
            cat->neuronCount = basePerTopic + (t < remainder ? 1 : 0);
            if (currentStart + cat->neuronCount > intermediateDim) {
                cat->neuronCount = intermediateDim - currentStart;
            }
        }
        currentStart += cat->neuronCount;

        // Generate orthogonal / distinct normalized semantic centroids
        float sumSq = 0.0f;
        for (int d = 0; d < RMDL_TOPIC_CENTROID_DIM; d++) {
            float phase = (float)t * 0.785398f + (float)d * 0.196349f;
            cat->centroid[d] = sinf(phase) + deterministicHashFloat(0xABCDEF + (uint32_t)t, t, d);
            sumSq += cat->centroid[d] * cat->centroid[d];
        }
        float invNorm = 1.0f / fmaxf(sqrtf(sumSq), 1e-6f);
        for (int d = 0; d < RMDL_TOPIC_CENTROID_DIM; d++) {
            cat->centroid[d] *= invNorm;
        }
    }

    // Allocate and initialize projection matrix [hiddenDim * centroidDim]
    idx->projMatrix = (float*)malloc((size_t)hiddenDim * (size_t)idx->centroidDim * sizeof(float));
    if (idx->projMatrix) {
        for (int64_t i = 0; i < hiddenDim; i++) {
            for (int j = 0; j < idx->centroidDim; j++) {
                idx->projMatrix[i * idx->centroidDim + j] = deterministicHashFloat(0x5A5A5A5A, (int)i, j);
            }
        }
    }

    return idx;
}

RmdlCerebellumGate* rmdlCerebellumCreate(int64_t hiddenDim, int64_t intermediateDim, int rank, float threshold) {
    if (hiddenDim <= 0 || intermediateDim <= 0) return NULL;
    if (rank <= 0 || rank > 64) rank = RMDL_CEREBELLUM_DEFAULT_RANK;
    int32_t numBlocks = (int32_t)((intermediateDim + 31) / 32);

    RmdlCerebellumGate* cb = (RmdlCerebellumGate*)calloc(1, sizeof(RmdlCerebellumGate));
    if (!cb) return NULL;

    cb->rank = rank;
    cb->numBlocks = numBlocks;
    cb->hiddenDim = hiddenDim;
    cb->threshold = (threshold > 0.0f) ? threshold : 0.05f;

    size_t sizeA = (size_t)hiddenDim * (size_t)rank * sizeof(float);
    size_t sizeB = (size_t)rank * (size_t)numBlocks * sizeof(float);

    cb->weightA = (float*)malloc(sizeA);
    cb->weightB = (float*)malloc(sizeB);
    if (!cb->weightA || !cb->weightB) {
        rmdlCerebellumFree(cb);
        return NULL;
    }

    for (int64_t i = 0; i < hiddenDim; i++) {
        for (int r = 0; r < rank; r++) {
            cb->weightA[i * rank + r] = deterministicHashFloat(0xCE8E11 + (uint32_t)r, (int)i, r);
        }
    }
    for (int b = 0; b < numBlocks; b++) {
        for (int r = 0; r < rank; r++) {
            cb->weightB[b * rank + r] = deterministicHashFloat(0xBE11A0 + (uint32_t)b, r, b);
        }
    }

    return cb;
}

void rmdlCerebellumFree(RmdlCerebellumGate* cb) {
    if (!cb) return;
    if (cb->weightA) { free(cb->weightA); cb->weightA = NULL; }
    if (cb->weightB) { free(cb->weightB); cb->weightB = NULL; }
    free(cb);
}

void rmdlTopicIndexAttachCerebellum(RmdlTopicIndex* idx, RmdlCerebellumGate* cb) {
    if (!idx) return;
    if (idx->cerebellum && idx->cerebellum != cb) {
        rmdlCerebellumFree(idx->cerebellum);
    }
    idx->cerebellum = cb;
}

void rmdlCerebellumPredict(const RmdlCerebellumGate* cb, const float* hiddenState, uint8_t* blockMask, int64_t coreBlocks) {
    if (!cb || !hiddenState || !blockMask) return;
    int32_t rank = cb->rank, nBlocks = cb->numBlocks;
    int64_t hDim = cb->hiddenDim;

    for (int64_t b = 0; b < coreBlocks && b < nBlocks; b++) blockMask[b] = 1;

    float z[64] = {0};
#if defined(TOPIC_HAS_AVX2)
    if (rank == 16) {
        __m256 z0 = _mm256_setzero_ps(), z1 = _mm256_setzero_ps();
        for (int64_t i = 0; i < hDim; i++) {
            __m256 v = _mm256_set1_ps(hiddenState[i]);
            const float* w = cb->weightA + i * 16;
            z0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 0), z0);
            z1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8), z1);
        }
        z0 = _mm256_max_ps(z0, _mm256_setzero_ps());
        z1 = _mm256_max_ps(z1, _mm256_setzero_ps());
        _mm256_storeu_ps(z + 0, z0);
        _mm256_storeu_ps(z + 8, z1);
    } else {
        for (int64_t i = 0; i < hDim; i++) {
            float val = hiddenState[i]; const float* wRow = cb->weightA + i * rank;
            for (int r = 0; r < rank; r++) z[r] += val * wRow[r];
        }
        for (int r = 0; r < rank; r++) if (z[r] < 0.0f) z[r] = 0.0f;
    }
#else
    for (int64_t i = 0; i < hDim; i++) {
        float val = hiddenState[i]; const float* wRow = cb->weightA + i * rank;
        for (int r = 0; r < rank; r++) z[r] += val * wRow[r];
    }
    for (int r = 0; r < rank; r++) if (z[r] < 0.0f) z[r] = 0.0f;
#endif

    float thresh = cb->threshold;
    int activeCount = (int)coreBlocks;

#if defined(TOPIC_HAS_AVX2)
    if (rank == 16) {
        __m256 vz0 = _mm256_loadu_ps(z + 0), vz1 = _mm256_loadu_ps(z + 8);
        for (int b = (int)coreBlocks; b < nBlocks; b++) {
            const float* col = cb->weightB + b * 16;
            __m256 p0 = _mm256_mul_ps(vz0, _mm256_loadu_ps(col + 0));
            __m256 p1 = _mm256_mul_ps(vz1, _mm256_loadu_ps(col + 8));
            __m256 sum = _mm256_add_ps(p0, p1);
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            h = _mm_hadd_ps(h, h);
            float score = _mm_cvtss_f32(_mm_hadd_ps(h, h));
            if (score >= thresh) { blockMask[b] = 1; activeCount++; }
            else { blockMask[b] = 0; }
        }
    } else {
        for (int b = (int)coreBlocks; b < nBlocks; b++) {
            float score = 0.0f; const float* col = cb->weightB + b * rank;
            for (int r = 0; r < rank; r++) score += z[r] * col[r];
            if (score >= thresh) { blockMask[b] = 1; activeCount++; }
            else { blockMask[b] = 0; }
        }
    }
#else
    for (int b = (int)coreBlocks; b < nBlocks; b++) {
        float score = 0.0f; const float* col = cb->weightB + b * rank;
        for (int r = 0; r < rank; r++) score += z[r] * col[r];
        if (score >= thresh) { blockMask[b] = 1; activeCount++; }
        else { blockMask[b] = 0; }
    }
#endif

    int minSpecialist = (nBlocks - (int)coreBlocks) / 4;
    if (minSpecialist > 0 && (activeCount - (int)coreBlocks) < minSpecialist) {
        for (int b = (int)coreBlocks; b < nBlocks && (activeCount - (int)coreBlocks) < minSpecialist; b++) {
            if (!blockMask[b]) { blockMask[b] = 1; activeCount++; }
        }
    }
}

void rmdlTopicIndexFree(RmdlTopicIndex* idx) {
    if (!idx) return;
    if (idx->cerebellum) {
        rmdlCerebellumFree(idx->cerebellum);
        idx->cerebellum = NULL;
    }
    if (idx->projMatrix) {
        free(idx->projMatrix);
        idx->projMatrix = NULL;
    }
    free(idx);
}

void rmdlTopicIndexRoute(RmdlTopicIndex* idx, const float* hiddenState, uint8_t* activeMask, float* outScores) {
    if (!idx || !hiddenState || !activeMask) return;

    // 1. Mark universal core neurons as ALWAYS ACTIVE
    memset(activeMask, 0, (size_t)idx->intermediateDim);
    memset(activeMask, 1, (size_t)idx->universalCount);

    int64_t activeCount = idx->universalCount;

    // Dynamic Cerebellar Micro-Router Gating
    if (idx->cerebellum != NULL) {
        int64_t coreBlocks = idx->universalCount / 32;
        int32_t nBlocks = idx->cerebellum->numBlocks;
        uint8_t blockMask[512] = {0};
        rmdlCerebellumPredict(idx->cerebellum, hiddenState, blockMask, coreBlocks);
        activeCount = 0;
        for (int32_t b = 0; b < nBlocks; b++) {
            if (blockMask[b]) {
                int64_t start = (int64_t)b * 32;
                int64_t count = (start + 32 <= idx->intermediateDim) ? 32 : (idx->intermediateDim - start);
                if (count > 0) {
#if defined(TOPIC_HAS_AVX2)
                    if (count == 32) {
                        _mm256_storeu_si256((__m256i*)(activeMask + start), _mm256_set1_epi8(1));
                    } else {
                        memset(activeMask + start, 1, (size_t)count);
                    }
#else
                    memset(activeMask + start, 1, (size_t)count);
#endif
                    activeCount += count;
                }
            }
        }
        if (outScores && idx->projMatrix) {
            for (int t = 0; t < idx->numTopics; t++) outScores[t] = 0.5f;
        }
        float gamma = (idx->numTopics >= 32) ? 0.60f : 0.50f;
        float baseEnergy = (float)activeCount + gamma * gamma * (float)(idx->intermediateDim - activeCount);
        float scale = (baseEnergy > 0.0f) ? sqrtf((float)idx->intermediateDim / baseEnergy) : 1.0f;
        ((RmdlTopicIndex*)idx)->activeGain = scale;
        ((RmdlTopicIndex*)idx)->inactiveGain = scale * gamma;
        return;
    }

    // 2. Project hidden state to centroid dimension (64D)
    float proj[RMDL_TOPIC_CENTROID_DIM] = {0};
    int64_t hDim = idx->hiddenDim;
    int cDim = idx->centroidDim;

    if (idx->projMatrix) {
#if defined(TOPIC_HAS_AVX2)
        if (cDim == 64) {
            __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
            __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
            __m256 p4 = _mm256_setzero_ps(), p5 = _mm256_setzero_ps();
            __m256 p6 = _mm256_setzero_ps(), p7 = _mm256_setzero_ps();
            for (int64_t i = 0; i < hDim; i++) {
                __m256 val = _mm256_set1_ps(hiddenState[i]);
                const float* wRow = idx->projMatrix + i * 64;
                p0 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 0), p0);
                p1 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 8), p1);
                p2 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 16), p2);
                p3 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 24), p3);
                p4 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 32), p4);
                p5 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 40), p5);
                p6 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 48), p6);
                p7 = _mm256_fmadd_ps(val, _mm256_loadu_ps(wRow + 56), p7);
            }
            _mm256_storeu_ps(proj + 0, p0); _mm256_storeu_ps(proj + 8, p1);
            _mm256_storeu_ps(proj + 16, p2); _mm256_storeu_ps(proj + 24, p3);
            _mm256_storeu_ps(proj + 32, p4); _mm256_storeu_ps(proj + 40, p5);
            _mm256_storeu_ps(proj + 48, p6); _mm256_storeu_ps(proj + 56, p7);
        } else {
            for (int64_t i = 0; i < hDim; i++) {
                float val = hiddenState[i];
                const float* wRow = idx->projMatrix + i * cDim;
                for (int j = 0; j < cDim; j++) proj[j] += val * wRow[j];
            }
        }
#else
        for (int64_t i = 0; i < hDim; i++) {
            float val = hiddenState[i];
            const float* wRow = idx->projMatrix + i * cDim;
            for (int j = 0; j < cDim; j++) {
                proj[j] += val * wRow[j];
            }
        }
#endif
    } else {
        for (int j = 0; j < cDim; j++) {
            proj[j] = hiddenState[j % hDim];
        }
    }

    // Normalize projected vector
    float sumSq = 0.0f;
    for (int j = 0; j < cDim; j++) sumSq += proj[j] * proj[j];
    float invNorm = 1.0f / fmaxf(sqrtf(sumSq), 1e-6f);
    for (int j = 0; j < cDim; j++) proj[j] *= invNorm;

    // 3. Compute cosine similarity with each topic centroid
    float scores[RMDL_MAX_TOPICS] = {0};
    int numT = idx->numTopics;

    for (int t = 0; t < numT; t++) {
        float dot = 0.0f;
        const float* c = idx->categories[t].centroid;
#if defined(TOPIC_HAS_AVX2)
        if (cDim == 64) {
            __m256 d0 = _mm256_mul_ps(_mm256_loadu_ps(proj + 0), _mm256_loadu_ps(c + 0));
            __m256 d1 = _mm256_mul_ps(_mm256_loadu_ps(proj + 8), _mm256_loadu_ps(c + 8));
            __m256 d2 = _mm256_mul_ps(_mm256_loadu_ps(proj + 16), _mm256_loadu_ps(c + 16));
            __m256 d3 = _mm256_mul_ps(_mm256_loadu_ps(proj + 24), _mm256_loadu_ps(c + 24));
            __m256 d4 = _mm256_mul_ps(_mm256_loadu_ps(proj + 32), _mm256_loadu_ps(c + 32));
            __m256 d5 = _mm256_mul_ps(_mm256_loadu_ps(proj + 40), _mm256_loadu_ps(c + 40));
            __m256 d6 = _mm256_mul_ps(_mm256_loadu_ps(proj + 48), _mm256_loadu_ps(c + 48));
            __m256 d7 = _mm256_mul_ps(_mm256_loadu_ps(proj + 56), _mm256_loadu_ps(c + 56));
            __m256 sum01 = _mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3));
            __m256 sum23 = _mm256_add_ps(_mm256_add_ps(d4, d5), _mm256_add_ps(d6, d7));
            __m256 total = _mm256_add_ps(sum01, sum23);
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
            h = _mm_hadd_ps(h, h);
            dot = _mm_cvtss_f32(_mm_hadd_ps(h, h));
        } else {
            for (int j = 0; j < cDim; j++) dot += proj[j] * c[j];
        }
#else
        for (int j = 0; j < cDim; j++) {
            dot += proj[j] * c[j];
        }
#endif
        scores[t] = dot;
        idx->categories[t].lastScore = dot;
        if (outScores) outScores[t] = dot;
    }

    // 4. Select Top-K topics
    int topK = idx->topK;
    if (topK > numT) topK = numT;
    activeCount = idx->universalCount;

    for (int k = 0; k < topK; k++) {
        int bestIdx = -1;
        float bestScore = -1e9f;
        for (int t = 0; t < numT; t++) {
            if (scores[t] > bestScore) {
                bestScore = scores[t];
                bestIdx = t;
            }
        }

        if (bestIdx >= 0) {
            RmdlTopicCategory* cat = &idx->categories[bestIdx];
            if (cat->startNeuron + cat->neuronCount <= idx->intermediateDim) {
                memset(activeMask + cat->startNeuron, 1, (size_t)cat->neuronCount);
                activeCount += cat->neuronCount;
            }
            scores[bestIdx] = -1e9f; // Mark as selected
        }
    }

    float gamma = (idx->numTopics >= 32) ? 0.60f : 0.50f;
    float baseEnergy = (float)activeCount + gamma * gamma * (float)(idx->intermediateDim - activeCount);
    float scale = (baseEnergy > 0.0f) ? sqrtf((float)idx->intermediateDim / baseEnergy) : 1.0f;
    ((RmdlTopicIndex*)idx)->activeGain = scale;
    ((RmdlTopicIndex*)idx)->inactiveGain = scale * gamma;
}

size_t rmdlTopicIndexSerialize(const RmdlTopicIndex* idx, uint8_t* buffer, size_t maxLen) {
    if (!idx || !buffer) return 0;
    size_t headerSize = sizeof(RmdlTopicIndex) - sizeof(float*) - sizeof(RmdlCerebellumGate*); // exclude pointers
    size_t projSize = (size_t)idx->hiddenDim * (size_t)idx->centroidDim * sizeof(float);
    size_t totalNeeded = headerSize + projSize;
    if (maxLen < totalNeeded) return 0;

    memcpy(buffer, idx, headerSize);
    if (idx->projMatrix && projSize > 0) {
        memcpy(buffer + headerSize, idx->projMatrix, projSize);
    }
    return totalNeeded;
}

RmdlTopicIndex* rmdlTopicIndexDeserialize(const uint8_t* data, size_t len) {
    if (!data || len < sizeof(uint32_t)) return NULL;
    uint32_t magic; memcpy(&magic, data, 4);
    if (magic != RMDL_TOPIC_INDEX_MAGIC) return NULL;

    size_t headerSize = sizeof(RmdlTopicIndex) - sizeof(float*) - sizeof(RmdlCerebellumGate*);
    if (len < headerSize) return NULL;

    RmdlTopicIndex* idx = (RmdlTopicIndex*)calloc(1, sizeof(RmdlTopicIndex));
    if (!idx) return NULL;

    memcpy(idx, data, headerSize);
    idx->projMatrix = NULL;
    idx->cerebellum = NULL;

    size_t projSize = (size_t)idx->hiddenDim * (size_t)idx->centroidDim * sizeof(float);
    if (len >= headerSize + projSize && projSize > 0) {
        idx->projMatrix = (float*)malloc(projSize);
        if (idx->projMatrix) {
            memcpy(idx->projMatrix, data + headerSize, projSize);
        }
    }
    return idx;
}

void rmdlTopicIndexGetSummary(const RmdlTopicIndex* idx, char* outBuf, size_t maxLen) {
    if (!idx || !outBuf || maxLen == 0) return;
    int64_t activeNeurons = idx->universalCount + (idx->intermediateDim - idx->universalCount) * idx->topK / idx->numTopics;
    float savingsPct = 100.0f * (1.0f - (float)activeNeurons / (float)idx->intermediateDim);

    if (idx->cerebellum) {
        snprintf(outBuf, maxLen,
            "Semantic Topics: %d | Core: %.0f%% (%lld neurons) | Cerebellum: ACTIVE (Rank %d, %d blocks) | Active: ~%lld/%lld neurons (%.1f%% FLOPs saved)",
            idx->numTopics, idx->coreRatio * 100.0f, (long long)idx->universalCount,
            idx->cerebellum->rank, idx->cerebellum->numBlocks,
            (long long)activeNeurons, (long long)idx->intermediateDim, savingsPct);
    } else {
        snprintf(outBuf, maxLen,
            "Semantic Topics: %d | Core Ratio: %.0f%% (%lld core neurons) | Top-K: %d | Active: ~%lld/%lld neurons (%.1f%% FLOPs saved)",
            idx->numTopics, idx->coreRatio * 100.0f, (long long)idx->universalCount,
            idx->topK, (long long)activeNeurons, (long long)idx->intermediateDim, savingsPct);
    }
}

void rmdlDispatchSparseGemv(const float* in, ObjTensor* t, float* out, int64_t inDim, int64_t outDim, const uint8_t* activeMask) {
    if (!in || !t || !out) return;
    // Sparse path is only a win when the mask actually deactivates rows AND
    // the weight type has a masked kernel (Q4_0/Q8_0). Otherwise the mask
    // check per row is pure overhead — run dense.
    rmdlDispatchGemvMasked(in, t, out, inDim, outDim, activeMask);
}

void rmdlSparseSwiglu(float* gateBuf, const float* upBuf, int64_t ffnDim, const uint8_t* activeMask,
                      float activeGain, float inactiveGain) {
    if (!gateBuf || !upBuf) return;
    if (activeGain <= 0.0f) activeGain = 1.0f;

    if (activeMask != NULL) {
        for (int64_t d = 0; d < ffnDim; d++) {
            float g = gateBuf[d];
            float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
            gateBuf[d] = (silu_g * upBuf[d]) * (activeMask[d] ? activeGain : inactiveGain);
        }
    } else {
        for (int64_t d = 0; d < ffnDim; d++) {
            float g = gateBuf[d];
            float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
            gateBuf[d] = silu_g * upBuf[d];
        }
    }
}
