#ifndef RUDY_SIMD_VECTOR_H
#define RUDY_SIMD_VECTOR_H

#include "rudy/common.h"
#include <stdbool.h>
#include <stddef.h>

// Check CPU feature flags
bool simdIsAvx2Supported(void);
bool simdIsSse4Supported(void);
bool simdIsNeonSupported(void);

// 256-bit SIMD Vectorized Tensor & Float operations
void simdVectorAdd(const double* a, const double* b, double* out, size_t n);
void simdVectorSub(const double* a, const double* b, double* out, size_t n);
void simdVectorMul(const double* a, const double* b, double* out, size_t n);
void simdVectorDiv(const double* a, const double* b, double* out, size_t n);
void simdVectorScale(const double* a, double scalar, double* out, size_t n);
double simdVectorDot(const double* a, const double* b, size_t n);
double simdVectorSum(const double* a, size_t n);
double simdVectorMax(const double* a, size_t n);
double simdVectorMin(const double* a, size_t n);
void simdVectorRelu(const double* in, double* out, size_t n);
void simdVectorSigmoid(const double* in, double* out, size_t n);
void simdVectorTanh(const double* in, double* out, size_t n);
void simdVectorGelu(const double* in, double* out, size_t n);
void simdVectorSoftmax(const double* in, double* out, size_t n);
double simdVectorCosineSimilarity(const double* a, const double* b, size_t n);
void simdVectorTopK(const double* in, size_t n, size_t k, double* outVals, int64_t* outIndices);
int64_t simdVectorArgmax(const double* in, size_t n);
int64_t simdVectorArgmin(const double* in, size_t n);
void simdVectorFMA(const double* a, const double* b, const double* c, double* out, size_t n);
double simdVectorVariance(const double* a, size_t n, bool isSample);
double simdVectorStd(const double* a, size_t n, bool isSample);
void simdVectorNormalize(const double* in, double* out, size_t n, double eps);
void simdVectorCumsum(const double* in, double* out, size_t n);
void simdVectorExp(const double* in, double* out, size_t n);
void simdVectorLog(const double* in, double* out, size_t n);
void simdVectorSqrt(const double* in, double* out, size_t n);
void simdVectorAbs(const double* in, double* out, size_t n);
void simdVectorPow(const double* in, double exponent, double* out, size_t n);
void simdVectorClamp(const double* in, double minVal, double maxVal, double* out, size_t n);
void simdVectorMatMul(const double* A, const double* B, double* C, size_t M, size_t K, size_t N);
void simdMatrixTranspose(const double* in, double* out, size_t rows, size_t cols);
void simdVectorRsqrt(const double* in, double* out, size_t n);
void simdVectorSign(const double* in, double* out, size_t n);
void simdVectorRound(const double* in, double* out, size_t n);
void simdVectorFloor(const double* in, double* out, size_t n);
void simdVectorCeil(const double* in, double* out, size_t n);
void simdVectorTrunc(const double* in, double* out, size_t n);
void simdVectorSquare(const double* in, double* out, size_t n);
void simdVectorReciprocal(const double* in, double* out, size_t n);
void simdVectorMaxVec(const double* a, const double* b, double* out, size_t n);
void simdVectorMinVec(const double* a, const double* b, double* out, size_t n);

#endif // RUDY_SIMD_VECTOR_H
