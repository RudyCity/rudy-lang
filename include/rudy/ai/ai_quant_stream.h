#ifndef RUDY_AI_QUANT_STREAM_H
#define RUDY_AI_QUANT_STREAM_H

#include "rudy/core/object.h"
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns pointer to double array for tensor. If tensor is quantized (data == NULL),
// dequantizes into thread-local scratch buffer and returns scratch pointer.
const double* tensorGetDataOrDequant(ObjTensor* t);

// Dequantizes a slice of 'count' elements starting at 'offset' from tensor 't' into 'outDst'.
// If t->data != NULL, directly copies. If t is quantized, unpacks only the requested elements.
void tensorDequantSlice(ObjTensor* t, int64_t offset, int64_t count, double* outDst);

// Reads a quantized tensor payload from file into raw compact bytes without FP64 expansion.
bool rmdlReadQuantizedTensorData(FILE* f, uint32_t flags, int64_t totalElements, float* outScale, void** outRawBytes, size_t* outRawLen);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_QUANT_STREAM_H
