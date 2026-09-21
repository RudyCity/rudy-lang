#ifndef RUDY_AUTOGRAD_H
#define RUDY_AUTOGRAD_H

#include "rudy/common.h"
#include "rudy/core/object.h"

// Forward operations with automatic differentiation graph construction
ObjTensor* autogradAdd(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradSub(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradMul(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradDiv(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradScalarAdd(ObjTensor* a, double scalar, bool scalarFirst);
ObjTensor* autogradScalarSub(ObjTensor* a, double scalar, bool scalarFirst);
ObjTensor* autogradScalarMul(ObjTensor* a, double scalar);
ObjTensor* autogradScalarDiv(ObjTensor* a, double scalar, bool scalarFirst);
ObjTensor* autogradNeg(ObjTensor* a);
ObjTensor* autogradMatMul(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradPow(ObjTensor* a, double power);
ObjTensor* autogradReLU(ObjTensor* a);
ObjTensor* autogradSigmoid(ObjTensor* a);
ObjTensor* autogradTanh(ObjTensor* a);
ObjTensor* autogradGELU(ObjTensor* a);
ObjTensor* autogradLeakyReLU(ObjTensor* a, double slope);
ObjTensor* autogradExp(ObjTensor* a);
ObjTensor* autogradLog(ObjTensor* a);
ObjTensor* autogradSqrt(ObjTensor* a);
ObjTensor* autogradAbs(ObjTensor* a);
ObjTensor* autogradSin(ObjTensor* a);
ObjTensor* autogradCos(ObjTensor* a);
ObjTensor* autogradSoftmax(ObjTensor* a, int dim);
ObjTensor* autogradSum(ObjTensor* a);
ObjTensor* autogradMean(ObjTensor* a);
ObjTensor* autogradMSELoss(ObjTensor* pred, ObjTensor* target);
ObjTensor* autogradCrossEntropyLoss(ObjTensor* pred, ObjTensor* target);
ObjTensor* autogradBCELoss(ObjTensor* pred, ObjTensor* target);
ObjTensor* autogradL1Loss(ObjTensor* pred, ObjTensor* target);
ObjTensor* autogradSmoothL1Loss(ObjTensor* pred, ObjTensor* target, double beta);
ObjTensor* autogradKLDivLoss(ObjTensor* pred, ObjTensor* target, const char* reduction);
ObjTensor* autogradCosineEmbeddingLoss(ObjTensor* input1, ObjTensor* input2, ObjTensor* target, double margin);
ObjTensor* autogradTripletMarginLoss(ObjTensor* anchor, ObjTensor* positive, ObjTensor* negative, double margin);
ObjTensor* autogradNLLLoss(ObjTensor* log_probs, ObjTensor* target);
ObjTensor* autogradEmbedding(ObjTensor* weight, ObjTensor* indices);
ObjTensor* autogradLayerNorm(ObjTensor* input, ObjTensor* weight, ObjTensor* bias, double eps);
ObjTensor* autogradRMSNorm(ObjTensor* input, ObjTensor* weight, double eps);
ObjTensor* autogradConv2d(ObjTensor* input, ObjTensor* weight, ObjTensor* bias, int stride, int padding);
ObjTensor* autogradMaxPool2d(ObjTensor* input, int kernel_size, int stride, int padding);
ObjTensor* autogradAvgPool2d(ObjTensor* input, int kernel_size, int stride, int padding);
ObjTensor* autogradAttention(ObjTensor* Q, ObjTensor* K, ObjTensor* V, ObjTensor* mask, bool is_causal);
ObjTensor* autogradQuantizeTernarySTE(ObjTensor* a);
void autogradBackwardTernarySTE(ObjTensor* node);

// Backward pass: executes reverse topological traversal & gradient propagation
void autogradBackward(ObjTensor* root);
void autogradZeroGrad(ObjTensor* tensor);
void autogradAccumulateGrad(ObjTensor* target, const double* gradData, int64_t count);

#endif // RUDY_AUTOGRAD_H