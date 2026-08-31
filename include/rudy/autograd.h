#ifndef RUDY_AUTOGRAD_H
#define RUDY_AUTOGRAD_H

#include "rudy/common.h"
#include "rudy/object.h"

// Forward operations with automatic differentiation graph construction
ObjTensor* autogradAdd(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradSub(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradMul(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradDiv(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradMatMul(ObjTensor* a, ObjTensor* b);
ObjTensor* autogradPow(ObjTensor* a, double power);
ObjTensor* autogradReLU(ObjTensor* a);
ObjTensor* autogradSigmoid(ObjTensor* a);
ObjTensor* autogradTanh(ObjTensor* a);
ObjTensor* autogradSoftmax(ObjTensor* a, int dim);
ObjTensor* autogradSum(ObjTensor* a);
ObjTensor* autogradMean(ObjTensor* a);
ObjTensor* autogradMSELoss(ObjTensor* pred, ObjTensor* target);
ObjTensor* autogradCrossEntropyLoss(ObjTensor* pred, ObjTensor* target);

// Backward pass: executes reverse topological traversal & gradient propagation
void autogradBackward(ObjTensor* root);
void autogradZeroGrad(ObjTensor* tensor);
void autogradAccumulateGrad(ObjTensor* target, const double* gradData, int64_t count);

#endif // RUDY_AUTOGRAD_H