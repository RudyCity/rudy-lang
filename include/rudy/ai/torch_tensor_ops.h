#ifndef RUDY_TORCH_TENSOR_OPS_H
#define RUDY_TORCH_TENSOR_OPS_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Native PyTorch tensor manipulation operations
Value torchTriuNative(int argCount, Value* args);
Value torchTrilNative(int argCount, Value* args);
Value torchMaskedFillNative(int argCount, Value* args);
Value torchPermuteNative(int argCount, Value* args);
Value torchGatherNative(int argCount, Value* args);

// Comparisons & Boolean Inspection
Value torchEqNative(int argCount, Value* args);
Value torchNeNative(int argCount, Value* args);
Value torchGtNative(int argCount, Value* args);
Value torchGeNative(int argCount, Value* args);
Value torchLtNative(int argCount, Value* args);
Value torchLeNative(int argCount, Value* args);
Value torchAllNative(int argCount, Value* args);
Value torchAnyNative(int argCount, Value* args);
Value torchAllCloseNative(int argCount, Value* args);
Value torchIsNanNative(int argCount, Value* args);
Value torchIsInfNative(int argCount, Value* args);
Value torchIsFiniteNative(int argCount, Value* args);

// Tensor Manipulation, Indexing & Slicing
Value torchRepeatNative(int argCount, Value* args);
Value torchTileNative(int argCount, Value* args);
Value torchExpandNative(int argCount, Value* args);
Value torchRollNative(int argCount, Value* args);
Value torchFlipNative(int argCount, Value* args);
Value torchIndexSelectNative(int argCount, Value* args);
Value torchScatterNative(int argCount, Value* args);
Value torchDiagNative(int argCount, Value* args);
Value torchDiagonalNative(int argCount, Value* args);
Value torchTraceNative(int argCount, Value* args);
Value torchNonzeroNative(int argCount, Value* args);
Value torchSortNative(int argCount, Value* args);
Value torchArgsortNative(int argCount, Value* args);
Value torchNarrowNative(int argCount, Value* args);
Value torchUnbindNative(int argCount, Value* args);

// Linear Algebra & Vector Products
Value torchOuterNative(int argCount, Value* args);
Value torchInnerNative(int argCount, Value* args);
Value torchKronNative(int argCount, Value* args);
Value torchCdistNative(int argCount, Value* args);
Value torchLinalgNormNative(int argCount, Value* args);
Value torchLinalgInvNative(int argCount, Value* args);
Value torchLinalgDetNative(int argCount, Value* args);
Value torchLinalgCrossNative(int argCount, Value* args);
Value torchLinalgMatrixPowerNative(int argCount, Value* args);
Value torchLinalgQrNative(int argCount, Value* args);
Value torchLinalgCholeskyNative(int argCount, Value* args);
Value torchLinalgSvdNative(int argCount, Value* args);
Value torchLinalgPinvNative(int argCount, Value* args);

// Tensor Wrangling, Joining & Splitting
Value torchWhereNative(int argCount, Value* args);
Value torchStackNative(int argCount, Value* args);
Value torchCatNative(int argCount, Value* args);
Value torchSplitNative(int argCount, Value* args);
Value torchChunkNative(int argCount, Value* args);
Value torchUniqueNative(int argCount, Value* args);
Value torchBincountNative(int argCount, Value* args);
Value torchErfNative(int argCount, Value* args);
Value torchCumprodNative(int argCount, Value* args);
// Audio & Signal Processing (torch.fft, STFT, Mel-Spectrogram)
Value torchFftFftNative(int argCount, Value* args);
Value torchFftIfftNative(int argCount, Value* args);
Value torchFftRfftNative(int argCount, Value* args);
Value torchFftIrfftNative(int argCount, Value* args);
Value torchStftNative(int argCount, Value* args);
Value torchIstftNative(int argCount, Value* args);
Value torchMelSpectrogramNative(int argCount, Value* args);

// Sparse Tensors & Graph Computation (torch.sparse)
Value torchSparseCooTensorNative(int argCount, Value* args);
Value torchSparseCsrTensorNative(int argCount, Value* args);
Value torchSparseMmNative(int argCount, Value* args);
Value torchSparseToDenseNative(int argCount, Value* args);

// LLM Advanced Sampling, Penalties & Constrained Decoding (torch.generation)
Value torchGenerationApplyPenaltiesNative(int argCount, Value* args);
Value torchGenerationConstrainedLogitsProcessorNative(int argCount, Value* args);
Value torchGenerationStreamingLLMNative(int argCount, Value* args);
Value torchGenerationMedusaHeadNative(int argCount, Value* args);
Value torchGenerationGrammarConstraintNative(int argCount, Value* args);

// AI Alignment & RL (torch.rl & nn)
Value torchRlGaeNative(int argCount, Value* args);
Value nnDPOLossNative(int argCount, Value* args);
Value nnKTOLossNative(int argCount, Value* args);

// Registration into torch module
void registerTorchTensorOpsModule(ObjModule* torchMod);

#endif // RUDY_TORCH_TENSOR_OPS_H
