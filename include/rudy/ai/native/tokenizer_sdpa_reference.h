#ifndef RUDY_MM_BERT_SDPA_REFERENCE_H
#define RUDY_MM_BERT_SDPA_REFERENCE_H
#include <stddef.h>
/* Standalone CPU F64 oracle: [N,D], [M,D], [M,Dv], additive [N,M].
 * Mask entries must be finite or -INFINITY. Fully masked rows output zero.
 * Caller owns all buffers; gradients accumulate into initialized dQ/dK/dV.
 * No runtime/autograd integration or CUDA implementation is implied.
 */
int rudy_mmbert_sdpa_f64(const double *q, const double *k, const double *v,
    const double *mask, size_t n, size_t m, size_t d, size_t dv,
    double scale, double *out);
int rudy_mmbert_sdpa_backward_f64(const double *q, const double *k,
    const double *v, const double *mask, const double *dout,
    size_t n, size_t m, size_t d, size_t dv, double scale,
    double *dq, double *dk, double *dv_grad);
#endif
