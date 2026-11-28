// ==============================================================================
// RudyLang — Native CUDA GPU Neural Extensions (NVIDIA RTX 3070 Ti)
// LayerNorm, Pointwise Activations (ReLU/GELU/SiLU), CrossEntropy, SGD & RoPE
// ==============================================================================

#include "rudy_cuda_common.cuh"
#include "rudy_cuda_softmax_f64.cuh" // RML07 GPU-resident softmax forward/backward

// ------------------------------------------------------------------------------
// 1. LayerNorm Kernels (Forward & Backward)
// ------------------------------------------------------------------------------

__global__ void layernorm_fwd_f64_kernel(const double* X, const double* gamma, const double* beta,
                                         double* Y, int batches, int D, double eps, int has_beta) {
    int b = blockIdx.x;
    if (b >= batches) return;

    const double* rowX = X + (b * D);
    double* rowY = Y + (b * D);

    // Compute mean
    double mean = 0.0;
    for (int d = 0; d < D; d++) {
        mean += rowX[d];
    }
    mean /= (double)D;

    // Compute variance
    double var = 0.0;
    for (int d = 0; d < D; d++) {
        double diff = rowX[d] - mean;
        var += diff * diff;
    }
    var /= (double)D;
    double invStd = rsqrt(var + eps);

    // Normalize and scale
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        double x_hat = (rowX[d] - mean) * invStd;
        double g = gamma ? gamma[d] : 1.0;
        double bVal = (has_beta && beta) ? beta[d] : 0.0;
        rowY[d] = x_hat * g + bVal;
    }
}

__global__ void layernorm_bwd_f64_kernel(const double* X, const double* gamma, const double* dY,
                                         double* dX, double* dgamma, double* dbeta,
                                         int batches, int D, double eps, int has_beta) {
    int b = blockIdx.x;
    if (b >= batches) return;

    const double* rowX = X + (b * D);
    const double* rowdY = dY + (b * D);
    double* rowdX = dX ? (dX + (b * D)) : NULL;

    double mean = 0.0;
    for (int d = 0; d < D; d++) mean += rowX[d];
    mean /= (double)D;

    double var = 0.0;
    for (int d = 0; d < D; d++) {
        double diff = rowX[d] - mean;
        var += diff * diff;
    }
    var /= (double)D;
    double invStd = rsqrt(var + eps);

    double sum_dY = 0.0;
    double sum_dY_xhat = 0.0;
    for (int d = 0; d < D; d++) {
        double x_hat = (rowX[d] - mean) * invStd;
        sum_dY += rowdY[d];
        sum_dY_xhat += rowdY[d] * x_hat;
    }

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        double x_hat = (rowX[d] - mean) * invStd;
        if (dgamma) rudy_atomic_add_f64(&dgamma[d], rowdY[d] * x_hat);
        if (has_beta && dbeta) rudy_atomic_add_f64(&dbeta[d], rowdY[d]);

        if (rowdX) {
            double g = gamma ? gamma[d] : 1.0;
            rowdX[d] += (g * invStd) * (rowdY[d] - (sum_dY / (double)D) - (x_hat * sum_dY_xhat / (double)D));
        }
    }
}

// ------------------------------------------------------------------------------
// 2. Pointwise Activation Kernels (ReLU, GELU, SiLU, Sigmoid, Tanh)
// ------------------------------------------------------------------------------

__global__ void activation_fwd_f64_kernel(const double* X, double* Y, int N, int act_type) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double x = X[idx];
        double y = 0.0;
        if (act_type == 0) { // ReLU
            y = (x > 0.0) ? x : 0.0;
        } else if (act_type == 1) { // GELU
            const double sqrt2_pi = 0.7978845608028654;
            double u = sqrt2_pi * (x + 0.044715 * x * x * x);
            y = 0.5 * x * (1.0 + tanh(u));
        } else if (act_type == 2) { // SiLU (Swish)
            y = x / (1.0 + exp(-x));
        } else if (act_type == 3) { // Sigmoid
            y = 1.0 / (1.0 + exp(-x));
        } else if (act_type == 4) { // Tanh
            y = tanh(x);
        } else if (act_type == 5) { // Mish: x * tanh(softplus(x))
            double sp = (x > 20.0) ? x : log1p(exp(x));
            y = x * tanh(sp);
        } else if (act_type == 6) { // Softplus: ln(1 + exp(x))
            y = (x > 20.0) ? x : log1p(exp(x));
        } else if (act_type == 7) { // ELU: x > 0 ? x : (exp(x) - 1.0)
            y = (x > 0.0) ? x : (exp(x) - 1.0);
        } else if (act_type == 8) { // SELU: lambda * (x > 0 ? x : alpha * (exp(x) - 1.0))
            const double selu_lambda = 1.0507009873554804934193349852946;
            const double selu_alpha  = 1.6732632423543772848170429916717;
            y = selu_lambda * ((x > 0.0) ? x : (selu_alpha * (exp(x) - 1.0)));
        } else if (act_type == 9) { // Hardswish: x * clamp(x + 3, 0, 6) / 6
            double lin = x + 3.0;
            if (lin < 0.0) lin = 0.0;
            else if (lin > 6.0) lin = 6.0;
            y = x * lin / 6.0;
        } else if (act_type == 10) { // Hardsigmoid: clamp(x + 3, 0, 6) / 6
            double lin = x + 3.0;
            if (lin < 0.0) lin = 0.0;
            else if (lin > 6.0) lin = 6.0;
            y = lin / 6.0;
        }
        Y[idx] = y;
    }
}

__global__ void activation_bwd_f64_kernel(const double* X, const double* dY, double* dX, int N, int act_type) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double x = X[idx];
        double dy = dY[idx];
        double dx = 0.0;
        if (act_type == 0) { // ReLU
            dx = (x > 0.0) ? dy : 0.0;
        } else if (act_type == 1) { // GELU
            const double sqrt2_pi = 0.7978845608028654;
            double u = sqrt2_pi * (x + 0.044715 * x * x * x);
            double tanh_u = tanh(u);
            double sech2_u = 1.0 - tanh_u * tanh_u;
            double d_gelu = 0.5 * (1.0 + tanh_u) + 0.5 * x * sech2_u * sqrt2_pi * (1.0 + 3.0 * 0.044715 * x * x);
            dx = dy * d_gelu;
        } else if (act_type == 2) { // SiLU (Swish)
            double sig = 1.0 / (1.0 + exp(-x));
            double d_silu = sig * (1.0 + x * (1.0 - sig));
            dx = dy * d_silu;
        } else if (act_type == 3) { // Sigmoid
            double sig = 1.0 / (1.0 + exp(-x));
            dx = dy * sig * (1.0 - sig);
        } else if (act_type == 4) { // Tanh
            double th = tanh(x);
            dx = dy * (1.0 - th * th);
        } else if (act_type == 5) { // Mish derivative
            double sp = (x > 20.0) ? x : log1p(exp(x));
            double tsp = tanh(sp);
            double sig = 1.0 / (1.0 + exp(-x));
            double dmish = tsp + x * (1.0 - tsp * tsp) * sig;
            dx = dy * dmish;
        } else if (act_type == 6) { // Softplus derivative: sigmoid(x)
            double sig = 1.0 / (1.0 + exp(-x));
            dx = dy * sig;
        } else if (act_type == 7) { // ELU derivative
            dx = dy * ((x > 0.0) ? 1.0 : exp(x));
        } else if (act_type == 8) { // SELU derivative
            const double selu_lambda = 1.0507009873554804934193349852946;
            const double selu_alpha  = 1.6732632423543772848170429916717;
            dx = dy * (selu_lambda * ((x > 0.0) ? 1.0 : (selu_alpha * exp(x))));
        } else if (act_type == 9) { // Hardswish derivative
            if (x < -3.0) dx = 0.0;
            else if (x > 3.0) dx = dy;
            else dx = dy * (2.0 * x + 3.0) / 6.0;
        } else if (act_type == 10) { // Hardsigmoid derivative
            if (x >= -3.0 && x <= 3.0) dx = dy / 6.0;
            else dx = 0.0;
        }
        dX[idx] += dx;
    }
}

// ------------------------------------------------------------------------------
// 3. CrossEntropyLoss Kernels
// ------------------------------------------------------------------------------

__global__ void cross_entropy_fwd_f64_kernel(const double* X, const double* target,
                                             double* loss, int B, int C) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) {
        const double* rowX = X + (b * C);
        int target_cls = (int)target[b];
        if (target_cls < 0) target_cls = 0;
        if (target_cls >= C) target_cls = C - 1;

        double maxVal = -1e30;
        for (int c = 0; c < C; c++) {
            if (rowX[c] > maxVal) maxVal = rowX[c];
        }

        double sumExp = 0.0;
        for (int c = 0; c < C; c++) {
            sumExp += exp(rowX[c] - maxVal);
        }

        double logSumExp = maxVal + log(sumExp > 0.0 ? sumExp : 1.0);
        double batch_loss = logSumExp - rowX[target_cls];
        rudy_atomic_add_f64(loss, batch_loss / (double)B);
    }
}

__global__ void cross_entropy_bwd_f64_kernel(const double* X, const double* target,
                                             const double* grad_loss, double* dX, int B, int C) {
    int b = blockIdx.x;
    if (b >= B) return;

    const double* rowX = X + (b * C);
    double* rowdX = dX + (b * C);
    int target_cls = (int)target[b];
    if (target_cls < 0) target_cls = 0;
    if (target_cls >= C) target_cls = C - 1;

    double maxVal = -1e30;
    for (int c = 0; c < C; c++) {
        if (rowX[c] > maxVal) maxVal = rowX[c];
    }

    double sumExp = 0.0;
    for (int c = 0; c < C; c++) {
        sumExp += exp(rowX[c] - maxVal);
    }
    double invSum = sumExp > 0.0 ? (1.0 / sumExp) : 1.0;
    double g = grad_loss ? grad_loss[0] : 1.0;

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        double p = exp(rowX[c] - maxVal) * invSum;
        double t = (c == target_cls) ? 1.0 : 0.0;
        double grad_val = g * (p - t) / (double)B;
        if (!isnan(grad_val) && !isinf(grad_val)) {
            rowdX[c] += grad_val;
        }
    }
}

// ------------------------------------------------------------------------------
// 4. SGD Optimizer Kernel
// ------------------------------------------------------------------------------

__global__ void sgd_step_f64_kernel(double* p, const double* g, double* v, int N,
                                    double lr, double momentum, double weight_decay) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double grad = g[idx];
        if (isnan(grad) || isinf(grad)) grad = 0.0;

        if (weight_decay > 0.0) {
            grad += weight_decay * p[idx];
        }

        if (momentum > 0.0 && v) {
            double v_val = momentum * v[idx] + grad;
            v[idx] = v_val;
            p[idx] -= lr * v_val;
        } else {
            p[idx] -= lr * grad;
        }
    }
}

// ------------------------------------------------------------------------------
// 5. Rotary Position Embedding (RoPE) Kernel
// ------------------------------------------------------------------------------

__global__ void rope_fwd_f64_kernel(const double* X, const double* cos_tab, const double* sin_tab,
                                    double* Y, int batches, int seq_len, int num_heads, int head_dim) {
    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batches * seq_len * num_heads * half_dim;
    if (idx >= total_elements) return;

    int d = idx % half_dim;
    int rem = idx / half_dim;
    int h = rem % num_heads;
    rem = rem / num_heads;
    int s = rem % seq_len;
    int b = rem / seq_len;

    int base_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
    int i0 = base_offset + (2 * d);
    int i1 = base_offset + (2 * d + 1);

    int tab_offset = s * half_dim + d;
    double c = cos_tab[tab_offset];
    double s_val = sin_tab[tab_offset];

    double x0 = X[i0];
    double x1 = X[i1];

    Y[i0] = x0 * c - x1 * s_val;
    Y[i1] = x0 * s_val + x1 * c;
}

// ------------------------------------------------------------------------------
// 6. Scaled Dot-Product Attention (SDPA) Kernels
// ------------------------------------------------------------------------------

__global__ void sdpa_scores_f64_kernel(const double* Q, const double* K, const double* mask,
                                       double* S, int B, int Sq, int Sk, int D,
                                       double scale, int is_causal) {
    int q_idx = blockIdx.x; // in [0, B * Sq)
    if (q_idx >= B * Sq) return;

    int b = q_idx / Sq;
    int i = q_idx % Sq;

    const double* q_row = Q + (b * Sq + i) * D;
    double* s_row = S + (b * Sq + i) * Sk;

    for (int j = threadIdx.x; j < Sk; j += blockDim.x) {
        if (is_causal && j > i) {
            s_row[j] = -1e30;
        } else {
            const double* k_row = K + (b * Sk + j) * D;
            double dot = 0.0;
            for (int d = 0; d < D; d++) {
                dot += q_row[d] * k_row[d];
            }
            double score = dot * scale;
            if (mask) {
                score += mask[(b * Sq + i) * Sk + j];
            }
            s_row[j] = score;
        }
    }
}

__global__ void sdpa_softmax_and_pv_f64_kernel(const double* S, const double* V, double* O,
                                               int B, int Sq, int Sk, int Dv) {
    int q_idx = blockIdx.x; // in [0, B * Sq)
    if (q_idx >= B * Sq) return;

    int b = q_idx / Sq;
    int i = q_idx % Sq;

    const double* s_row = S + (b * Sq + i) * Sk;
    const double* v_batch = V + (b * Sk) * Dv;
    double* o_row = O + (b * Sq + i) * Dv;

    double max_val = -1e30;
    for (int j = 0; j < Sk; j++) {
        if (s_row[j] > max_val) max_val = s_row[j];
    }

    double sum_exp = 0.0;
    for (int j = 0; j < Sk; j++) {
        sum_exp += exp(s_row[j] - max_val);
    }
    double inv_sum = sum_exp > 0.0 ? (1.0 / sum_exp) : 1.0;

    for (int d = threadIdx.x; d < Dv; d += blockDim.x) {
        double acc = 0.0;
        for (int j = 0; j < Sk; j++) {
            double p = exp(s_row[j] - max_val) * inv_sum;
            acc += p * v_batch[j * Dv + d];
        }
        o_row[d] = acc;
    }
}

// ------------------------------------------------------------------------------
// 7. HuberLoss Kernels
// ------------------------------------------------------------------------------

__global__ void huber_loss_fwd_f64_kernel(const double* pred, const double* target,
                                          double* loss, int N, double delta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double diff = pred[idx] - target[idx];
        double abs_diff = fabs(diff);
        double l = 0.0;
        if (abs_diff <= delta) {
            l = 0.5 * diff * diff;
        } else {
            l = delta * (abs_diff - 0.5 * delta);
        }
        rudy_atomic_add_f64(loss, l / (double)N);
    }
}

__global__ void huber_loss_bwd_f64_kernel(const double* pred, const double* target,
                                          const double* grad_loss, double* dX, int N, double delta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double diff = pred[idx] - target[idx];
        double abs_diff = fabs(diff);
        double g = grad_loss ? grad_loss[0] : 1.0;
        double grad = 0.0;
        if (abs_diff <= delta) {
            grad = diff;
        } else {
            grad = delta * ((diff > 0.0) ? 1.0 : -1.0);
        }
        dX[idx] += g * grad / (double)N;
    }
}

// ------------------------------------------------------------------------------
// 8. Elementwise SIMD Math & Comparisons Kernels
// ------------------------------------------------------------------------------

__global__ void elem_math_fwd_f64_kernel(const double* X, double* Y, int N, int op_code, double scalar_param) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double x = X[idx];
        double y = 0.0;
        switch (op_code) {
            case 0: // rsqrt
                y = (x > 0.0) ? rsqrt(x) : 0.0;
                break;
            case 1: // square
                y = x * x;
                break;
            case 2: // reciprocal
                y = (x != 0.0) ? (1.0 / x) : 0.0;
                break;
            case 3: // sign
                y = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
                break;
            case 4: // round
                y = round(x);
                break;
            case 5: // floor
                y = floor(x);
                break;
            case 6: // ceil
                y = ceil(x);
                break;
            case 7: // trunc
                y = trunc(x);
                break;
            case 8: // log1p
                y = log1p(x);
                break;
            case 9: // expm1
                y = expm1(x);
                break;
            case 10: // clamp_min
                y = (x < scalar_param) ? scalar_param : x;
                break;
            case 11: // clamp_max
                y = (x > scalar_param) ? scalar_param : x;
                break;
            case 12: // abs
                y = fabs(x);
                break;
            case 13: // scalar_add (P2-2e/KI-21)
                y = x + scalar_param;
                break;
            case 14: // scalar_sub (x - s)
                y = x - scalar_param;
                break;
            case 15: // scalar_mul (x * s)
                y = x * scalar_param;
                break;
            case 16: // scalar_div (x / s)
                y = (scalar_param != 0.0) ? (x / scalar_param) : 0.0;
                break;
            case 17: // scalar_rsub (s - x)
                y = scalar_param - x;
                break;
            case 18: // scalar_rdiv (s / x)
                y = (x != 0.0) ? (scalar_param / x) : 0.0;
                break;
            default:
                y = x;
                break;
        }
        Y[idx] = y;
    }
}

__global__ void elem_binary_fwd_f64_kernel(const double* A, const double* B, double* C, int N, int op_code) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double a = A[idx];
        double b = B[idx];
        double c = 0.0;
        switch (op_code) {
            case 0: c = fmax(a, b); break;
            case 1: c = fmin(a, b); break;
            case 2: c = (a == b) ? 1.0 : 0.0; break;
            case 3: c = (a != b) ? 1.0 : 0.0; break;
            case 4: c = (a > b)  ? 1.0 : 0.0; break;
            case 5: c = (a >= b) ? 1.0 : 0.0; break;
            case 6: c = (a < b)  ? 1.0 : 0.0; break;
            case 7: c = (a <= b) ? 1.0 : 0.0; break;
            case 8: c = a + b; break;   /* P2-2e/KI-21 */
            case 9: c = a - b; break;
            case 10: c = a * b; break;
            case 11: c = (b != 0.0) ? (a / b) : 0.0; break;
            default: c = 0.0; break;
        }
        C[idx] = c;
    }
}

__global__ void norm_fwd_f64_kernel(const double* X, double* out_sum, int N, double p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double val = fabs(X[idx]);
        double term = (p == 2.0) ? (val * val) : pow(val, p);
        rudy_atomic_add_f64(out_sum, term);
    }
}

// ------------------------------------------------------------------------------
// Exported C APIs for Neural Extensions
// ------------------------------------------------------------------------------

extern "C" {

RUDY_CUDA_EXPORT int rudy_cuda_layernorm_forward_f64(const double* X, const double* gamma, const double* beta,
                                                     double* Y, int batches, int D, double eps, int has_beta) {
    if (!X || !Y || batches <= 0 || D <= 0) return 0;
    size_t sz_X = (size_t)batches * D * sizeof(double);
    size_t sz_D = (size_t)D * sizeof(double);

    bool free_X = false, free_G = false, free_B = false, free_Y = false;
    double *d_X = (double*)X, *d_G = (double*)gamma, *d_B = (double*)beta, *d_Y = Y;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (gamma && !is_cuda_device_ptr(gamma)) {
        if (cudaMalloc(&d_G, sz_D) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_G, gamma, sz_D, cudaMemcpyHostToDevice);
        free_G = true;
    }
    if (has_beta && beta && !is_cuda_device_ptr(beta)) {
        if (cudaMalloc(&d_B, sz_D) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); return 0;
        }
        cudaMemcpy(d_B, beta, sz_D, cudaMemcpyHostToDevice);
        free_B = true;
    }
    if (!is_cuda_device_ptr(Y)) {
        if (cudaMalloc(&d_Y, sz_X) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); if (free_B) cudaFree(d_B); return 0;
        }
        free_Y = true;
    }

    int threads = (D < 256) ? D : 256;
    if (threads < 32) threads = 32;
    layernorm_fwd_f64_kernel<<<batches, threads>>>(d_X, d_G, d_B, d_Y, batches, D, eps, has_beta);
    cudaDeviceSynchronize();

    if (free_Y) { cudaMemcpy(Y, d_Y, sz_X, cudaMemcpyDeviceToHost); cudaFree(d_Y); }
    if (free_X) cudaFree(d_X);
    if (free_G) cudaFree(d_G);
    if (free_B) cudaFree(d_B);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_layernorm_backward_f64(const double* X, const double* gamma, const double* dY,
                                                      double* dX, double* dgamma, double* dbeta,
                                                      int batches, int D, double eps, int has_beta) {
    if (!X || !dY || batches <= 0 || D <= 0) return 0;
    size_t sz_X = (size_t)batches * D * sizeof(double);
    size_t sz_D = (size_t)D * sizeof(double);

    bool free_X = false, free_G = false, free_dY = false;
    bool free_dX = false, free_dG = false, free_dB = false;
    double *d_X = (double*)X, *d_G = (double*)gamma, *d_dY = (double*)dY;
    double *d_dX = dX, *d_dG = dgamma, *d_dB = dbeta;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (gamma && !is_cuda_device_ptr(gamma)) {
        if (cudaMalloc(&d_G, sz_D) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_G, gamma, sz_D, cudaMemcpyHostToDevice);
        free_G = true;
    }
    if (!is_cuda_device_ptr(dY)) {
        if (cudaMalloc(&d_dY, sz_X) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); return 0;
        }
        cudaMemcpy(d_dY, dY, sz_X, cudaMemcpyHostToDevice);
        free_dY = true;
    }

    if (dX && !is_cuda_device_ptr(dX)) {
        if (cudaMalloc(&d_dX, sz_X) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); if (free_dY) cudaFree(d_dY); return 0;
        }
        cudaMemcpy(d_dX, dX, sz_X, cudaMemcpyHostToDevice);
        free_dX = true;
    }
    if (dgamma && !is_cuda_device_ptr(dgamma)) {
        if (cudaMalloc(&d_dG, sz_D) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); if (free_dY) cudaFree(d_dY);
            if (free_dX) cudaFree(d_dX); return 0;
        }
        cudaMemcpy(d_dG, dgamma, sz_D, cudaMemcpyHostToDevice);
        free_dG = true;
    }
    if (has_beta && dbeta && !is_cuda_device_ptr(dbeta)) {
        if (cudaMalloc(&d_dB, sz_D) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_G) cudaFree(d_G); if (free_dY) cudaFree(d_dY);
            if (free_dX) cudaFree(d_dX); if (free_dG) cudaFree(d_dG); return 0;
        }
        cudaMemcpy(d_dB, dbeta, sz_D, cudaMemcpyHostToDevice);
        free_dB = true;
    }

    int threads = (D < 256) ? D : 256;
    if (threads < 32) threads = 32;
    layernorm_bwd_f64_kernel<<<batches, threads>>>(d_X, d_G, d_dY, d_dX, d_dG, d_dB, batches, D, eps, has_beta);
    cudaDeviceSynchronize();

    if (free_dX) { cudaMemcpy(dX, d_dX, sz_X, cudaMemcpyDeviceToHost); cudaFree(d_dX); }
    if (free_dG) { cudaMemcpy(dgamma, d_dG, sz_D, cudaMemcpyDeviceToHost); cudaFree(d_dG); }
    if (free_dB) { cudaMemcpy(dbeta, d_dB, sz_D, cudaMemcpyDeviceToHost); cudaFree(d_dB); }

    if (free_X) cudaFree(d_X);
    if (free_G) cudaFree(d_G);
    if (free_dY) cudaFree(d_dY);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_activation_forward_f64(const double* X, double* Y, int N, int act_type) {
    if (!X || !Y || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_X = false, free_Y = false;
    double *d_X = (double*)X, *d_Y = Y;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (!is_cuda_device_ptr(Y)) {
        if (cudaMalloc(&d_Y, sz) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        free_Y = true;
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    activation_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_Y, N, act_type);
    cudaDeviceSynchronize();

    if (free_Y) { cudaMemcpy(Y, d_Y, sz, cudaMemcpyDeviceToHost); cudaFree(d_Y); }
    if (free_X) cudaFree(d_X);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_activation_backward_f64(const double* X, const double* dY, double* dX, int N, int act_type) {
    if (!X || !dY || !dX || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_X = false, free_dY = false, free_dX = false;
    double *d_X = (double*)X, *d_dY = (double*)dY, *d_dX = dX;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (!is_cuda_device_ptr(dY)) {
        if (cudaMalloc(&d_dY, sz) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_dY, dY, sz, cudaMemcpyHostToDevice);
        free_dY = true;
    }
    if (!is_cuda_device_ptr(dX)) {
        if (cudaMalloc(&d_dX, sz) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_dY) cudaFree(d_dY); return 0;
        }
        cudaMemcpy(d_dX, dX, sz, cudaMemcpyHostToDevice);
        free_dX = true;
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    activation_bwd_f64_kernel<<<blocks, threads>>>(d_X, d_dY, d_dX, N, act_type);
    cudaDeviceSynchronize();

    if (free_dX) { cudaMemcpy(dX, d_dX, sz, cudaMemcpyDeviceToHost); cudaFree(d_dX); }
    if (free_X) cudaFree(d_X);
    if (free_dY) cudaFree(d_dY);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_cross_entropy_forward_f64(const double* X, const double* target,
                                                         double* loss, int B, int C) {
    if (!X || !target || !loss || B <= 0 || C <= 0) return 0;
    size_t sz_X = (size_t)B * C * sizeof(double);
    size_t sz_T = (size_t)B * sizeof(double);

    bool free_X = false, free_T = false, free_L = false;
    double *d_X = (double*)X, *d_T = (double*)target, *d_L = loss;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (!is_cuda_device_ptr(target)) {
        if (cudaMalloc(&d_T, sz_T) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_T, target, sz_T, cudaMemcpyHostToDevice);
        free_T = true;
    }
    if (!is_cuda_device_ptr(loss)) {
        if (cudaMalloc(&d_L, sizeof(double)) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_T) cudaFree(d_T); return 0;
        }
        cudaMemset(d_L, 0, sizeof(double));
        free_L = true;
    } else {
        cudaMemset(d_L, 0, sizeof(double));
    }

    int threads = (B < 256) ? B : 256;
    int blocks = (B + threads - 1) / threads;
    cross_entropy_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_T, d_L, B, C);
    cudaDeviceSynchronize();

    if (free_L) { cudaMemcpy(loss, d_L, sizeof(double), cudaMemcpyDeviceToHost); cudaFree(d_L); }
    if (free_X) cudaFree(d_X);
    if (free_T) cudaFree(d_T);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_cross_entropy_backward_f64(const double* X, const double* target,
                                                          const double* grad_loss, double* dX, int B, int C) {
    if (!X || !target || !dX || B <= 0 || C <= 0) return 0;
    size_t sz_X = (size_t)B * C * sizeof(double);
    size_t sz_T = (size_t)B * sizeof(double);

    bool free_X = false, free_T = false, free_G = false, free_dX = false;
    double *d_X = (double*)X, *d_T = (double*)target, *d_G = (double*)grad_loss, *d_dX = dX;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (!is_cuda_device_ptr(target)) {
        if (cudaMalloc(&d_T, sz_T) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_T, target, sz_T, cudaMemcpyHostToDevice);
        free_T = true;
    }
    if (grad_loss && !is_cuda_device_ptr(grad_loss)) {
        if (cudaMalloc(&d_G, sizeof(double)) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_T) cudaFree(d_T); return 0;
        }
        cudaMemcpy(d_G, grad_loss, sizeof(double), cudaMemcpyHostToDevice);
        free_G = true;
    }
    if (!is_cuda_device_ptr(dX)) {
        if (cudaMalloc(&d_dX, sz_X) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_T) cudaFree(d_T); if (free_G) cudaFree(d_G); return 0;
        }
        cudaMemcpy(d_dX, dX, sz_X, cudaMemcpyHostToDevice);
        free_dX = true;
    }

    int threads = (C < 256) ? C : 256;
    if (threads < 32) threads = 32;
    cross_entropy_bwd_f64_kernel<<<B, threads>>>(d_X, d_T, d_G, d_dX, B, C);
    cudaDeviceSynchronize();

    if (free_dX) { cudaMemcpy(dX, d_dX, sz_X, cudaMemcpyDeviceToHost); cudaFree(d_dX); }
    if (free_X) cudaFree(d_X);
    if (free_T) cudaFree(d_T);
    if (free_G) cudaFree(d_G);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_sgd_step_f64(double* p, const double* g, double* v, int N,
                                            double lr, double momentum, double weight_decay) {
    if (!p || !g || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_P = false, free_G = false, free_V = false;
    double *d_P = p, *d_G = (double*)g, *d_V = v;

    if (!is_cuda_device_ptr(p)) {
        if (cudaMalloc(&d_P, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_P, p, sz, cudaMemcpyHostToDevice);
        free_P = true;
    }
    if (!is_cuda_device_ptr(g)) {
        if (cudaMalloc(&d_G, sz) != cudaSuccess) { if (free_P) cudaFree(d_P); return 0; }
        cudaMemcpy(d_G, g, sz, cudaMemcpyHostToDevice);
        free_G = true;
    }
    if (v && !is_cuda_device_ptr(v)) {
        if (cudaMalloc(&d_V, sz) != cudaSuccess) {
            if (free_P) cudaFree(d_P); if (free_G) cudaFree(d_G); return 0;
        }
        cudaMemcpy(d_V, v, sz, cudaMemcpyHostToDevice);
        free_V = true;
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    sgd_step_f64_kernel<<<blocks, threads>>>(d_P, d_G, d_V, N, lr, momentum, weight_decay);
    cudaDeviceSynchronize();

    if (free_P) { cudaMemcpy(p, d_P, sz, cudaMemcpyDeviceToHost); cudaFree(d_P); }
    if (free_V && v) { cudaMemcpy(v, d_V, sz, cudaMemcpyDeviceToHost); cudaFree(d_V); }
    if (free_G) cudaFree(d_G);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_rope_forward_f64(const double* X, const double* cos_tab, const double* sin_tab,
                                                double* Y, int batches, int seq_len, int num_heads, int head_dim) {
    if (!X || !cos_tab || !sin_tab || !Y || batches <= 0 || seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return 0;
    int half_dim = head_dim / 2;
    int total_elements = batches * seq_len * num_heads * half_dim;
    size_t sz_X = (size_t)batches * seq_len * num_heads * head_dim * sizeof(double);
    size_t sz_tab = (size_t)seq_len * half_dim * sizeof(double);

    bool free_X = false, free_C = false, free_S = false, free_Y = false;
    double *d_X = (double*)X, *d_C = (double*)cos_tab, *d_S = (double*)sin_tab, *d_Y = Y;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz_X) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz_X, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (!is_cuda_device_ptr(cos_tab)) {
        if (cudaMalloc(&d_C, sz_tab) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        cudaMemcpy(d_C, cos_tab, sz_tab, cudaMemcpyHostToDevice);
        free_C = true;
    }
    if (!is_cuda_device_ptr(sin_tab)) {
        if (cudaMalloc(&d_S, sz_tab) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_C) cudaFree(d_C); return 0;
        }
        cudaMemcpy(d_S, sin_tab, sz_tab, cudaMemcpyHostToDevice);
        free_S = true;
    }
    if (!is_cuda_device_ptr(Y)) {
        if (cudaMalloc(&d_Y, sz_X) != cudaSuccess) {
            if (free_X) cudaFree(d_X); if (free_C) cudaFree(d_C); if (free_S) cudaFree(d_S); return 0;
        }
        free_Y = true;
    }

    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;
    rope_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_C, d_S, d_Y, batches, seq_len, num_heads, head_dim);
    cudaDeviceSynchronize();

    if (free_Y) { cudaMemcpy(Y, d_Y, sz_X, cudaMemcpyDeviceToHost); cudaFree(d_Y); }
    if (free_X) cudaFree(d_X);
    if (free_C) cudaFree(d_C);
    if (free_S) cudaFree(d_S);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_sdpa_forward_f64(const double* Q, const double* K, const double* V,
                                                const double* mask, double* O,
                                                int batches, int Sq, int Sk, int D, int Dv,
                                                double scale, int is_causal) {
    if (!Q || !K || !V || !O || batches <= 0 || Sq <= 0 || Sk <= 0 || D <= 0 || Dv <= 0) return 0;

    size_t sz_Q = (size_t)batches * Sq * D * sizeof(double);
    size_t sz_K = (size_t)batches * Sk * D * sizeof(double);
    size_t sz_V = (size_t)batches * Sk * Dv * sizeof(double);
    size_t sz_O = (size_t)batches * Sq * Dv * sizeof(double);
    size_t sz_S = (size_t)batches * Sq * Sk * sizeof(double);
    size_t sz_M = mask ? ((size_t)batches * Sq * Sk * sizeof(double)) : 0;

    bool free_Q = false, free_K = false, free_V = false, free_O = false, free_M = false;
    double *d_Q = (double*)Q, *d_K = (double*)K, *d_V = (double*)V, *d_O = O;
    double *d_M = (double*)mask;

    if (!is_cuda_device_ptr(Q)) {
        if (cudaMalloc(&d_Q, sz_Q) != cudaSuccess) return 0;
        cudaMemcpy(d_Q, Q, sz_Q, cudaMemcpyHostToDevice);
        free_Q = true;
    }
    if (!is_cuda_device_ptr(K)) {
        if (cudaMalloc(&d_K, sz_K) != cudaSuccess) { if (free_Q) cudaFree(d_Q); return 0; }
        cudaMemcpy(d_K, K, sz_K, cudaMemcpyHostToDevice);
        free_K = true;
    }
    if (!is_cuda_device_ptr(V)) {
        if (cudaMalloc(&d_V, sz_V) != cudaSuccess) {
            if (free_Q) cudaFree(d_Q); if (free_K) cudaFree(d_K); return 0;
        }
        cudaMemcpy(d_V, V, sz_V, cudaMemcpyHostToDevice);
        free_V = true;
    }
    if (mask && !is_cuda_device_ptr(mask)) {
        if (cudaMalloc(&d_M, sz_M) != cudaSuccess) {
            if (free_Q) cudaFree(d_Q); if (free_K) cudaFree(d_K); if (free_V) cudaFree(d_V); return 0;
        }
        cudaMemcpy(d_M, mask, sz_M, cudaMemcpyHostToDevice);
        free_M = true;
    }
    if (!is_cuda_device_ptr(O)) {
        if (cudaMalloc(&d_O, sz_O) != cudaSuccess) {
            if (free_Q) cudaFree(d_Q); if (free_K) cudaFree(d_K); if (free_V) cudaFree(d_V);
            if (free_M) cudaFree(d_M); return 0;
        }
        free_O = true;
    }

    double* d_S = NULL;
    if (cudaMalloc(&d_S, sz_S) != cudaSuccess) {
        if (free_Q) cudaFree(d_Q); if (free_K) cudaFree(d_K); if (free_V) cudaFree(d_V);
        if (free_M) cudaFree(d_M); if (free_O) cudaFree(d_O); return 0;
    }

    int grid_queries = batches * Sq;
    int threads = (Sk < 256) ? (Sk > 32 ? Sk : 32) : 256;

    sdpa_scores_f64_kernel<<<grid_queries, threads>>>(d_Q, d_K, d_M, d_S, batches, Sq, Sk, D, scale, is_causal);
    cudaDeviceSynchronize();

    threads = (Dv < 256) ? (Dv > 32 ? Dv : 32) : 256;
    sdpa_softmax_and_pv_f64_kernel<<<grid_queries, threads>>>(d_S, d_V, d_O, batches, Sq, Sk, Dv);
    cudaDeviceSynchronize();

    cudaFree(d_S);

    if (free_O) { cudaMemcpy(O, d_O, sz_O, cudaMemcpyDeviceToHost); cudaFree(d_O); }
    if (free_Q) cudaFree(d_Q);
    if (free_K) cudaFree(d_K);
    if (free_V) cudaFree(d_V);
    if (free_M) cudaFree(d_M);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_huber_loss_forward_f64(const double* pred, const double* target,
                                                      double* loss, int N, double delta) {
    if (!pred || !target || !loss || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_P = false, free_T = false, free_L = false;
    double *d_P = (double*)pred, *d_T = (double*)target, *d_L = loss;

    if (!is_cuda_device_ptr(pred)) {
        if (cudaMalloc(&d_P, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_P, pred, sz, cudaMemcpyHostToDevice);
        free_P = true;
    }
    if (!is_cuda_device_ptr(target)) {
        if (cudaMalloc(&d_T, sz) != cudaSuccess) { if (free_P) cudaFree(d_P); return 0; }
        cudaMemcpy(d_T, target, sz, cudaMemcpyHostToDevice);
        free_T = true;
    }
    if (!is_cuda_device_ptr(loss)) {
        if (cudaMalloc(&d_L, sizeof(double)) != cudaSuccess) {
            if (free_P) cudaFree(d_P); if (free_T) cudaFree(d_T); return 0;
        }
        cudaMemset(d_L, 0, sizeof(double));
        free_L = true;
    } else {
        cudaMemset(d_L, 0, sizeof(double));
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    huber_loss_fwd_f64_kernel<<<blocks, threads>>>(d_P, d_T, d_L, N, delta);
    cudaDeviceSynchronize();

    if (free_L) { cudaMemcpy(loss, d_L, sizeof(double), cudaMemcpyDeviceToHost); cudaFree(d_L); }
    if (free_P) cudaFree(d_P);
    if (free_T) cudaFree(d_T);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_huber_loss_backward_f64(const double* pred, const double* target,
                                                       const double* grad_loss, double* dX, int N, double delta) {
    if (!pred || !target || !dX || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_P = false, free_T = false, free_G = false, free_dX = false;
    double *d_P = (double*)pred, *d_T = (double*)target, *d_G = (double*)grad_loss, *d_dX = dX;

    if (!is_cuda_device_ptr(pred)) {
        if (cudaMalloc(&d_P, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_P, pred, sz, cudaMemcpyHostToDevice);
        free_P = true;
    }
    if (!is_cuda_device_ptr(target)) {
        if (cudaMalloc(&d_T, sz) != cudaSuccess) { if (free_P) cudaFree(d_P); return 0; }
        cudaMemcpy(d_T, target, sz, cudaMemcpyHostToDevice);
        free_T = true;
    }
    if (grad_loss && !is_cuda_device_ptr(grad_loss)) {
        if (cudaMalloc(&d_G, sizeof(double)) != cudaSuccess) {
            if (free_P) cudaFree(d_P); if (free_T) cudaFree(d_T); return 0;
        }
        cudaMemcpy(d_G, grad_loss, sizeof(double), cudaMemcpyHostToDevice);
        free_G = true;
    }
    if (!is_cuda_device_ptr(dX)) {
        if (cudaMalloc(&d_dX, sz) != cudaSuccess) {
            if (free_P) cudaFree(d_P); if (free_T) cudaFree(d_T); if (free_G) cudaFree(d_G); return 0;
        }
        cudaMemcpy(d_dX, dX, sz, cudaMemcpyHostToDevice);
        free_dX = true;
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    huber_loss_bwd_f64_kernel<<<blocks, threads>>>(d_P, d_T, d_G, d_dX, N, delta);
    cudaDeviceSynchronize();

    if (free_dX) { cudaMemcpy(dX, d_dX, sz, cudaMemcpyDeviceToHost); cudaFree(d_dX); }
    if (free_P) cudaFree(d_P);
    if (free_T) cudaFree(d_T);
    if (free_G) cudaFree(d_G);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_elem_math_f64(const double* X, double* Y, int N, int op_code, double scalar_param) {
    if (!X || !Y || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_X = false, free_Y = false;
    double *d_X = (double*)X, *d_Y = Y;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz, cudaMemcpyHostToDevice);
        free_X = true;
    }
    if (!is_cuda_device_ptr(Y)) {
        if (cudaMalloc(&d_Y, sz) != cudaSuccess) { if (free_X) cudaFree(d_X); return 0; }
        free_Y = true;
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    elem_math_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_Y, N, op_code, scalar_param);
    cudaDeviceSynchronize();

    if (free_Y) { cudaMemcpy(Y, d_Y, sz, cudaMemcpyDeviceToHost); cudaFree(d_Y); }
    if (free_X) cudaFree(d_X);
    return 1;
}

RUDY_CUDA_EXPORT int rudy_cuda_elem_binary_f64(const double* A, const double* B, double* C, int N, int op_code) {
    if (!A || !B || !C || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_A = false, free_B = false, free_C = false;
    double *d_A = (double*)A, *d_B = (double*)B, *d_C = C;

    if (!is_cuda_device_ptr(A)) {
        if (cudaMalloc(&d_A, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_A, A, sz, cudaMemcpyHostToDevice);
        free_A = true;
    }
    if (!is_cuda_device_ptr(B)) {
        if (cudaMalloc(&d_B, sz) != cudaSuccess) { if (free_A) cudaFree(d_A); return 0; }
        cudaMemcpy(d_B, B, sz, cudaMemcpyHostToDevice);
        free_B = true;
    }
    if (!is_cuda_device_ptr(C)) {
        if (cudaMalloc(&d_C, sz) != cudaSuccess) {
            if (free_A) cudaFree(d_A); if (free_B) cudaFree(d_B); return 0;
        }
        free_C = true;
    }

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    elem_binary_fwd_f64_kernel<<<blocks, threads>>>(d_A, d_B, d_C, N, op_code);
    cudaDeviceSynchronize();

    if (free_C) { cudaMemcpy(C, d_C, sz, cudaMemcpyDeviceToHost); cudaFree(d_C); }
    if (free_A) cudaFree(d_A);
    if (free_B) cudaFree(d_B);
    return 1;
}

/* P2-2e: total device memory in MB (residency budget default = 25% VRAM).
 * Returns 0 when the query fails (engine then keeps the budget unlimited). */
RUDY_CUDA_EXPORT int rudy_cuda_total_mem_mb(void) {
    size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) return 0;
    return (int)(totalBytes / ((size_t)1024 * (size_t)1024));
}

RUDY_CUDA_EXPORT int rudy_cuda_norm_f64(const double* X, double* out_val, int N, double p) {
    if (!X || !out_val || N <= 0) return 0;
    size_t sz = (size_t)N * sizeof(double);
    bool free_X = false;
    double *d_X = (double*)X;

    if (!is_cuda_device_ptr(X)) {
        if (cudaMalloc(&d_X, sz) != cudaSuccess) return 0;
        cudaMemcpy(d_X, X, sz, cudaMemcpyHostToDevice);
        free_X = true;
    }

    double* d_out = NULL;
    if (cudaMalloc(&d_out, sizeof(double)) != cudaSuccess) {
        if (free_X) cudaFree(d_X); return 0;
    }
    cudaMemset(d_out, 0, sizeof(double));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    norm_fwd_f64_kernel<<<blocks, threads>>>(d_X, d_out, N, p);
    cudaDeviceSynchronize();

    double host_sum = 0.0;
    cudaMemcpy(&host_sum, d_out, sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    if (free_X) cudaFree(d_X);

    *out_val = (p == 2.0) ? sqrt(host_sum) : pow(host_sum, 1.0 / p);
    return 1;
}

} // extern "C"
