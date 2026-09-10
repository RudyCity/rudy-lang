// ==============================================================================
// RudyLang — Native CUDA GPU Neural Extensions (NVIDIA RTX 3070 Ti)
// LayerNorm, Pointwise Activations (ReLU/GELU/SiLU), CrossEntropy, SGD & RoPE
// ==============================================================================

#include "rudy_cuda_common.cuh"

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

} // extern "C"
