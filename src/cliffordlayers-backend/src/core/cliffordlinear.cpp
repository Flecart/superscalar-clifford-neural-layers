#include "cliffordlinear.h"

#include "cliffordkernels.h"

void _clifford_linear_forward(const int B, const int I, const int N, const int O,
                              const float *x_ptr, const float *bias_ptr, float *kernel_ptr,
                              float *out_ptr) {
    for (int b = 0; b < B; b++) {
        const float *current_x_ptr = &x_ptr[b * N * I];
        float *current_out_ptr = &out_ptr[b * N * O];
        for (int n = 0; n < N; n++) {
            for (int i = 0; i < O; i++) {
                float accumulator = 0.0f;
                for (int j = 0; j < N * I; j++) {
                    accumulator +=
                        kernel_ptr[N * I * (n * O + i) + j] * current_x_ptr[(j % I) * N + (j / I)];
                }
                if (bias_ptr != nullptr) {
                    accumulator += bias_ptr[n * O + i];
                }
                current_out_ptr[N * i + n] = accumulator;
            }
        }
    }
}

void _clifford_linear_1d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_2d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _get_2d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_3d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _get_3d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}
