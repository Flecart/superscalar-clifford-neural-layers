#include "cliffordlinear.h"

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
