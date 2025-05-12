#include "cliffordkernels.h"
#include "cliffordlinear.h"

void _clifford_linear_2d_forward_baseline(const int B, const int I, const int N /* = 4*/,
                                          const int O, const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    _get_2d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_2d_forward_first_optimization(const int B, const int I, const int N,
                                                    const int O, const float *x_ptr,
                                                    const float *w_ptr, const float *g_ptr,
                                                    const float *bias_ptr, float *kernel_ptr,
                                                    float *out_ptr) {
    // const int N = 4; n_blades

    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;
    float g0 = g_ptr[0];
    float g1 = g_ptr[1];

    for (int o = 0; o < O; ++o) {
        int rb0 = o * N * I;
        int rb1 = (O + o) * N * I;
        int rb2 = (2 * O + o) * N * I;
        int rb3 = (3 * O + o) * N * I;

        for (int i = 0; i < I; ++i) {
            kernel_ptr[rb0 + 0 * I + i] = w0[o * I + i];
            kernel_ptr[rb0 + 1 * I + i] = g0 * w1[o * I + i];
            kernel_ptr[rb0 + 2 * I + i] = g1 * w2[o * I + i];
            kernel_ptr[rb0 + 3 * I + i] = -g0 * g1 * w3[o * I + i];

            kernel_ptr[rb1 + 0 * I + i] = w1[o * I + i];
            kernel_ptr[rb1 + 1 * I + i] = w0[o * I + i];
            kernel_ptr[rb1 + 2 * I + i] = -g1 * w3[o * I + i];
            kernel_ptr[rb1 + 3 * I + i] = g1 * w2[o * I + i];

            kernel_ptr[rb2 + 0 * I + i] = w2[o * I + i];
            kernel_ptr[rb2 + 1 * I + i] = g0 * w3[o * I + i];
            kernel_ptr[rb2 + 2 * I + i] = w0[o * I + i];
            kernel_ptr[rb2 + 3 * I + i] = -g0 * w1[o * I + i];

            kernel_ptr[rb3 + 0 * I + i] = w3[o * I + i];
            kernel_ptr[rb3 + 1 * I + i] = w2[o * I + i];
            kernel_ptr[rb3 + 2 * I + i] = -w1[o * I + i];
            kernel_ptr[rb3 + 3 * I + i] = w0[o * I + i];
        }
    }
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

void _clifford_linear_2d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_2d_forward_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_2d_forward = {
    {"baseline", _clifford_linear_2d_forward_baseline},
    {"first_opt", _clifford_linear_2d_forward_first_optimization}};
