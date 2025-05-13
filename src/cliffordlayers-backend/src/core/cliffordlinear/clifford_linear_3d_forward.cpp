#include "cliffordkernels.h"
#include "cliffordlinear.h"

void _clifford_linear_3d_forward_baseline(const int B, const int I, const int N /* = 8*/,
                                          const int O, const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    _get_3d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_3d_forward_first_optmization(const int B, const int I, const int N,
                                                   const int O, const float *x_ptr,
                                                   const float *w_ptr, const float *g_ptr,
                                                   const float *bias_ptr, float *kernel_ptr,
                                                   float *out_ptr) {
    // const int N = 8; always

    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;
    const float *w4 = w_ptr + 4 * O * I;
    const float *w5 = w_ptr + 5 * O * I;
    const float *w6 = w_ptr + 6 * O * I;
    const float *w7 = w_ptr + 7 * O * I;

    float g0 = g_ptr[0], g1 = g_ptr[1], g2 = g_ptr[2];
    float g01 = g0 * g1, g02 = g0 * g2, g12 = g1 * g2, g012 = g0 * g1 * g2;

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            int rb0 = (0 * O + o) * N * I;
            kernel_ptr[rb0 + 0 * I + i] = w0[o * I + i];
            kernel_ptr[rb0 + 1 * I + i] = g0 * w1[o * I + i];
            kernel_ptr[rb0 + 2 * I + i] = g1 * w2[o * I + i];
            kernel_ptr[rb0 + 3 * I + i] = g2 * w3[o * I + i];
            kernel_ptr[rb0 + 4 * I + i] = -g01 * w4[o * I + i];
            kernel_ptr[rb0 + 5 * I + i] = -g02 * w5[o * I + i];
            kernel_ptr[rb0 + 6 * I + i] = -g12 * w6[o * I + i];
            kernel_ptr[rb0 + 7 * I + i] = -g012 * w7[o * I + i];

            int rb1 = (1 * O + o) * N * I;
            kernel_ptr[rb1 + 0 * I + i] = w1[o * I + i];
            kernel_ptr[rb1 + 1 * I + i] = w0[o * I + i];
            kernel_ptr[rb1 + 2 * I + i] = -g1 * w4[o * I + i];
            kernel_ptr[rb1 + 3 * I + i] = -g2 * w5[o * I + i];
            kernel_ptr[rb1 + 4 * I + i] = g1 * w2[o * I + i];
            kernel_ptr[rb1 + 5 * I + i] = g2 * w3[o * I + i];
            kernel_ptr[rb1 + 6 * I + i] = -g12 * w7[o * I + i];
            kernel_ptr[rb1 + 7 * I + i] = -g12 * w6[o * I + i];

            int rb2 = (2 * O + o) * N * I;
            kernel_ptr[rb2 + 0 * I + i] = w2[o * I + i];
            kernel_ptr[rb2 + 1 * I + i] = g0 * w4[o * I + i];
            kernel_ptr[rb2 + 2 * I + i] = w0[o * I + i];
            kernel_ptr[rb2 + 3 * I + i] = -g2 * w6[o * I + i];
            kernel_ptr[rb2 + 4 * I + i] = -g0 * w1[o * I + i];
            kernel_ptr[rb2 + 5 * I + i] = g02 * w7[o * I + i];
            kernel_ptr[rb2 + 6 * I + i] = g2 * w3[o * I + i];
            kernel_ptr[rb2 + 7 * I + i] = g02 * w5[o * I + i];

            int rb3 = (3 * O + o) * N * I;
            kernel_ptr[rb3 + 0 * I + i] = w3[o * I + i];
            kernel_ptr[rb3 + 1 * I + i] = g0 * w5[o * I + i];
            kernel_ptr[rb3 + 2 * I + i] = g1 * w6[o * I + i];
            kernel_ptr[rb3 + 3 * I + i] = w0[o * I + i];
            kernel_ptr[rb3 + 4 * I + i] = -g01 * w7[o * I + i];
            kernel_ptr[rb3 + 5 * I + i] = -g0 * w1[o * I + i];
            kernel_ptr[rb3 + 6 * I + i] = -g1 * w2[o * I + i];
            kernel_ptr[rb3 + 7 * I + i] = -g01 * w4[o * I + i];

            int rb4 = (4 * O + o) * N * I;
            kernel_ptr[rb4 + 0 * I + i] = w4[o * I + i];
            kernel_ptr[rb4 + 1 * I + i] = w2[o * I + i];
            kernel_ptr[rb4 + 2 * I + i] = -w1[o * I + i];
            kernel_ptr[rb4 + 3 * I + i] = g2 * w7[o * I + i];
            kernel_ptr[rb4 + 4 * I + i] = w0[o * I + i];
            kernel_ptr[rb4 + 5 * I + i] = -g2 * w6[o * I + i];
            kernel_ptr[rb4 + 6 * I + i] = g2 * w5[o * I + i];
            kernel_ptr[rb4 + 7 * I + i] = g2 * w3[o * I + i];

            int rb5 = (5 * O + o) * N * I;
            kernel_ptr[rb5 + 0 * I + i] = w5[o * I + i];
            kernel_ptr[rb5 + 1 * I + i] = w3[o * I + i];
            kernel_ptr[rb5 + 2 * I + i] = -g1 * w7[o * I + i];
            kernel_ptr[rb5 + 3 * I + i] = -w1[o * I + i];
            kernel_ptr[rb5 + 4 * I + i] = g1 * w6[o * I + i];
            kernel_ptr[rb5 + 5 * I + i] = w0[o * I + i];
            kernel_ptr[rb5 + 6 * I + i] = -g1 * w4[o * I + i];
            kernel_ptr[rb5 + 7 * I + i] = -g1 * w2[o * I + i];

            int rb6 = (6 * O + o) * N * I;
            kernel_ptr[rb6 + 0 * I + i] = w6[o * I + i];
            kernel_ptr[rb6 + 1 * I + i] = g0 * w7[o * I + i];
            kernel_ptr[rb6 + 2 * I + i] = w3[o * I + i];
            kernel_ptr[rb6 + 3 * I + i] = -w2[o * I + i];
            kernel_ptr[rb6 + 4 * I + i] = -g0 * w5[o * I + i];
            kernel_ptr[rb6 + 5 * I + i] = g0 * w4[o * I + i];
            kernel_ptr[rb6 + 6 * I + i] = w0[o * I + i];
            kernel_ptr[rb6 + 7 * I + i] = g0 * w1[o * I + i];

            int rb7 = (7 * O + o) * N * I;
            kernel_ptr[rb7 + 0 * I + i] = w7[o * I + i];
            kernel_ptr[rb7 + 1 * I + i] = w6[o * I + i];
            kernel_ptr[rb7 + 2 * I + i] = -w5[o * I + i];
            kernel_ptr[rb7 + 3 * I + i] = w4[o * I + i];
            kernel_ptr[rb7 + 4 * I + i] = w3[o * I + i];
            kernel_ptr[rb7 + 5 * I + i] = -w2[o * I + i];
            kernel_ptr[rb7 + 6 * I + i] = w1[o * I + i];
            kernel_ptr[rb7 + 7 * I + i] = w0[o * I + i];
        }
    }

    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            for (int o = 0; o < O; o++) {
                float accumulator = 0.0f;
                for (int j = 0; j < N * I; j++) {
                    float k = kernel_ptr[(n * O + o) * N * I + j];
                    float x = x_ptr[b * N * I + (j % I) * N + (j / I)];
                    accumulator += k * x;
                }
                if (bias_ptr != nullptr) {
                    accumulator += bias_ptr[n * O + o];
                }
                out_ptr[b * N * O + N * o + n] = accumulator;
            }
        }
    }
}

void _clifford_linear_3d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_3d_forward_first_optmization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                  kernel_ptr, out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_3d_forward = {
    {"baseline", _clifford_linear_3d_forward_baseline},
    {"first_optimization", _clifford_linear_3d_forward_first_optmization},
};
