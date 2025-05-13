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
        // int rb0 = (0 * O + o) * N * I;
        // int rb1 = (1 * O + o) * N * I;
        // int rb2 = (2 * O + o) * N * I;
        // int rb3 = (3 * O + o) * N * I;

        for (int i = 0; i < I; ++i) {
            kernel_ptr[(0 * O + o) * N * I + 0 * I + i] = w0[o * I + i];
            kernel_ptr[(0 * O + o) * N * I + 1 * I + i] = g0 * w1[o * I + i];
            kernel_ptr[(0 * O + o) * N * I + 2 * I + i] = g1 * w2[o * I + i];
            kernel_ptr[(0 * O + o) * N * I + 3 * I + i] = -g0 * g1 * w3[o * I + i];

            kernel_ptr[(1 * O + o) * N * I + 0 * I + i] = w1[o * I + i];
            kernel_ptr[(1 * O + o) * N * I + 1 * I + i] = w0[o * I + i];
            kernel_ptr[(1 * O + o) * N * I + 2 * I + i] = -g1 * w3[o * I + i];
            kernel_ptr[(1 * O + o) * N * I + 3 * I + i] = g1 * w2[o * I + i];

            kernel_ptr[(2 * O + o) * N * I + 0 * I + i] = w2[o * I + i];
            kernel_ptr[(2 * O + o) * N * I + 1 * I + i] = g0 * w3[o * I + i];
            kernel_ptr[(2 * O + o) * N * I + 2 * I + i] = w0[o * I + i];
            kernel_ptr[(2 * O + o) * N * I + 3 * I + i] = -g0 * w1[o * I + i];

            kernel_ptr[(3 * O + o) * N * I + 0 * I + i] = w3[o * I + i];
            kernel_ptr[(3 * O + o) * N * I + 1 * I + i] = w2[o * I + i];
            kernel_ptr[(3 * O + o) * N * I + 2 * I + i] = -w1[o * I + i];
            kernel_ptr[(3 * O + o) * N * I + 3 * I + i] = w0[o * I + i];
        }
    }
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            for (int o = 0; o < O; o++) {
                float accumu0 = 0.0f;
                float accumu1 = 0.0f;
                float accumu2 = 0.0f;
                float accumu3 = 0.0f;
                for (int i = 0; i < I; i++) {
                    // unroll N
                    float k0 = kernel_ptr[(n * O + o) * N * I + 0 * I + i];
                    float k1 = kernel_ptr[(n * O + o) * N * I + 1 * I + i];
                    float k2 = kernel_ptr[(n * O + o) * N * I + 2 * I + i];
                    float k3 = kernel_ptr[(n * O + o) * N * I + 3 * I + i];

                    float x0 = x_ptr[b * N * I + i * N + 0];
                    float x1 = x_ptr[b * N * I + i * N + 1];
                    float x2 = x_ptr[b * N * I + i * N + 2];
                    float x3 = x_ptr[b * N * I + i * N + 3];

                    accumu0 += k0 * x0;
                    accumu1 += k1 * x1;
                    accumu2 += k2 * x2;
                    accumu3 += k3 * x3;
                }
                float accumulator = accumu0 + accumu1 + accumu2 + accumu3;
                if (bias_ptr != nullptr) {
                    accumulator += bias_ptr[n * O + o];
                }
                out_ptr[b * N * O + N * o + n] = accumulator;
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
