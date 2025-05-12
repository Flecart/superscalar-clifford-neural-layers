#include "cliffordkernels.h"
#include "cliffordlinear.h"

void _clifford_linear_1d_forward_baseline(const int B, const int I, const int N /* = 2*/,
                                          const int O, const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_1d_first_optimization(const int B, const int I, const int N, const int O,
                                            const float *x_ptr, const float *w_ptr,
                                            const float *g_ptr, const float *bias_ptr,
                                            float *kernel_ptr, float *out_ptr) {
    // const int N = 2; always

    float g0 = g_ptr[0];
    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            kernel_ptr[N * I * (0 * O + o) + (0 * I + i)] = w_ptr[0 * O * I + o * I + i];
            kernel_ptr[N * I * (1 * O + o) + (0 * I + i)] = w_ptr[1 * O * I + o * I + i];

            kernel_ptr[N * I * (0 * O + o) + (1 * I + i)] = g0 * w_ptr[1 * O * I + o * I + i];
            kernel_ptr[N * I * (1 * O + o) + (1 * I + i)] = w_ptr[0 * O * I + o * I + i];
        }
    }

    // F.linear
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            for (int o = 0; o < O; o++) {
                float accum0 = 0.0f;
                float accum1 = 0.0f;
                for (int i = 0; i < I; i++) {
                    // one strided access
                    float k0 = kernel_ptr[N * I * (n * O + o) + 0 * I + i];
                    float k1 = kernel_ptr[N * I * (n * O + o) + 1 * I + i];

                    // two strided access but actually is not strided, N=2
                    float x0 = x_ptr[N * I * b + i * N + 0];
                    float x1 = x_ptr[N * I * b + i * N + 1];
                    accum0 += k0 * x0;
                    accum1 += k1 * x1;
                }
                float accumulator = accum0 + accum1;

                if (bias_ptr != nullptr) {
                    accumulator += bias_ptr[n * O + o];
                }
                out_ptr[b * N * O + N * o + n] = accumulator;
            }
        }
    }
}

void _clifford_linear_1d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_1d_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr,
                                           out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_1d_forward = {
    {"baseline", _clifford_linear_1d_forward_baseline},
    {"first_optimization", _clifford_linear_1d_first_optimization},
};
