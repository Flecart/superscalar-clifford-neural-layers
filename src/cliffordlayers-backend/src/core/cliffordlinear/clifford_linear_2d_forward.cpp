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

    float g0 = g_ptr[0];
    float g1 = g_ptr[1];

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            kernel_ptr[(0 * O + o) * N * I + 0 * I + i] = w_ptr[0 * O * I + o * I + i];
            kernel_ptr[(0 * O + o) * N * I + 1 * I + i] = g0 * w_ptr[1 * O * I + o * I + i];
            kernel_ptr[(0 * O + o) * N * I + 2 * I + i] = g1 * w_ptr[2 * O * I + o * I + i];
            kernel_ptr[(0 * O + o) * N * I + 3 * I + i] = -g0 * g1 * w_ptr[3 * O * I + o * I + i];

            kernel_ptr[(1 * O + o) * N * I + 0 * I + i] = w_ptr[1 * O * I + o * I + i];
            kernel_ptr[(1 * O + o) * N * I + 1 * I + i] = w_ptr[0 * O * I + o * I + i];
            kernel_ptr[(1 * O + o) * N * I + 2 * I + i] = -g1 * w_ptr[3 * O * I + o * I + i];
            kernel_ptr[(1 * O + o) * N * I + 3 * I + i] = g1 * w_ptr[2 * O * I + o * I + i];

            kernel_ptr[(2 * O + o) * N * I + 0 * I + i] = w_ptr[2 * O * I + o * I + i];
            kernel_ptr[(2 * O + o) * N * I + 1 * I + i] = g0 * w_ptr[3 * O * I + o * I + i];
            kernel_ptr[(2 * O + o) * N * I + 2 * I + i] = w_ptr[0 * O * I + o * I + i];
            kernel_ptr[(2 * O + o) * N * I + 3 * I + i] = -g0 * w_ptr[1 * O * I + o * I + i];

            kernel_ptr[(3 * O + o) * N * I + 0 * I + i] = w_ptr[3 * O * I + o * I + i];
            kernel_ptr[(3 * O + o) * N * I + 1 * I + i] = w_ptr[2 * O * I + o * I + i];
            kernel_ptr[(3 * O + o) * N * I + 2 * I + i] = -w_ptr[1 * O * I + o * I + i];
            kernel_ptr[(3 * O + o) * N * I + 3 * I + i] = w_ptr[0 * O * I + o * I + i];
        }
    }
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < O; o++) {
            float accumu0 = 0.0f;
            float accumu1 = 0.0f;
            float accumu2 = 0.0f;
            float accumu3 = 0.0f;

            float accumu4 = 0.0f;
            float accumu5 = 0.0f;
            float accumu6 = 0.0f;
            float accumu7 = 0.0f;

            float accumu8 = 0.0f;
            float accumu9 = 0.0f;
            float accumu10 = 0.0f;
            float accumu11 = 0.0f;

            float accumu12 = 0.0f;
            float accumu13 = 0.0f;
            float accumu14 = 0.0f;
            float accumu15 = 0.0f;
            for (int i = 0; i < I; i++) {
                // unroll N
                float k0 = kernel_ptr[(0 * O + o) * N * I + 0 * I + i];
                float k1 = kernel_ptr[(0 * O + o) * N * I + 1 * I + i];
                float k2 = kernel_ptr[(0 * O + o) * N * I + 2 * I + i];
                float k3 = kernel_ptr[(0 * O + o) * N * I + 3 * I + i];

                float k4 = kernel_ptr[(1 * O + o) * N * I + 0 * I + i];
                float k5 = kernel_ptr[(1 * O + o) * N * I + 1 * I + i];
                float k6 = kernel_ptr[(1 * O + o) * N * I + 2 * I + i];
                float k7 = kernel_ptr[(1 * O + o) * N * I + 3 * I + i];

                float k8 = kernel_ptr[(2 * O + o) * N * I + 0 * I + i];
                float k9 = kernel_ptr[(2 * O + o) * N * I + 1 * I + i];
                float k10 = kernel_ptr[(2 * O + o) * N * I + 2 * I + i];
                float k11 = kernel_ptr[(2 * O + o) * N * I + 3 * I + i];

                float k12 = kernel_ptr[(3 * O + o) * N * I + 0 * I + i];
                float k13 = kernel_ptr[(3 * O + o) * N * I + 1 * I + i];
                float k14 = kernel_ptr[(3 * O + o) * N * I + 2 * I + i];
                float k15 = kernel_ptr[(3 * O + o) * N * I + 3 * I + i];

                float x0 = x_ptr[b * N * I + i * N + 0];
                float x1 = x_ptr[b * N * I + i * N + 1];
                float x2 = x_ptr[b * N * I + i * N + 2];
                float x3 = x_ptr[b * N * I + i * N + 3];

                accumu0 += k0 * x0;
                accumu1 += k1 * x1;
                accumu2 += k2 * x2;
                accumu3 += k3 * x3;

                accumu4 += k4 * x0;
                accumu5 += k5 * x1;
                accumu6 += k6 * x2;
                accumu7 += k7 * x3;

                accumu8 += k8 * x0;
                accumu9 += k9 * x1;
                accumu10 += k10 * x2;
                accumu11 += k11 * x3;

                accumu12 += k12 * x0;
                accumu13 += k13 * x1;
                accumu14 += k14 * x2;
                accumu15 += k15 * x3;
            }
            float accumulator0 = accumu0 + accumu1 + accumu2 + accumu3;
            float accumulator1 = accumu4 + accumu5 + accumu6 + accumu7;
            float accumulator2 = accumu8 + accumu9 + accumu10 + accumu11;
            float accumulator3 = accumu12 + accumu13 + accumu14 + accumu15;
            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
                accumulator2 += bias_ptr[2 * O + o];
                accumulator3 += bias_ptr[3 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
            out_ptr[b * N * O + N * o + 2] = accumulator2;
            out_ptr[b * N * O + N * o + 3] = accumulator3;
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
