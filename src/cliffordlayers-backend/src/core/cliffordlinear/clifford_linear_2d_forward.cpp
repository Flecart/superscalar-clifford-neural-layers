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
    float g01 = g0 * g1;

    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;

    for (int b = 0; b < B; b++) {
        float *out = out_ptr + b * N * O;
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

            const float *x = x_ptr + b * N * I;
            for (int i = 0; i < I; i++) {
                float k0 = w0[o * I + i];
                float k4 = w1[o * I + i];
                float k8 = w2[o * I + i];
                float k12 = w3[o * I + i];

                float x0 = x[i * N + 0];
                float x1 = x[i * N + 1];
                float x2 = x[i * N + 2];
                float x3 = x[i * N + 3];

                accumu0 += k0 * x0;
                accumu1 += k4 * x1;
                accumu2 += k8 * x2;
                accumu3 += k12 * x3;

                accumu4 += k4 * x0;
                accumu5 += k0 * x1;
                accumu6 += k12 * x2;
                accumu7 += k8 * x3;

                accumu8 += k8 * x0;
                accumu9 += k12 * x1;
                accumu10 += k0 * x2;
                accumu11 += k4 * x3;

                accumu12 += k12 * x0;
                accumu13 += k8 * x1;
                accumu14 += k4 * x2;
                accumu15 += k0 * x3;
            }
            float accumulator0 = accumu0 + accumu1 * g0 + accumu2 * g1 - accumu3 * g01;
            float accumulator1 = accumu4 + accumu5 - accumu6 * g1 + accumu7 * g1;
            float accumulator2 = accumu8 + accumu9 * g0 + accumu10 - accumu11 * g0;
            float accumulator3 = accumu12 + accumu13 - accumu14 + accumu15;
            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
                accumulator2 += bias_ptr[2 * O + o];
                accumulator3 += bias_ptr[3 * O + o];
            }
            out[N * o + 0] = accumulator0;
            out[N * o + 1] = accumulator1;
            out[N * o + 2] = accumulator2;
            out[N * o + 3] = accumulator3;
        }
    }
}

void _clifford_linear_2d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_2d_forward_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_2d_forward = {
    {"baseline", _clifford_linear_2d_forward_baseline},
    {"first_optimization", _clifford_linear_2d_forward_first_optimization}};
