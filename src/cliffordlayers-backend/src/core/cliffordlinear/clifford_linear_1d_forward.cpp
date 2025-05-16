#include "cliffordkernels.h"
#include "cliffordlinear.h"

void _clifford_linear_1d_forward_baseline(const int B, const int I, const int N /* = 2*/,
                                          const int O, const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_1d_forward_first_optimization(const int B, const int I, const int N,
                                                    const int O, const float *x_ptr,
                                                    const float *w_ptr, const float *g_ptr,
                                                    const float *bias_ptr, float *kernel_ptr,
                                                    float *out_ptr) {
    // const int N = 2; always
    float g0 = g_ptr[0];
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
}

void _clifford_linear_1d_forward_unrolling_2b(const int B, const int I, const int N, const int O,
                                              const float *x_ptr, const float *w_ptr,
                                              const float *g_ptr, const float *bias_ptr,
                                              float *kernel_ptr, float *out_ptr) {
    // const int N = 2; always
    float g0 = g_ptr[0];
    int b = 0;
    for (; b < B - 1; b += 2) {
        for (int o = 0; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            float accum4 = 0.0f;
            float accum5 = 0.0f;
            float accum6 = 0.0f;
            float accum7 = 0.0f;
            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                float x01 = x_ptr[N * I * (b + 1) + i * N + 0];
                float x11 = x_ptr[N * I * (b + 1) + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum4 += k0 * x01;
                accum5 += k1 * x11;

                accum2 += k1 * x0;
                accum3 += k0 * x1;

                accum6 += k1 * x01;
                accum7 += k0 * x11;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;
            float accumulator2 = accum4 + accum5 * g0;
            float accumulator3 = accum6 + accum7;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
                accumulator2 += bias_ptr[0 * O + o];
                accumulator3 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
            out_ptr[(b + 1) * N * O + N * o + 0] = accumulator2;
            out_ptr[(b + 1) * N * O + N * o + 1] = accumulator3;
        }
    }
    for (; b < B; b++) {
        for (int o = 0; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;
            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
}

void _clifford_linear_1d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_1d_forward_unrolling_2b(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr,
                                             out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_1d_forward = {
    {"baseline", _clifford_linear_1d_forward_baseline},
    {"first_optimization", _clifford_linear_1d_forward_first_optimization},
    {"unrolling_2b", _clifford_linear_1d_forward_unrolling_2b},
};
