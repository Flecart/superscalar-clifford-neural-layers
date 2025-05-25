#include "cliffordkernels.h"
#include "cliffordlinear.h"

#ifdef __x86_64__
#include <immintrin.h>
#endif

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

void _clifford_linear_2d_forward_2b(const int B, const int I, const int N, const int O,
                                    const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    // const int N = 4; n_blades
    int b = 0;
    float g0 = g_ptr[0];
    float g1 = g_ptr[1];
    float g01 = g0 * g1;
    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;
    for (; b < B - 1; b += 2) {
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

            float accumu0_1 = 0.0f;
            float accumu1_1 = 0.0f;
            float accumu2_1 = 0.0f;
            float accumu3_1 = 0.0f;

            float accumu4_1 = 0.0f;
            float accumu5_1 = 0.0f;
            float accumu6_1 = 0.0f;
            float accumu7_1 = 0.0f;

            float accumu8_1 = 0.0f;
            float accumu9_1 = 0.0f;
            float accumu10_1 = 0.0f;
            float accumu11_1 = 0.0f;

            float accumu12_1 = 0.0f;
            float accumu13_1 = 0.0f;
            float accumu14_1 = 0.0f;
            float accumu15_1 = 0.0f;

            const float *x = x_ptr + b * N * I;
            const float *xx = x_ptr + (b + 1) * N * I;
            for (int i = 0; i < I; i++) {
                float k0 = w0[o * I + i];
                float k4 = w1[o * I + i];
                float k8 = w2[o * I + i];
                float k12 = w3[o * I + i];

                float x0 = x[i * N + 0];
                float x1 = x[i * N + 1];
                float x2 = x[i * N + 2];
                float x3 = x[i * N + 3];

                float x0_1 = xx[i * N + 0];
                float x1_1 = xx[i * N + 1];
                float x2_1 = xx[i * N + 2];
                float x3_1 = xx[i * N + 3];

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

                accumu0_1 += k0 * x0_1;
                accumu1_1 += k4 * x1_1;
                accumu2_1 += k8 * x2_1;
                accumu3_1 += k12 * x3_1;

                accumu4_1 += k4 * x0_1;
                accumu5_1 += k0 * x1_1;
                accumu6_1 += k12 * x2_1;
                accumu7_1 += k8 * x3_1;

                accumu8_1 += k8 * x0_1;
                accumu9_1 += k12 * x1_1;
                accumu10_1 += k0 * x2_1;
                accumu11_1 += k4 * x3_1;

                accumu12_1 += k12 * x0_1;
                accumu13_1 += k8 * x1_1;
                accumu14_1 += k4 * x2_1;
                accumu15_1 += k0 * x3_1;
            }

            float accumulator0 = accumu0 + accumu1 * g0 + accumu2 * g1 - accumu3 * g01;
            float accumulator1 = accumu4 + accumu5 - accumu6 * g1 + accumu7 * g1;
            float accumulator2 = accumu8 + accumu9 * g0 + accumu10 - accumu11 * g0;
            float accumulator3 = accumu12 + accumu13 - accumu14 + accumu15;

            float accumulator0_1 = accumu0_1 + accumu1_1 * g0 + accumu2_1 * g1 - accumu3_1 * g01;
            float accumulator1_1 = accumu4_1 + accumu5_1 - accumu6_1 * g1 + accumu7_1 * g1;
            float accumulator2_1 = accumu8_1 + accumu9_1 * g0 + accumu10_1 - accumu11_1 * g0;
            float accumulator3_1 = accumu12_1 + accumu13_1 - accumu14_1 + accumu15_1;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
                accumulator2 += bias_ptr[2 * O + o];
                accumulator3 += bias_ptr[3 * O + o];

                accumulator0_1 += bias_ptr[0 * O + o];
                accumulator1_1 += bias_ptr[1 * O + o];
                accumulator2_1 += bias_ptr[2 * O + o];
                accumulator3_1 += bias_ptr[3 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
            out_ptr[b * N * O + N * o + 2] = accumulator2;
            out_ptr[b * N * O + N * o + 3] = accumulator3;
            out_ptr[(b + 1) * N * O + N * o + 0] = accumulator0_1;
            out_ptr[(b + 1) * N * O + N * o + 1] = accumulator1_1;
            out_ptr[(b + 1) * N * O + N * o + 2] = accumulator2_1;
            out_ptr[(b + 1) * N * O + N * o + 3] = accumulator3_1;
        }
    }
    for (; b < B; b++) {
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

void _clifford_linear_2d_forward_vectorized(const int B, const int I, const int N, const int O,
                                            const float *x_ptr, const float *w_ptr,
                                            const float *g_ptr, const float *bias_ptr,
                                            float *kernel_ptr, float *out_ptr) {
    // const int N = 4; n_blades

#ifdef __x86_64__

    float g0 = g_ptr[0];
    float g1 = g_ptr[1];
    float g01 = g0 * g1;

    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;

    const __m256 zero = _mm256_setzero_ps();

    for (int b = 0; b < B; b++) {
        float *out = out_ptr + b * N * O;
        for (int o = 0; o < O; o++) {
            __m256 accumu0 = zero;
            __m256 accumu1 = zero;
            __m256 accumu2 = zero;
            __m256 accumu3 = zero;

            __m256 accumu4 = zero;
            __m256 accumu5 = zero;
            __m256 accumu6 = zero;
            __m256 accumu7 = zero;

            __m256 accumu8 = zero;
            __m256 accumu9 = zero;
            __m256 accumu10 = zero;
            __m256 accumu11 = zero;

            __m256 accumu12 = zero;
            __m256 accumu13 = zero;
            __m256 accumu14 = zero;
            __m256 accumu15 = zero;

            const float *x = x_ptr + b * N * I;
            int i = 0;
            for (; i < I - 7; i += 8) {
                __m256 k0 = _mm256_loadu_ps(w0 + o * I + i);
                __m256 k4 = _mm256_loadu_ps(w1 + o * I + i);
                __m256 k8 = _mm256_loadu_ps(w2 + o * I + i);
                __m256 k12 = _mm256_loadu_ps(w3 + o * I + i);

                __m256 x0_init =
                    _mm256_loadu_ps(x + i * N + 0);  // [a0, b0, c0, d0, a1, b1, c1, d1]
                __m256 x1_init =
                    _mm256_loadu_ps(x + i * N + 8);  // [a2, b2, c2, d2, a3, b3, c3, d3]
                __m256 x2_init =
                    _mm256_loadu_ps(x + i * N + 16);  // [a4, b4, c4, d4, a5, b5, c5, d5]
                __m256 x3_init =
                    _mm256_loadu_ps(x + i * N + 24);  // [a6, b6, c6, d6, a7, b7, c7, d7]

                __m256 tmp0, tmp1, tmp2, tmp3;

                tmp0 = _mm256_unpacklo_ps(x0_init, x1_init);  // [a0,a2,b0,b2 | a1,a3,b1,b3]
                tmp1 = _mm256_unpackhi_ps(x0_init, x1_init);  // [c0,c2,d0,d2 | c1,c3,d1,d3]
                tmp2 = _mm256_unpacklo_ps(x2_init, x3_init);  // [a4,a6,b4,b6 | a5,a7,b5,b7]
                tmp3 = _mm256_unpackhi_ps(x2_init, x3_init);  // [c4,c6,d4,d6 | c5,c7,d5,d7]

                __m256 m0, m1, m2, m3;

                m0 = _mm256_shuffle_ps(
                    tmp0, tmp2, _MM_SHUFFLE(1, 0, 1, 0));  // [a0, a2, a4, a6 | a1, a3, a5, a7]
                m1 = _mm256_shuffle_ps(
                    tmp0, tmp2, _MM_SHUFFLE(3, 2, 3, 2));  // [b0, b2, b4, b6 | b1, b3, b5, b7]
                m2 = _mm256_shuffle_ps(
                    tmp1, tmp3, _MM_SHUFFLE(1, 0, 1, 0));  // [c0, c2, c4, c6 | c1, c3, c5, c7]
                m3 = _mm256_shuffle_ps(
                    tmp1, tmp3, _MM_SHUFFLE(3, 2, 3, 2));  // [d0, d2, d4, d6 | d1, d3, d5, d7]
                // We need to reorder [e0,e2,e4,e6, e1,e3,e5,e7] to [e0,e1,e2,e3,e4,e5,e6,e7]
                // The indices for the source elements are (in memory order):
                // Target index: 0  1  2  3  4  5  6  7
                // Source index: 0  4  1  5  2  6  3  7
                __m256i p_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

                __m256 x0 = _mm256_permutevar8x32_ps(m0, p_idx);
                __m256 x1 = _mm256_permutevar8x32_ps(m1, p_idx);
                __m256 x2 = _mm256_permutevar8x32_ps(m2, p_idx);
                __m256 x3 = _mm256_permutevar8x32_ps(m3, p_idx);

                accumu0 = _mm256_fmadd_ps(k0, x0, accumu0);
                accumu1 = _mm256_fmadd_ps(k4, x1, accumu1);
                accumu2 = _mm256_fmadd_ps(k8, x2, accumu2);
                accumu3 = _mm256_fmadd_ps(k12, x3, accumu3);

                accumu4 = _mm256_fmadd_ps(k4, x0, accumu4);
                accumu5 = _mm256_fmadd_ps(k0, x1, accumu5);
                accumu6 = _mm256_fmadd_ps(k12, x2, accumu6);
                accumu7 = _mm256_fmadd_ps(k8, x3, accumu7);

                accumu8 = _mm256_fmadd_ps(k8, x0, accumu8);
                accumu9 = _mm256_fmadd_ps(k12, x1, accumu9);
                accumu10 = _mm256_fmadd_ps(k0, x2, accumu10);
                accumu11 = _mm256_fmadd_ps(k4, x3, accumu11);

                accumu12 = _mm256_fmadd_ps(k12, x0, accumu12);
                accumu13 = _mm256_fmadd_ps(k8, x1, accumu13);
                accumu14 = _mm256_fmadd_ps(k4, x2, accumu14);
                accumu15 = _mm256_fmadd_ps(k0, x3, accumu15);
            }

            accumu0 = _mm256_hadd_ps(accumu0, accumu0);
            accumu0 = _mm256_hadd_ps(accumu0, accumu0);
            accumu1 = _mm256_hadd_ps(accumu1, accumu1);
            accumu1 = _mm256_hadd_ps(accumu1, accumu1);
            accumu2 = _mm256_hadd_ps(accumu2, accumu2);
            accumu2 = _mm256_hadd_ps(accumu2, accumu2);
            accumu3 = _mm256_hadd_ps(accumu3, accumu3);
            accumu3 = _mm256_hadd_ps(accumu3, accumu3);
            accumu4 = _mm256_hadd_ps(accumu4, accumu4);
            accumu4 = _mm256_hadd_ps(accumu4, accumu4);
            accumu5 = _mm256_hadd_ps(accumu5, accumu5);
            accumu5 = _mm256_hadd_ps(accumu5, accumu5);
            accumu6 = _mm256_hadd_ps(accumu6, accumu6);
            accumu6 = _mm256_hadd_ps(accumu6, accumu6);
            accumu7 = _mm256_hadd_ps(accumu7, accumu7);
            accumu7 = _mm256_hadd_ps(accumu7, accumu7);
            accumu8 = _mm256_hadd_ps(accumu8, accumu8);
            accumu8 = _mm256_hadd_ps(accumu8, accumu8);
            accumu9 = _mm256_hadd_ps(accumu9, accumu9);
            accumu9 = _mm256_hadd_ps(accumu9, accumu9);
            accumu10 = _mm256_hadd_ps(accumu10, accumu10);
            accumu10 = _mm256_hadd_ps(accumu10, accumu10);
            accumu11 = _mm256_hadd_ps(accumu11, accumu11);
            accumu11 = _mm256_hadd_ps(accumu11, accumu11);
            accumu12 = _mm256_hadd_ps(accumu12, accumu12);
            accumu12 = _mm256_hadd_ps(accumu12, accumu12);
            accumu13 = _mm256_hadd_ps(accumu13, accumu13);
            accumu13 = _mm256_hadd_ps(accumu13, accumu13);
            accumu14 = _mm256_hadd_ps(accumu14, accumu14);
            accumu14 = _mm256_hadd_ps(accumu14, accumu14);
            accumu15 = _mm256_hadd_ps(accumu15, accumu15);
            accumu15 = _mm256_hadd_ps(accumu15, accumu15);

            float accumu0_f = accumu0[0] + accumu0[4];
            float accumu1_f = accumu1[0] + accumu1[4];
            float accumu2_f = accumu2[0] + accumu2[4];
            float accumu3_f = accumu3[0] + accumu3[4];
            float accumu4_f = accumu4[0] + accumu4[4];
            float accumu5_f = accumu5[0] + accumu5[4];
            float accumu6_f = accumu6[0] + accumu6[4];
            float accumu7_f = accumu7[0] + accumu7[4];
            float accumu8_f = accumu8[0] + accumu8[4];
            float accumu9_f = accumu9[0] + accumu9[4];
            float accumu10_f = accumu10[0] + accumu10[4];
            float accumu11_f = accumu11[0] + accumu11[4];
            float accumu12_f = accumu12[0] + accumu12[4];
            float accumu13_f = accumu13[0] + accumu13[4];
            float accumu14_f = accumu14[0] + accumu14[4];
            float accumu15_f = accumu15[0] + accumu15[4];

            for (; i < I; i++) {
                float k0 = w0[o * I + i];
                float k4 = w1[o * I + i];
                float k8 = w2[o * I + i];
                float k12 = w3[o * I + i];

                float x0 = x[i * N + 0];
                float x1 = x[i * N + 1];
                float x2 = x[i * N + 2];
                float x3 = x[i * N + 3];

                accumu0_f += k0 * x0;
                accumu1_f += k4 * x1;
                accumu2_f += k8 * x2;
                accumu3_f += k12 * x3;

                accumu4_f += k4 * x0;
                accumu5_f += k0 * x1;
                accumu6_f += k12 * x2;
                accumu7_f += k8 * x3;

                accumu8_f += k8 * x0;
                accumu9_f += k12 * x1;
                accumu10_f += k0 * x2;
                accumu11_f += k4 * x3;

                accumu12_f += k12 * x0;
                accumu13_f += k8 * x1;
                accumu14_f += k4 * x2;
                accumu15_f += k0 * x3;
            }

            float accumulator0 = accumu0_f + accumu1_f * g0 + accumu2_f * g1 - accumu3_f * g01;
            float accumulator1 = accumu4_f + accumu5_f - accumu6_f * g1 + accumu7_f * g1;
            float accumulator2 = accumu8_f + accumu9_f * g0 + accumu10_f - accumu11_f * g0;
            float accumulator3 = accumu12_f + accumu13_f - accumu14_f + accumu15_f;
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
#else
    _clifford_linear_2d_forward_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
#endif
}

void _clifford_linear_2d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_2d_forward_vectorized(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr,
                                           out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_2d_forward = {
    {"baseline", _clifford_linear_2d_forward_baseline},
    {"first_optimization", _clifford_linear_2d_forward_first_optimization},
    {"unrolling_2b", _clifford_linear_2d_forward_2b},
    {"vectorized", _clifford_linear_2d_forward_vectorized},
};
