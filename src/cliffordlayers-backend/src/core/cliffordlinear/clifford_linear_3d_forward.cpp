#include "cliffordkernels.h"
#include "cliffordlinear.h"

#ifdef __x86_64__
#include <immintrin.h>
#endif

void _clifford_linear_3d_forward_baseline(const int B, const int I, const int N /* = 8*/,
                                          const int O, const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    _get_3d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_3d_forward_first_optimization(const int B, const int I, const int N,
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

    const float *b0 = bias_ptr + 0 * O;
    const float *b1 = bias_ptr + 1 * O;
    const float *b2 = bias_ptr + 2 * O;
    const float *b3 = bias_ptr + 3 * O;
    const float *b4 = bias_ptr + 4 * O;
    const float *b5 = bias_ptr + 5 * O;
    const float *b6 = bias_ptr + 6 * O;
    const float *b7 = bias_ptr + 7 * O;

    float g0 = g_ptr[0], g1 = g_ptr[1], g2 = g_ptr[2];
    float g01 = g0 * g1, g02 = g0 * g2, g12 = g1 * g2, g012 = g0 * g1 * g2;

    for (int b = 0; b < B; b++) {
        float *out = out_ptr + b * N * O;
        for (int o = 0; o < O; o++) {
            float accumu00 = 0.0f, accumu01 = 0.0f;
            float accumu02 = 0.0f, accumu03 = 0.0f;
            float accumu04 = 0.0f, accumu05 = 0.0f;
            float accumu06 = 0.0f, accumu07 = 0.0f;

            float accumu10 = 0.0f, accumu11 = 0.0f;
            float accumu12 = 0.0f, accumu13 = 0.0f;
            float accumu14 = 0.0f, accumu15 = 0.0f;
            float accumu16 = 0.0f, accumu17 = 0.0f;

            float accumu20 = 0.0f, accumu21 = 0.0f;
            float accumu22 = 0.0f, accumu23 = 0.0f;
            float accumu24 = 0.0f, accumu25 = 0.0f;
            float accumu26 = 0.0f, accumu27 = 0.0f;

            float accumu30 = 0.0f, accumu31 = 0.0f;
            float accumu32 = 0.0f, accumu33 = 0.0f;
            float accumu34 = 0.0f, accumu35 = 0.0f;
            float accumu36 = 0.0f, accumu37 = 0.0f;

            float accumu40 = 0.0f, accumu41 = 0.0f;
            float accumu42 = 0.0f, accumu43 = 0.0f;
            float accumu44 = 0.0f, accumu45 = 0.0f;
            float accumu46 = 0.0f, accumu47 = 0.0f;

            float accumu50 = 0.0f, accumu51 = 0.0f;
            float accumu52 = 0.0f, accumu53 = 0.0f;
            float accumu54 = 0.0f, accumu55 = 0.0f;
            float accumu56 = 0.0f, accumu57 = 0.0f;

            float accumu60 = 0.0f, accumu61 = 0.0f;
            float accumu62 = 0.0f, accumu63 = 0.0f;
            float accumu64 = 0.0f, accumu65 = 0.0f;
            float accumu66 = 0.0f, accumu67 = 0.0f;

            float accumu70 = 0.0f, accumu71 = 0.0f;
            float accumu72 = 0.0f, accumu73 = 0.0f;
            float accumu74 = 0.0f, accumu75 = 0.0f;
            float accumu76 = 0.0f, accumu77 = 0.0f;

            const float *x = x_ptr + b * N * I;

            for (int i = 0; i < I; i++) {
                float k00 = w0[o * I + i];
                float k10 = w1[o * I + i];
                float k20 = w2[o * I + i];
                float k30 = w3[o * I + i];
                float k40 = w4[o * I + i];
                float k50 = w5[o * I + i];
                float k60 = w6[o * I + i];
                float k70 = w7[o * I + i];

                float x0 = x[i * N + 0];
                float x1 = x[i * N + 1];
                float x2 = x[i * N + 2];
                float x3 = x[i * N + 3];
                float x4 = x[i * N + 4];
                float x5 = x[i * N + 5];
                float x6 = x[i * N + 6];
                float x7 = x[i * N + 7];

                accumu00 += k00 * x0;
                accumu01 += k10 * x1;
                accumu02 += k20 * x2;
                accumu03 += k30 * x3;
                accumu04 -= k40 * x4;
                accumu05 -= k50 * x5;
                accumu06 -= k60 * x6;
                accumu07 -= k70 * x7;

                accumu10 += k10 * x0;
                accumu11 += k00 * x1;
                accumu12 -= k40 * x2;
                accumu13 -= k50 * x3;
                accumu14 += k20 * x4;
                accumu15 += k30 * x5;
                accumu16 -= k70 * x6;
                accumu17 -= k60 * x7;

                accumu20 += k20 * x0;
                accumu21 += k40 * x1;
                accumu22 += k00 * x2;
                accumu23 -= k60 * x3;
                accumu24 -= k10 * x4;
                accumu25 += k70 * x5;
                accumu26 += k30 * x6;
                accumu27 += k50 * x7;

                accumu30 += k30 * x0;
                accumu31 += k50 * x1;
                accumu32 += k60 * x2;
                accumu33 += k00 * x3;
                accumu34 -= k70 * x4;
                accumu35 -= k10 * x5;
                accumu36 -= k20 * x6;
                accumu37 -= k40 * x7;

                accumu40 += k40 * x0;
                accumu41 += k20 * x1;
                accumu42 -= k10 * x2;
                accumu43 += k70 * x3;
                accumu44 += k00 * x4;
                accumu45 -= k60 * x5;
                accumu46 += k50 * x6;
                accumu47 += k30 * x7;

                accumu50 += k50 * x0;
                accumu51 += k30 * x1;
                accumu52 -= k70 * x2;
                accumu53 -= k10 * x3;
                accumu54 += k60 * x4;
                accumu55 += k00 * x5;
                accumu56 -= k40 * x6;
                accumu57 -= k20 * x7;

                accumu60 += k60 * x0;
                accumu61 += k70 * x1;
                accumu62 += k30 * x2;
                accumu63 -= k20 * x3;
                accumu64 -= k50 * x4;
                accumu65 += k40 * x5;
                accumu66 += k00 * x6;
                accumu67 += k10 * x7;

                accumu70 += k70 * x0;
                accumu71 += k60 * x1;
                accumu72 -= k50 * x2;
                accumu73 += k40 * x3;
                accumu74 += k30 * x4;
                accumu75 -= k20 * x5;
                accumu76 += k10 * x6;
                accumu77 += k00 * x7;
            }
            accumu00 += g0 * accumu01;
            accumu03 += g0 * accumu05;
            accumu02 += g0 * accumu04;
            accumu06 += g0 * accumu07;
            float accumulator0 = accumu00 + g2 * accumu03 + g1 * accumu02 + g12 * accumu06;

            accumu10 += g2 * accumu13;
            accumu11 += g2 * accumu15;
            accumu12 += accumu14;
            accumu16 += accumu17;
            float accumulator1 = accumu10 + g1 * accumu12 + accumu11 + g12 * accumu16;

            accumu20 += g0 * accumu24;
            accumu22 += g0 * accumu21;
            accumu25 += accumu27;
            accumu26 += accumu23;
            float accumulator2 = accumu20 + accumu22 + g02 * accumu25 + g2 * accumu26;

            accumu30 += g0 * accumu31;
            accumu32 += accumu36;
            accumu34 += accumu37;
            accumu33 += g0 * accumu35;
            float accumulator3 = accumu30 + g1 * accumu32 + g01 * accumu34 + accumu33;

            accumu40 += accumu41;
            accumu42 += accumu44;
            accumu43 += accumu45;
            accumu46 += accumu47;
            float accumulator4 = accumu40 + accumu42 + g2 * accumu43 + g2 * accumu46;

            accumu50 += accumu51;
            accumu52 += accumu54;
            accumu53 += accumu55;
            accumu56 += accumu57;
            float accumulator5 = accumu50 + g1 * accumu52 + accumu53 + g1 * accumu56;

            accumu60 += accumu66;
            accumu62 += accumu63;
            accumu64 += accumu65;
            accumu61 += accumu67;
            float accumulator6 = accumu60 + accumu62 + g0 * accumu64 + g0 * accumu61;

            accumu70 += accumu71;
            accumu72 += accumu73;
            accumu74 += accumu75;
            accumu76 += accumu77;
            float accumulator7 = accumu70 + accumu72 + accumu74 + accumu76;

            if (bias_ptr != nullptr) {
                accumulator0 += b0[o];
                accumulator1 += b1[o];
                accumulator2 += b2[o];
                accumulator3 += b3[o];
                accumulator4 += b4[o];
                accumulator5 += b5[o];
                accumulator6 += b6[o];
                accumulator7 += b7[o];
            }
            out[N * o + 0] = accumulator0;
            out[N * o + 1] = accumulator1;
            out[N * o + 2] = accumulator2;
            out[N * o + 3] = accumulator3;
            out[N * o + 4] = accumulator4;
            out[N * o + 5] = accumulator5;
            out[N * o + 6] = accumulator6;
            out[N * o + 7] = accumulator7;
        }
    }
}

void _clifford_linear_3d_forward_vectorized(const int B, const int I, const int N, const int O,
                                            const float *x_ptr, const float *w_ptr,
                                            const float *g_ptr, const float *bias_ptr,
                                            float *kernel_ptr, float *out_ptr) {
    // const int N = 8; always
#ifdef __x86_64__

    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;
    const float *w4 = w_ptr + 4 * O * I;
    const float *w5 = w_ptr + 5 * O * I;
    const float *w6 = w_ptr + 6 * O * I;
    const float *w7 = w_ptr + 7 * O * I;

    const float *b0 = bias_ptr + 0 * O;
    const float *b1 = bias_ptr + 1 * O;
    const float *b2 = bias_ptr + 2 * O;
    const float *b3 = bias_ptr + 3 * O;
    const float *b4 = bias_ptr + 4 * O;
    const float *b5 = bias_ptr + 5 * O;
    const float *b6 = bias_ptr + 6 * O;
    const float *b7 = bias_ptr + 7 * O;

    float g0 = g_ptr[0], g1 = g_ptr[1], g2 = g_ptr[2];
    float g01 = g0 * g1, g02 = g0 * g2, g12 = g1 * g2, g012 = g0 * g1 * g2;

    const __m256 zero = _mm256_setzero_ps();
    __m256 g0v = _mm256_set1_ps(g0);
    __m256 g1v = _mm256_set1_ps(g1);
    __m256 g2v = _mm256_set1_ps(g2);
    __m256 g01v = _mm256_set1_ps(g01);
    __m256 g02v = _mm256_set1_ps(g02);
    __m256 g12v = _mm256_mul_ps(g1v, g2v);
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < B; b++) {
        float *out = out_ptr + b * N * O;
        for (int o = 0; o < O; o++) {
            __m256 accumu00 = zero, accumu01 = zero;
            __m256 accumu02 = zero, accumu03 = zero;
            __m256 accumu04 = zero, accumu05 = zero;
            __m256 accumu06 = zero, accumu07 = zero;

            __m256 accumu10 = zero, accumu11 = zero;
            __m256 accumu12 = zero, accumu13 = zero;
            __m256 accumu14 = zero, accumu15 = zero;
            __m256 accumu16 = zero, accumu17 = zero;

            __m256 accumu20 = zero, accumu21 = zero;
            __m256 accumu22 = zero, accumu23 = zero;
            __m256 accumu24 = zero, accumu25 = zero;
            __m256 accumu26 = zero, accumu27 = zero;

            __m256 accumu30 = zero, accumu31 = zero;
            __m256 accumu32 = zero, accumu33 = zero;
            __m256 accumu34 = zero, accumu35 = zero;
            __m256 accumu36 = zero, accumu37 = zero;

            __m256 accumu40 = zero, accumu41 = zero;
            __m256 accumu42 = zero, accumu43 = zero;
            __m256 accumu44 = zero, accumu45 = zero;
            __m256 accumu46 = zero, accumu47 = zero;

            __m256 accumu50 = zero, accumu51 = zero;
            __m256 accumu52 = zero, accumu53 = zero;
            __m256 accumu54 = zero, accumu55 = zero;
            __m256 accumu56 = zero, accumu57 = zero;

            __m256 accumu60 = zero, accumu61 = zero;
            __m256 accumu62 = zero, accumu63 = zero;
            __m256 accumu64 = zero, accumu65 = zero;
            __m256 accumu66 = zero, accumu67 = zero;

            __m256 accumu70 = zero, accumu71 = zero;
            __m256 accumu72 = zero, accumu73 = zero;
            __m256 accumu74 = zero, accumu75 = zero;
            __m256 accumu76 = zero, accumu77 = zero;

            const float *x = x_ptr + b * N * I;

            int i = 0;
            for (; i < I - 7; i += 8) {
                __m256 k00 = _mm256_loadu_ps(w0 + o * I + i);
                __m256 k10 = _mm256_loadu_ps(w1 + o * I + i);
                __m256 k20 = _mm256_loadu_ps(w2 + o * I + i);
                __m256 k30 = _mm256_loadu_ps(w3 + o * I + i);
                __m256 k40 = _mm256_loadu_ps(w4 + o * I + i);
                __m256 k50 = _mm256_loadu_ps(w5 + o * I + i);
                __m256 k60 = _mm256_loadu_ps(w6 + o * I + i);
                __m256 k70 = _mm256_loadu_ps(w7 + o * I + i);
                __m256 k00_neg = _mm256_xor_ps(k00, sign_mask);
                __m256 k10_neg = _mm256_xor_ps(k10, sign_mask);
                __m256 k20_neg = _mm256_xor_ps(k20, sign_mask);
                __m256 k30_neg = _mm256_xor_ps(k30, sign_mask);
                __m256 k40_neg = _mm256_xor_ps(k40, sign_mask);
                __m256 k50_neg = _mm256_xor_ps(k50, sign_mask);
                __m256 k60_neg = _mm256_xor_ps(k60, sign_mask);
                __m256 k70_neg = _mm256_xor_ps(k70, sign_mask);

                __m256 x0 =
                    _mm256_set_ps(x[i * N + 56], x[i * N + 48], x[i * N + 40], x[i * N + 32],
                                  x[i * N + 24], x[i * N + 16], x[i * N + 8], x[i * N + 0]);
                __m256 x1 =
                    _mm256_set_ps(x[i * N + 57], x[i * N + 49], x[i * N + 41], x[i * N + 33],
                                  x[i * N + 25], x[i * N + 17], x[i * N + 9], x[i * N + 1]);
                __m256 x2 =
                    _mm256_set_ps(x[i * N + 58], x[i * N + 50], x[i * N + 42], x[i * N + 34],
                                  x[i * N + 26], x[i * N + 18], x[i * N + 10], x[i * N + 2]);
                __m256 x3 =
                    _mm256_set_ps(x[i * N + 59], x[i * N + 51], x[i * N + 43], x[i * N + 35],
                                  x[i * N + 27], x[i * N + 19], x[i * N + 11], x[i * N + 3]);
                __m256 x4 =
                    _mm256_set_ps(x[i * N + 60], x[i * N + 52], x[i * N + 44], x[i * N + 36],
                                  x[i * N + 28], x[i * N + 20], x[i * N + 12], x[i * N + 4]);
                __m256 x5 =
                    _mm256_set_ps(x[i * N + 61], x[i * N + 53], x[i * N + 45], x[i * N + 37],
                                  x[i * N + 29], x[i * N + 21], x[i * N + 13], x[i * N + 5]);
                __m256 x6 =
                    _mm256_set_ps(x[i * N + 62], x[i * N + 54], x[i * N + 46], x[i * N + 38],
                                  x[i * N + 30], x[i * N + 22], x[i * N + 14], x[i * N + 6]);
                __m256 x7 =
                    _mm256_set_ps(x[i * N + 63], x[i * N + 55], x[i * N + 47], x[i * N + 39],
                                  x[i * N + 31], x[i * N + 23], x[i * N + 15], x[i * N + 7]);

                accumu00 = _mm256_fmadd_ps(k00, x0, accumu00);
                accumu01 = _mm256_fmadd_ps(k10, x1, accumu01);
                accumu02 = _mm256_fmadd_ps(k20, x2, accumu02);
                accumu03 = _mm256_fmadd_ps(k30, x3, accumu03);
                accumu04 = _mm256_fmadd_ps(k40_neg, x4, accumu04);  // neg
                accumu05 = _mm256_fmadd_ps(k50_neg, x5, accumu05);  // neg
                accumu06 = _mm256_fmadd_ps(k60_neg, x6, accumu06);  // neg
                accumu07 = _mm256_fmadd_ps(k70_neg, x7, accumu07);  // neg

                accumu10 = _mm256_fmadd_ps(k10, x0, accumu10);
                accumu11 = _mm256_fmadd_ps(k00, x1, accumu11);
                accumu12 = _mm256_fmadd_ps(k40_neg, x2, accumu12);  // neg
                accumu13 = _mm256_fmadd_ps(k50_neg, x3, accumu13);  // neg
                accumu14 = _mm256_fmadd_ps(k20, x4, accumu14);
                accumu15 = _mm256_fmadd_ps(k30, x5, accumu15);
                accumu16 = _mm256_fmadd_ps(k70_neg, x6, accumu16);  // neg
                accumu17 = _mm256_fmadd_ps(k60_neg, x7, accumu17);  // neg

                accumu20 = _mm256_fmadd_ps(k20, x0, accumu20);
                accumu21 = _mm256_fmadd_ps(k40, x1, accumu21);
                accumu22 = _mm256_fmadd_ps(k00, x2, accumu22);
                accumu23 = _mm256_fmadd_ps(k60_neg, x3, accumu23);  // neg
                accumu24 = _mm256_fmadd_ps(k10_neg, x4, accumu24);  // neg
                accumu25 = _mm256_fmadd_ps(k70, x5, accumu25);
                accumu26 = _mm256_fmadd_ps(k30, x6, accumu26);
                accumu27 = _mm256_fmadd_ps(k50, x7, accumu27);

                accumu30 = _mm256_fmadd_ps(k30, x0, accumu30);
                accumu31 = _mm256_fmadd_ps(k50, x1, accumu31);
                accumu32 = _mm256_fmadd_ps(k60, x2, accumu32);
                accumu33 = _mm256_fmadd_ps(k00, x3, accumu33);
                accumu34 = _mm256_fmadd_ps(k70_neg, x4, accumu34);  // neg
                accumu35 = _mm256_fmadd_ps(k10_neg, x5, accumu35);  // neg
                accumu36 = _mm256_fmadd_ps(k20_neg, x6, accumu36);  // neg
                accumu37 = _mm256_fmadd_ps(k40_neg, x7, accumu37);  // neg

                accumu40 = _mm256_fmadd_ps(k40, x0, accumu40);
                accumu41 = _mm256_fmadd_ps(k20, x1, accumu41);
                accumu42 = _mm256_fmadd_ps(k10_neg, x2, accumu42);  // neg
                accumu43 = _mm256_fmadd_ps(k70, x3, accumu43);
                accumu44 = _mm256_fmadd_ps(k00, x4, accumu44);
                accumu45 = _mm256_fmadd_ps(k60_neg, x5, accumu45);  // neg
                accumu46 = _mm256_fmadd_ps(k50, x6, accumu46);
                accumu47 = _mm256_fmadd_ps(k30, x7, accumu47);

                accumu50 = _mm256_fmadd_ps(k50, x0, accumu50);
                accumu51 = _mm256_fmadd_ps(k30, x1, accumu51);
                accumu52 = _mm256_fmadd_ps(k70_neg, x2, accumu52);  // neg
                accumu53 = _mm256_fmadd_ps(k10_neg, x3, accumu53);  // neg
                accumu54 = _mm256_fmadd_ps(k60, x4, accumu54);
                accumu55 = _mm256_fmadd_ps(k00, x5, accumu55);
                accumu56 = _mm256_fmadd_ps(k40_neg, x6, accumu56);  // neg
                accumu57 = _mm256_fmadd_ps(k20_neg, x7, accumu57);  // neg

                accumu60 = _mm256_fmadd_ps(k60, x0, accumu60);
                accumu61 = _mm256_fmadd_ps(k70, x1, accumu61);
                accumu62 = _mm256_fmadd_ps(k30, x2, accumu62);
                accumu63 = _mm256_fmadd_ps(k20_neg, x3, accumu63);  // neg
                accumu64 = _mm256_fmadd_ps(k50_neg, x4, accumu64);  // neg
                accumu65 = _mm256_fmadd_ps(k40, x5, accumu65);
                accumu66 = _mm256_fmadd_ps(k00, x6, accumu66);
                accumu67 = _mm256_fmadd_ps(k10, x7, accumu67);

                accumu70 = _mm256_fmadd_ps(k70, x0, accumu70);
                accumu71 = _mm256_fmadd_ps(k60, x1, accumu71);
                accumu72 = _mm256_fmadd_ps(k50_neg, x2, accumu72);  // neg
                accumu73 = _mm256_fmadd_ps(k40, x3, accumu73);
                accumu74 = _mm256_fmadd_ps(k30, x4, accumu74);
                accumu75 = _mm256_fmadd_ps(k20_neg, x5, accumu75);  // neg
                accumu76 = _mm256_fmadd_ps(k10, x6, accumu76);
                accumu77 = _mm256_fmadd_ps(k00, x7, accumu77);
            }

            float accumu00_f = accumu00[0] + accumu00[1] + accumu00[2] + accumu00[3] + accumu00[4] +
                               accumu00[5] + accumu00[6] + accumu00[7];
            float accumu01_f = accumu01[0] + accumu01[1] + accumu01[2] + accumu01[3] + accumu01[4] +
                               accumu01[5] + accumu01[6] + accumu01[7];
            float accumu02_f = accumu02[0] + accumu02[1] + accumu02[2] + accumu02[3] + accumu02[4] +
                               accumu02[5] + accumu02[6] + accumu02[7];
            float accumu03_f = accumu03[0] + accumu03[1] + accumu03[2] + accumu03[3] + accumu03[4] +
                               accumu03[5] + accumu03[6] + accumu03[7];
            float accumu04_f = accumu04[0] + accumu04[1] + accumu04[2] + accumu04[3] + accumu04[4] +
                               accumu04[5] + accumu04[6] + accumu04[7];
            float accumu05_f = accumu05[0] + accumu05[1] + accumu05[2] + accumu05[3] + accumu05[4] +
                               accumu05[5] + accumu05[6] + accumu05[7];
            float accumu06_f = accumu06[0] + accumu06[1] + accumu06[2] + accumu06[3] + accumu06[4] +
                               accumu06[5] + accumu06[6] + accumu06[7];
            float accumu07_f = accumu07[0] + accumu07[1] + accumu07[2] + accumu07[3] + accumu07[4] +
                               accumu07[5] + accumu07[6] + accumu07[7];

            float accumu10_f = accumu10[0] + accumu10[1] + accumu10[2] + accumu10[3] + accumu10[4] +
                               accumu10[5] + accumu10[6] + accumu10[7];
            float accumu11_f = accumu11[0] + accumu11[1] + accumu11[2] + accumu11[3] + accumu11[4] +
                               accumu11[5] + accumu11[6] + accumu11[7];
            float accumu12_f = accumu12[0] + accumu12[1] + accumu12[2] + accumu12[3] + accumu12[4] +
                               accumu12[5] + accumu12[6] + accumu12[7];
            float accumu13_f = accumu13[0] + accumu13[1] + accumu13[2] + accumu13[3] + accumu13[4] +
                               accumu13[5] + accumu13[6] + accumu13[7];
            float accumu14_f = accumu14[0] + accumu14[1] + accumu14[2] + accumu14[3] + accumu14[4] +
                               accumu14[5] + accumu14[6] + accumu14[7];
            float accumu15_f = accumu15[0] + accumu15[1] + accumu15[2] + accumu15[3] + accumu15[4] +
                               accumu15[5] + accumu15[6] + accumu15[7];
            float accumu16_f = accumu16[0] + accumu16[1] + accumu16[2] + accumu16[3] + accumu16[4] +
                               accumu16[5] + accumu16[6] + accumu16[7];
            float accumu17_f = accumu17[0] + accumu17[1] + accumu17[2] + accumu17[3] + accumu17[4] +
                               accumu17[5] + accumu17[6] + accumu17[7];

            float accumu20_f = accumu20[0] + accumu20[1] + accumu20[2] + accumu20[3] + accumu20[4] +
                               accumu20[5] + accumu20[6] + accumu20[7];
            float accumu21_f = accumu21[0] + accumu21[1] + accumu21[2] + accumu21[3] + accumu21[4] +
                               accumu21[5] + accumu21[6] + accumu21[7];
            float accumu22_f = accumu22[0] + accumu22[1] + accumu22[2] + accumu22[3] + accumu22[4] +
                               accumu22[5] + accumu22[6] + accumu22[7];
            float accumu23_f = accumu23[0] + accumu23[1] + accumu23[2] + accumu23[3] + accumu23[4] +
                               accumu23[5] + accumu23[6] + accumu23[7];
            float accumu24_f = accumu24[0] + accumu24[1] + accumu24[2] + accumu24[3] + accumu24[4] +
                               accumu24[5] + accumu24[6] + accumu24[7];
            float accumu25_f = accumu25[0] + accumu25[1] + accumu25[2] + accumu25[3] + accumu25[4] +
                               accumu25[5] + accumu25[6] + accumu25[7];
            float accumu26_f = accumu26[0] + accumu26[1] + accumu26[2] + accumu26[3] + accumu26[4] +
                               accumu26[5] + accumu26[6] + accumu26[7];
            float accumu27_f = accumu27[0] + accumu27[1] + accumu27[2] + accumu27[3] + accumu27[4] +
                               accumu27[5] + accumu27[6] + accumu27[7];

            float accumu30_f = accumu30[0] + accumu30[1] + accumu30[2] + accumu30[3] + accumu30[4] +
                               accumu30[5] + accumu30[6] + accumu30[7];
            float accumu31_f = accumu31[0] + accumu31[1] + accumu31[2] + accumu31[3] + accumu31[4] +
                               accumu31[5] + accumu31[6] + accumu31[7];
            float accumu32_f = accumu32[0] + accumu32[1] + accumu32[2] + accumu32[3] + accumu32[4] +
                               accumu32[5] + accumu32[6] + accumu32[7];
            float accumu33_f = accumu33[0] + accumu33[1] + accumu33[2] + accumu33[3] + accumu33[4] +
                               accumu33[5] + accumu33[6] + accumu33[7];
            float accumu34_f = accumu34[0] + accumu34[1] + accumu34[2] + accumu34[3] + accumu34[4] +
                               accumu34[5] + accumu34[6] + accumu34[7];
            float accumu35_f = accumu35[0] + accumu35[1] + accumu35[2] + accumu35[3] + accumu35[4] +
                               accumu35[5] + accumu35[6] + accumu35[7];
            float accumu36_f = accumu36[0] + accumu36[1] + accumu36[2] + accumu36[3] + accumu36[4] +
                               accumu36[5] + accumu36[6] + accumu36[7];
            float accumu37_f = accumu37[0] + accumu37[1] + accumu37[2] + accumu37[3] + accumu37[4] +
                               accumu37[5] + accumu37[6] + accumu37[7];

            float accumu40_f = accumu40[0] + accumu40[1] + accumu40[2] + accumu40[3] + accumu40[4] +
                               accumu40[5] + accumu40[6] + accumu40[7];
            float accumu41_f = accumu41[0] + accumu41[1] + accumu41[2] + accumu41[3] + accumu41[4] +
                               accumu41[5] + accumu41[6] + accumu41[7];
            float accumu42_f = accumu42[0] + accumu42[1] + accumu42[2] + accumu42[3] + accumu42[4] +
                               accumu42[5] + accumu42[6] + accumu42[7];
            float accumu43_f = accumu43[0] + accumu43[1] + accumu43[2] + accumu43[3] + accumu43[4] +
                               accumu43[5] + accumu43[6] + accumu43[7];
            float accumu44_f = accumu44[0] + accumu44[1] + accumu44[2] + accumu44[3] + accumu44[4] +
                               accumu44[5] + accumu44[6] + accumu44[7];
            float accumu45_f = accumu45[0] + accumu45[1] + accumu45[2] + accumu45[3] + accumu45[4] +
                               accumu45[5] + accumu45[6] + accumu45[7];
            float accumu46_f = accumu46[0] + accumu46[1] + accumu46[2] + accumu46[3] + accumu46[4] +
                               accumu46[5] + accumu46[6] + accumu46[7];
            float accumu47_f = accumu47[0] + accumu47[1] + accumu47[2] + accumu47[3] + accumu47[4] +
                               accumu47[5] + accumu47[6] + accumu47[7];

            float accumu50_f = accumu50[0] + accumu50[1] + accumu50[2] + accumu50[3] + accumu50[4] +
                               accumu50[5] + accumu50[6] + accumu50[7];
            float accumu51_f = accumu51[0] + accumu51[1] + accumu51[2] + accumu51[3] + accumu51[4] +
                               accumu51[5] + accumu51[6] + accumu51[7];
            float accumu52_f = accumu52[0] + accumu52[1] + accumu52[2] + accumu52[3] + accumu52[4] +
                               accumu52[5] + accumu52[6] + accumu52[7];
            float accumu53_f = accumu53[0] + accumu53[1] + accumu53[2] + accumu53[3] + accumu53[4] +
                               accumu53[5] + accumu53[6] + accumu53[7];
            float accumu54_f = accumu54[0] + accumu54[1] + accumu54[2] + accumu54[3] + accumu54[4] +
                               accumu54[5] + accumu54[6] + accumu54[7];
            float accumu55_f = accumu55[0] + accumu55[1] + accumu55[2] + accumu55[3] + accumu55[4] +
                               accumu55[5] + accumu55[6] + accumu55[7];
            float accumu56_f = accumu56[0] + accumu56[1] + accumu56[2] + accumu56[3] + accumu56[4] +
                               accumu56[5] + accumu56[6] + accumu56[7];
            float accumu57_f = accumu57[0] + accumu57[1] + accumu57[2] + accumu57[3] + accumu57[4] +
                               accumu57[5] + accumu57[6] + accumu57[7];

            float accumu60_f = accumu60[0] + accumu60[1] + accumu60[2] + accumu60[3] + accumu60[4] +
                               accumu60[5] + accumu60[6] + accumu60[7];
            float accumu61_f = accumu61[0] + accumu61[1] + accumu61[2] + accumu61[3] + accumu61[4] +
                               accumu61[5] + accumu61[6] + accumu61[7];
            float accumu62_f = accumu62[0] + accumu62[1] + accumu62[2] + accumu62[3] + accumu62[4] +
                               accumu62[5] + accumu62[6] + accumu62[7];
            float accumu63_f = accumu63[0] + accumu63[1] + accumu63[2] + accumu63[3] + accumu63[4] +
                               accumu63[5] + accumu63[6] + accumu63[7];
            float accumu64_f = accumu64[0] + accumu64[1] + accumu64[2] + accumu64[3] + accumu64[4] +
                               accumu64[5] + accumu64[6] + accumu64[7];
            float accumu65_f = accumu65[0] + accumu65[1] + accumu65[2] + accumu65[3] + accumu65[4] +
                               accumu65[5] + accumu65[6] + accumu65[7];
            float accumu66_f = accumu66[0] + accumu66[1] + accumu66[2] + accumu66[3] + accumu66[4] +
                               accumu66[5] + accumu66[6] + accumu66[7];
            float accumu67_f = accumu67[0] + accumu67[1] + accumu67[2] + accumu67[3] + accumu67[4] +
                               accumu67[5] + accumu67[6] + accumu67[7];

            float accumu70_f = accumu70[0] + accumu70[1] + accumu70[2] + accumu70[3] + accumu70[4] +
                               accumu70[5] + accumu70[6] + accumu70[7];
            float accumu71_f = accumu71[0] + accumu71[1] + accumu71[2] + accumu71[3] + accumu71[4] +
                               accumu71[5] + accumu71[6] + accumu71[7];
            float accumu72_f = accumu72[0] + accumu72[1] + accumu72[2] + accumu72[3] + accumu72[4] +
                               accumu72[5] + accumu72[6] + accumu72[7];
            float accumu73_f = accumu73[0] + accumu73[1] + accumu73[2] + accumu73[3] + accumu73[4] +
                               accumu73[5] + accumu73[6] + accumu73[7];
            float accumu74_f = accumu74[0] + accumu74[1] + accumu74[2] + accumu74[3] + accumu74[4] +
                               accumu74[5] + accumu74[6] + accumu74[7];
            float accumu75_f = accumu75[0] + accumu75[1] + accumu75[2] + accumu75[3] + accumu75[4] +
                               accumu75[5] + accumu75[6] + accumu75[7];
            float accumu76_f = accumu76[0] + accumu76[1] + accumu76[2] + accumu76[3] + accumu76[4] +
                               accumu76[5] + accumu76[6] + accumu76[7];
            float accumu77_f = accumu77[0] + accumu77[1] + accumu77[2] + accumu77[3] + accumu77[4] +
                               accumu77[5] + accumu77[6] + accumu77[7];

            for (; i < I; i++) {
                float k00 = w0[o * I + i];
                float k10 = w1[o * I + i];
                float k20 = w2[o * I + i];
                float k30 = w3[o * I + i];
                float k40 = w4[o * I + i];
                float k50 = w5[o * I + i];
                float k60 = w6[o * I + i];
                float k70 = w7[o * I + i];

                float x0 = x[i * N + 0];
                float x1 = x[i * N + 1];
                float x2 = x[i * N + 2];
                float x3 = x[i * N + 3];
                float x4 = x[i * N + 4];
                float x5 = x[i * N + 5];
                float x6 = x[i * N + 6];
                float x7 = x[i * N + 7];

                accumu00_f += k00 * x0;
                accumu01_f += k10 * x1;
                accumu02_f += k20 * x2;
                accumu03_f += k30 * x3;
                accumu04_f -= k40 * x4;
                accumu05_f -= k50 * x5;
                accumu06_f -= k60 * x6;
                accumu07_f -= k70 * x7;

                accumu10_f += k10 * x0;
                accumu11_f += k00 * x1;
                accumu12_f -= k40 * x2;
                accumu13_f -= k50 * x3;
                accumu14_f += k20 * x4;
                accumu15_f += k30 * x5;
                accumu16_f -= k70 * x6;
                accumu17_f -= k60 * x7;

                accumu20_f += k20 * x0;
                accumu21_f += k40 * x1;
                accumu22_f += k00 * x2;
                accumu23_f -= k60 * x3;
                accumu24_f -= k10 * x4;
                accumu25_f += k70 * x5;
                accumu26_f += k30 * x6;
                accumu27_f += k50 * x7;

                accumu30_f += k30 * x0;
                accumu31_f += k50 * x1;
                accumu32_f += k60 * x2;
                accumu33_f += k00 * x3;
                accumu34_f -= k70 * x4;
                accumu35_f -= k10 * x5;
                accumu36_f -= k20 * x6;
                accumu37_f -= k40 * x7;

                accumu40_f += k40 * x0;
                accumu41_f += k20 * x1;
                accumu42_f -= k10 * x2;
                accumu43_f += k70 * x3;
                accumu44_f += k00 * x4;
                accumu45_f -= k60 * x5;
                accumu46_f += k50 * x6;
                accumu47_f += k30 * x7;

                accumu50_f += k50 * x0;
                accumu51_f += k30 * x1;
                accumu52_f -= k70 * x2;
                accumu53_f -= k10 * x3;
                accumu54_f += k60 * x4;
                accumu55_f += k00 * x5;
                accumu56_f -= k40 * x6;
                accumu57_f -= k20 * x7;

                accumu60_f += k60 * x0;
                accumu61_f += k70 * x1;
                accumu62_f += k30 * x2;
                accumu63_f -= k20 * x3;
                accumu64_f -= k50 * x4;
                accumu65_f += k40 * x5;
                accumu66_f += k00 * x6;
                accumu67_f += k10 * x7;

                accumu70_f += k70 * x0;
                accumu71_f += k60 * x1;
                accumu72_f -= k50 * x2;
                accumu73_f += k40 * x3;
                accumu74_f += k30 * x4;
                accumu75_f -= k20 * x5;
                accumu76_f += k10 * x6;
                accumu77_f += k00 * x7;
            }
            accumu00_f += g0 * accumu01_f;
            accumu03_f += g0 * accumu05_f;
            accumu02_f += g0 * accumu04_f;
            accumu06_f += g0 * accumu07_f;
            float accumulator0 = accumu00_f + g2 * accumu03_f + g1 * accumu02_f + g12 * accumu06_f;

            accumu10_f += g2 * accumu13_f;
            accumu11_f += g2 * accumu15_f;
            accumu12_f += accumu14_f;
            accumu16_f += accumu17_f;
            float accumulator1 = accumu10_f + g1 * accumu12_f + accumu11_f + g12 * accumu16_f;

            accumu20_f += g0 * accumu24_f;
            accumu22_f += g0 * accumu21_f;
            accumu25_f += accumu27_f;
            accumu26_f += accumu23_f;
            float accumulator2 = accumu20_f + accumu22_f + g02 * accumu25_f + g2 * accumu26_f;

            accumu30_f += g0 * accumu31_f;
            accumu32_f += accumu36_f;
            accumu34_f += accumu37_f;
            accumu33_f += g0 * accumu35_f;
            float accumulator3 = accumu30_f + g1 * accumu32_f + g01 * accumu34_f + accumu33_f;

            accumu40_f += accumu41_f;
            accumu42_f += accumu44_f;
            accumu43_f += accumu45_f;
            accumu46_f += accumu47_f;
            float accumulator4 = accumu40_f + accumu42_f + g2 * accumu43_f + g2 * accumu46_f;

            accumu50_f += accumu51_f;
            accumu52_f += accumu54_f;
            accumu53_f += accumu55_f;
            accumu56_f += accumu57_f;
            float accumulator5 = accumu50_f + g1 * accumu52_f + accumu53_f + g1 * accumu56_f;

            accumu60_f += accumu66_f;
            accumu62_f += accumu63_f;
            accumu64_f += accumu65_f;
            accumu61_f += accumu67_f;
            float accumulator6 = accumu60_f + accumu62_f + g0 * accumu64_f + g0 * accumu61_f;

            accumu70_f += accumu71_f;
            accumu72_f += accumu73_f;
            accumu74_f += accumu75_f;
            accumu76_f += accumu77_f;
            float accumulator7 = accumu70_f + accumu72_f + accumu74_f + accumu76_f;

            if (bias_ptr != nullptr) {
                accumulator0 += b0[o];
                accumulator1 += b1[o];
                accumulator2 += b2[o];
                accumulator3 += b3[o];
                accumulator4 += b4[o];
                accumulator5 += b5[o];
                accumulator6 += b6[o];
                accumulator7 += b7[o];
            }
            __m256 result0 = _mm256_set_ps(accumulator7, accumulator6, accumulator5, accumulator4,

                                           accumulator3, accumulator2, accumulator1, accumulator0);
            _mm256_storeu_ps(out + N * o,
                             result0);  // ANG: personal test means this way is like 0.02x times
                                        // faster compared to other writing.
            // out[N * o + 0] = accumulator0;
            // out[N * o + 1] = accumulator1;
            // out[N * o + 2] = accumulator2;
            // out[N * o + 3] = accumulator3;
            // out[N * o + 4] = accumulator4;
            // out[N * o + 5] = accumulator5;
            // out[N * o + 6] = accumulator6;
            // out[N * o + 7] = accumulator7;
        }
    }
#else
    _clifford_linear_3d_forward_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
#endif
}

void _clifford_linear_3d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_3d_forward_vectorized(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr,
                                           out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_3d_forward = {
    {"baseline", _clifford_linear_3d_forward_baseline},
    {"first_optimization", _clifford_linear_3d_forward_first_optimization},
    {"vectorized", _clifford_linear_3d_forward_vectorized},
};
