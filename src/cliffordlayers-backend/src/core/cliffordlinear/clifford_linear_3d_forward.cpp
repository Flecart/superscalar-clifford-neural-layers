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

            __m256 accumu00_1 = _mm256_hadd_ps(accumu00, accumu00);
            __m256 accumu00_2 = _mm256_hadd_ps(accumu00_1, accumu00_1);
            __m256 accumu01_1 = _mm256_hadd_ps(accumu01, accumu01);
            __m256 accumu01_2 = _mm256_hadd_ps(accumu01_1, accumu01_1);
            __m256 accumu02_1 = _mm256_hadd_ps(accumu02, accumu02);
            __m256 accumu02_2 = _mm256_hadd_ps(accumu02_1, accumu02_1);
            __m256 accumu03_1 = _mm256_hadd_ps(accumu03, accumu03);
            __m256 accumu03_2 = _mm256_hadd_ps(accumu03_1, accumu03_1);
            __m256 accumu04_1 = _mm256_hadd_ps(accumu04, accumu04);
            __m256 accumu04_2 = _mm256_hadd_ps(accumu04_1, accumu04_1);
            __m256 accumu05_1 = _mm256_hadd_ps(accumu05, accumu05);
            __m256 accumu05_2 = _mm256_hadd_ps(accumu05_1, accumu05_1);
            __m256 accumu06_1 = _mm256_hadd_ps(accumu06, accumu06);
            __m256 accumu06_2 = _mm256_hadd_ps(accumu06_1, accumu06_1);
            __m256 accumu07_1 = _mm256_hadd_ps(accumu07, accumu07);
            __m256 accumu07_2 = _mm256_hadd_ps(accumu07_1, accumu07_1);
            __m256 accumu10_1 = _mm256_hadd_ps(accumu10, accumu10);
            __m256 accumu10_2 = _mm256_hadd_ps(accumu10_1, accumu10_1);
            __m256 accumu11_1 = _mm256_hadd_ps(accumu11, accumu11);
            __m256 accumu11_2 = _mm256_hadd_ps(accumu11_1, accumu11_1);
            __m256 accumu12_1 = _mm256_hadd_ps(accumu12, accumu12);
            __m256 accumu12_2 = _mm256_hadd_ps(accumu12_1, accumu12_1);
            __m256 accumu13_1 = _mm256_hadd_ps(accumu13, accumu13);
            __m256 accumu13_2 = _mm256_hadd_ps(accumu13_1, accumu13_1);
            __m256 accumu14_1 = _mm256_hadd_ps(accumu14, accumu14);
            __m256 accumu14_2 = _mm256_hadd_ps(accumu14_1, accumu14_1);
            __m256 accumu15_1 = _mm256_hadd_ps(accumu15, accumu15);
            __m256 accumu15_2 = _mm256_hadd_ps(accumu15_1, accumu15_1);
            __m256 accumu16_1 = _mm256_hadd_ps(accumu16, accumu16);
            __m256 accumu16_2 = _mm256_hadd_ps(accumu16_1, accumu16_1);
            __m256 accumu17_1 = _mm256_hadd_ps(accumu17, accumu17);
            __m256 accumu17_2 = _mm256_hadd_ps(accumu17_1, accumu17_1);
            __m256 accumu20_1 = _mm256_hadd_ps(accumu20, accumu20);
            __m256 accumu20_2 = _mm256_hadd_ps(accumu20_1, accumu20_1);
            __m256 accumu21_1 = _mm256_hadd_ps(accumu21, accumu21);
            __m256 accumu21_2 = _mm256_hadd_ps(accumu21_1, accumu21_1);
            __m256 accumu22_1 = _mm256_hadd_ps(accumu22, accumu22);
            __m256 accumu22_2 = _mm256_hadd_ps(accumu22_1, accumu22_1);
            __m256 accumu23_1 = _mm256_hadd_ps(accumu23, accumu23);
            __m256 accumu23_2 = _mm256_hadd_ps(accumu23_1, accumu23_1);
            __m256 accumu24_1 = _mm256_hadd_ps(accumu24, accumu24);
            __m256 accumu24_2 = _mm256_hadd_ps(accumu24_1, accumu24_1);
            __m256 accumu25_1 = _mm256_hadd_ps(accumu25, accumu25);
            __m256 accumu25_2 = _mm256_hadd_ps(accumu25_1, accumu25_1);
            __m256 accumu26_1 = _mm256_hadd_ps(accumu26, accumu26);
            __m256 accumu26_2 = _mm256_hadd_ps(accumu26_1, accumu26_1);
            __m256 accumu27_1 = _mm256_hadd_ps(accumu27, accumu27);
            __m256 accumu27_2 = _mm256_hadd_ps(accumu27_1, accumu27_1);
            __m256 accumu30_1 = _mm256_hadd_ps(accumu30, accumu30);
            __m256 accumu30_2 = _mm256_hadd_ps(accumu30_1, accumu30_1);
            __m256 accumu31_1 = _mm256_hadd_ps(accumu31, accumu31);
            __m256 accumu31_2 = _mm256_hadd_ps(accumu31_1, accumu31_1);
            __m256 accumu32_1 = _mm256_hadd_ps(accumu32, accumu32);
            __m256 accumu32_2 = _mm256_hadd_ps(accumu32_1, accumu32_1);
            __m256 accumu33_1 = _mm256_hadd_ps(accumu33, accumu33);
            __m256 accumu33_2 = _mm256_hadd_ps(accumu33_1, accumu33_1);
            __m256 accumu34_1 = _mm256_hadd_ps(accumu34, accumu34);
            __m256 accumu34_2 = _mm256_hadd_ps(accumu34_1, accumu34_1);
            __m256 accumu35_1 = _mm256_hadd_ps(accumu35, accumu35);
            __m256 accumu35_2 = _mm256_hadd_ps(accumu35_1, accumu35_1);
            __m256 accumu36_1 = _mm256_hadd_ps(accumu36, accumu36);
            __m256 accumu36_2 = _mm256_hadd_ps(accumu36_1, accumu36_1);
            __m256 accumu37_1 = _mm256_hadd_ps(accumu37, accumu37);
            __m256 accumu37_2 = _mm256_hadd_ps(accumu37_1, accumu37_1);
            __m256 accumu40_1 = _mm256_hadd_ps(accumu40, accumu40);
            __m256 accumu40_2 = _mm256_hadd_ps(accumu40_1, accumu40_1);
            __m256 accumu41_1 = _mm256_hadd_ps(accumu41, accumu41);
            __m256 accumu41_2 = _mm256_hadd_ps(accumu41_1, accumu41_1);
            __m256 accumu42_1 = _mm256_hadd_ps(accumu42, accumu42);
            __m256 accumu42_2 = _mm256_hadd_ps(accumu42_1, accumu42_1);
            __m256 accumu43_1 = _mm256_hadd_ps(accumu43, accumu43);
            __m256 accumu43_2 = _mm256_hadd_ps(accumu43_1, accumu43_1);
            __m256 accumu44_1 = _mm256_hadd_ps(accumu44, accumu44);
            __m256 accumu44_2 = _mm256_hadd_ps(accumu44_1, accumu44_1);
            __m256 accumu45_1 = _mm256_hadd_ps(accumu45, accumu45);
            __m256 accumu45_2 = _mm256_hadd_ps(accumu45_1, accumu45_1);
            __m256 accumu46_1 = _mm256_hadd_ps(accumu46, accumu46);
            __m256 accumu46_2 = _mm256_hadd_ps(accumu46_1, accumu46_1);
            __m256 accumu47_1 = _mm256_hadd_ps(accumu47, accumu47);
            __m256 accumu47_2 = _mm256_hadd_ps(accumu47_1, accumu47_1);
            __m256 accumu50_1 = _mm256_hadd_ps(accumu50, accumu50);
            __m256 accumu50_2 = _mm256_hadd_ps(accumu50_1, accumu50_1);
            __m256 accumu51_1 = _mm256_hadd_ps(accumu51, accumu51);
            __m256 accumu51_2 = _mm256_hadd_ps(accumu51_1, accumu51_1);
            __m256 accumu52_1 = _mm256_hadd_ps(accumu52, accumu52);
            __m256 accumu52_2 = _mm256_hadd_ps(accumu52_1, accumu52_1);
            __m256 accumu53_1 = _mm256_hadd_ps(accumu53, accumu53);
            __m256 accumu53_2 = _mm256_hadd_ps(accumu53_1, accumu53_1);
            __m256 accumu54_1 = _mm256_hadd_ps(accumu54, accumu54);
            __m256 accumu54_2 = _mm256_hadd_ps(accumu54_1, accumu54_1);
            __m256 accumu55_1 = _mm256_hadd_ps(accumu55, accumu55);
            __m256 accumu55_2 = _mm256_hadd_ps(accumu55_1, accumu55_1);
            __m256 accumu56_1 = _mm256_hadd_ps(accumu56, accumu56);
            __m256 accumu56_2 = _mm256_hadd_ps(accumu56_1, accumu56_1);
            __m256 accumu57_1 = _mm256_hadd_ps(accumu57, accumu57);
            __m256 accumu57_2 = _mm256_hadd_ps(accumu57_1, accumu57_1);
            __m256 accumu60_1 = _mm256_hadd_ps(accumu60, accumu60);
            __m256 accumu60_2 = _mm256_hadd_ps(accumu60_1, accumu60_1);
            __m256 accumu61_1 = _mm256_hadd_ps(accumu61, accumu61);
            __m256 accumu61_2 = _mm256_hadd_ps(accumu61_1, accumu61_1);
            __m256 accumu62_1 = _mm256_hadd_ps(accumu62, accumu62);
            __m256 accumu62_2 = _mm256_hadd_ps(accumu62_1, accumu62_1);
            __m256 accumu63_1 = _mm256_hadd_ps(accumu63, accumu63);
            __m256 accumu63_2 = _mm256_hadd_ps(accumu63_1, accumu63_1);
            __m256 accumu64_1 = _mm256_hadd_ps(accumu64, accumu64);
            __m256 accumu64_2 = _mm256_hadd_ps(accumu64_1, accumu64_1);
            __m256 accumu65_1 = _mm256_hadd_ps(accumu65, accumu65);
            __m256 accumu65_2 = _mm256_hadd_ps(accumu65_1, accumu65_1);
            __m256 accumu66_1 = _mm256_hadd_ps(accumu66, accumu66);
            __m256 accumu66_2 = _mm256_hadd_ps(accumu66_1, accumu66_1);
            __m256 accumu67_1 = _mm256_hadd_ps(accumu67, accumu67);
            __m256 accumu67_2 = _mm256_hadd_ps(accumu67_1, accumu67_1);
            __m256 accumu70_1 = _mm256_hadd_ps(accumu70, accumu70);
            __m256 accumu70_2 = _mm256_hadd_ps(accumu70_1, accumu70_1);
            __m256 accumu71_1 = _mm256_hadd_ps(accumu71, accumu71);
            __m256 accumu71_2 = _mm256_hadd_ps(accumu71_1, accumu71_1);
            __m256 accumu72_1 = _mm256_hadd_ps(accumu72, accumu72);
            __m256 accumu72_2 = _mm256_hadd_ps(accumu72_1, accumu72_1);
            __m256 accumu73_1 = _mm256_hadd_ps(accumu73, accumu73);
            __m256 accumu73_2 = _mm256_hadd_ps(accumu73_1, accumu73_1);
            __m256 accumu74_1 = _mm256_hadd_ps(accumu74, accumu74);
            __m256 accumu74_2 = _mm256_hadd_ps(accumu74_1, accumu74_1);
            __m256 accumu75_1 = _mm256_hadd_ps(accumu75, accumu75);
            __m256 accumu75_2 = _mm256_hadd_ps(accumu75_1, accumu75_1);
            __m256 accumu76_1 = _mm256_hadd_ps(accumu76, accumu76);
            __m256 accumu76_2 = _mm256_hadd_ps(accumu76_1, accumu76_1);
            __m256 accumu77_1 = _mm256_hadd_ps(accumu77, accumu77);
            __m256 accumu77_2 = _mm256_hadd_ps(accumu77_1, accumu77_1);

            float accumu00_f = accumu00_2[0] + accumu00_2[4];
            float accumu01_f = accumu01_2[0] + accumu01_2[4];
            float accumu02_f = accumu02_2[0] + accumu02_2[4];
            float accumu03_f = accumu03_2[0] + accumu03_2[4];
            float accumu04_f = accumu04_2[0] + accumu04_2[4];
            float accumu05_f = accumu05_2[0] + accumu05_2[4];
            float accumu06_f = accumu06_2[0] + accumu06_2[4];
            float accumu07_f = accumu07_2[0] + accumu07_2[4];
            float accumu10_f = accumu10_2[0] + accumu10_2[4];
            float accumu11_f = accumu11_2[0] + accumu11_2[4];
            float accumu12_f = accumu12_2[0] + accumu12_2[4];
            float accumu13_f = accumu13_2[0] + accumu13_2[4];
            float accumu14_f = accumu14_2[0] + accumu14_2[4];
            float accumu15_f = accumu15_2[0] + accumu15_2[4];
            float accumu16_f = accumu16_2[0] + accumu16_2[4];
            float accumu17_f = accumu17_2[0] + accumu17_2[4];
            float accumu20_f = accumu20_2[0] + accumu20_2[4];
            float accumu21_f = accumu21_2[0] + accumu21_2[4];
            float accumu22_f = accumu22_2[0] + accumu22_2[4];
            float accumu23_f = accumu23_2[0] + accumu23_2[4];
            float accumu24_f = accumu24_2[0] + accumu24_2[4];
            float accumu25_f = accumu25_2[0] + accumu25_2[4];
            float accumu26_f = accumu26_2[0] + accumu26_2[4];
            float accumu27_f = accumu27_2[0] + accumu27_2[4];
            float accumu30_f = accumu30_2[0] + accumu30_2[4];
            float accumu31_f = accumu31_2[0] + accumu31_2[4];
            float accumu32_f = accumu32_2[0] + accumu32_2[4];
            float accumu33_f = accumu33_2[0] + accumu33_2[4];
            float accumu34_f = accumu34_2[0] + accumu34_2[4];
            float accumu35_f = accumu35_2[0] + accumu35_2[4];
            float accumu36_f = accumu36_2[0] + accumu36_2[4];
            float accumu37_f = accumu37_2[0] + accumu37_2[4];
            float accumu40_f = accumu40_2[0] + accumu40_2[4];
            float accumu41_f = accumu41_2[0] + accumu41_2[4];
            float accumu42_f = accumu42_2[0] + accumu42_2[4];
            float accumu43_f = accumu43_2[0] + accumu43_2[4];
            float accumu44_f = accumu44_2[0] + accumu44_2[4];
            float accumu45_f = accumu45_2[0] + accumu45_2[4];
            float accumu46_f = accumu46_2[0] + accumu46_2[4];
            float accumu47_f = accumu47_2[0] + accumu47_2[4];
            float accumu50_f = accumu50_2[0] + accumu50_2[4];
            float accumu51_f = accumu51_2[0] + accumu51_2[4];
            float accumu52_f = accumu52_2[0] + accumu52_2[4];
            float accumu53_f = accumu53_2[0] + accumu53_2[4];
            float accumu54_f = accumu54_2[0] + accumu54_2[4];
            float accumu55_f = accumu55_2[0] + accumu55_2[4];
            float accumu56_f = accumu56_2[0] + accumu56_2[4];
            float accumu57_f = accumu57_2[0] + accumu57_2[4];
            float accumu60_f = accumu60_2[0] + accumu60_2[4];
            float accumu61_f = accumu61_2[0] + accumu61_2[4];
            float accumu62_f = accumu62_2[0] + accumu62_2[4];
            float accumu63_f = accumu63_2[0] + accumu63_2[4];
            float accumu64_f = accumu64_2[0] + accumu64_2[4];
            float accumu65_f = accumu65_2[0] + accumu65_2[4];
            float accumu66_f = accumu66_2[0] + accumu66_2[4];
            float accumu67_f = accumu67_2[0] + accumu67_2[4];
            float accumu70_f = accumu70_2[0] + accumu70_2[4];
            float accumu71_f = accumu71_2[0] + accumu71_2[4];
            float accumu72_f = accumu72_2[0] + accumu72_2[4];
            float accumu73_f = accumu73_2[0] + accumu73_2[4];
            float accumu74_f = accumu74_2[0] + accumu74_2[4];
            float accumu75_f = accumu75_2[0] + accumu75_2[4];
            float accumu76_f = accumu76_2[0] + accumu76_2[4];
            float accumu77_f = accumu77_2[0] + accumu77_2[4];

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
