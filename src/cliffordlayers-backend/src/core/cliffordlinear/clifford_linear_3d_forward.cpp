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

                __m256 x0 =
                    _mm256_set_ps(x[i * N + 0], x[i * N + 8], x[i * N + 16], x[i * N + 24],
                                  x[i * N + 32], x[i * N + 40], x[i * N + 48], x[i * N + 56]);
                __m256 x1 =
                    _mm256_set_ps(x[i * N + 1], x[i * N + 9], x[i * N + 17], x[i * N + 25],
                                  x[i * N + 33], x[i * N + 41], x[i * N + 49], x[i * N + 57]);
                __m256 x2 =
                    _mm256_set_ps(x[i * N + 2], x[i * N + 10], x[i * N + 18], x[i * N + 26],
                                  x[i * N + 34], x[i * N + 42], x[i * N + 50], x[i * N + 58]);
                __m256 x3 =
                    _mm256_set_ps(x[i * N + 3], x[i * N + 11], x[i * N + 19], x[i * N + 27],
                                  x[i * N + 35], x[i * N + 43], x[i * N + 51], x[i * N + 59]);
                __m256 x4 =
                    _mm256_set_ps(x[i * N + 4], x[i * N + 12], x[i * N + 20], x[i * N + 28],
                                  x[i * N + 36], x[i * N + 44], x[i * N + 52], x[i * N + 60]);
                __m256 x5 =
                    _mm256_set_ps(x[i * N + 5], x[i * N + 13], x[i * N + 21], x[i * N + 29],
                                  x[i * N + 37], x[i * N + 45], x[i * N + 53], x[i * N + 61]);
                __m256 x6 =
                    _mm256_set_ps(x[i * N + 6], x[i * N + 14], x[i * N + 22], x[i * N + 30],
                                  x[i * N + 38], x[i * N + 46], x[i * N + 54], x[i * N + 62]);
                __m256 x7 =
                    _mm256_set_ps(x[i * N + 7], x[i * N + 15], x[i * N + 23], x[i * N + 31],
                                  x[i * N + 39], x[i * N + 47], x[i * N + 55], x[i * N + 63]);

                accumu00 = _mm256_fmadd_ps(k00, x0, accumu00);
                accumu01 = _mm256_fmadd_ps(k10, x1, accumu01);
                accumu02 = _mm256_fmadd_ps(k20, x2, accumu02);
                accumu03 = _mm256_fmadd_ps(k30, x3, accumu03);
                accumu04 = _mm256_fmsub_ps(k40, x4, accumu04);
                accumu05 = _mm256_fmsub_ps(k50, x5, accumu05);
                accumu06 = _mm256_fmsub_ps(k60, x6, accumu06);
                accumu07 = _mm256_fmsub_ps(k70, x7, accumu07);

                accumu10 = _mm256_fmadd_ps(k10, x0, accumu10);
                accumu11 = _mm256_fmadd_ps(k00, x1, accumu11);
                accumu12 = _mm256_fmsub_ps(k40, x2, accumu12);
                accumu13 = _mm256_fmsub_ps(k50, x3, accumu13);
                accumu14 = _mm256_fmadd_ps(k20, x4, accumu14);
                accumu15 = _mm256_fmadd_ps(k30, x5, accumu15);
                accumu16 = _mm256_fmsub_ps(k70, x6, accumu16);
                accumu17 = _mm256_fmsub_ps(k60, x7, accumu17);

                accumu20 = _mm256_fmadd_ps(k20, x0, accumu20);
                accumu21 = _mm256_fmadd_ps(k40, x1, accumu21);
                accumu22 = _mm256_fmadd_ps(k00, x2, accumu22);
                accumu23 = _mm256_fmsub_ps(k60, x3, accumu23);
                accumu24 = _mm256_fmsub_ps(k10, x4, accumu24);
                accumu25 = _mm256_fmadd_ps(k70, x5, accumu25);
                accumu26 = _mm256_fmadd_ps(k30, x6, accumu26);
                accumu27 = _mm256_fmadd_ps(k50, x7, accumu27);

                accumu30 = _mm256_fmadd_ps(k30, x0, accumu30);
                accumu31 = _mm256_fmadd_ps(k50, x1, accumu31);
                accumu32 = _mm256_fmadd_ps(k60, x2, accumu32);
                accumu33 = _mm256_fmadd_ps(k00, x3, accumu33);
                accumu34 = _mm256_fmsub_ps(k70, x4, accumu34);
                accumu35 = _mm256_fmsub_ps(k10, x5, accumu35);
                accumu36 = _mm256_fmsub_ps(k20, x6, accumu36);
                accumu37 = _mm256_fmsub_ps(k40, x7, accumu37);

                accumu40 = _mm256_fmadd_ps(k40, x0, accumu40);
                accumu41 = _mm256_fmadd_ps(k20, x1, accumu41);
                accumu42 = _mm256_fmsub_ps(k10, x2, accumu42);
                accumu43 = _mm256_fmadd_ps(k70, x3, accumu43);
                accumu44 = _mm256_fmadd_ps(k00, x4, accumu44);
                accumu45 = _mm256_fmsub_ps(k60, x5, accumu45);
                accumu46 = _mm256_fmadd_ps(k50, x6, accumu46);
                accumu47 = _mm256_fmadd_ps(k30, x7, accumu47);

                accumu50 = _mm256_fmadd_ps(k50, x0, accumu50);
                accumu51 = _mm256_fmadd_ps(k30, x1, accumu51);
                accumu52 = _mm256_fmsub_ps(k70, x2, accumu52);
                accumu53 = _mm256_fmsub_ps(k10, x3, accumu53);
                accumu54 = _mm256_fmadd_ps(k60, x4, accumu54);
                accumu55 = _mm256_fmadd_ps(k00, x5, accumu55);
                accumu56 = _mm256_fmsub_ps(k40, x6, accumu56);
                accumu57 = _mm256_fmsub_ps(k20, x7, accumu57);

                accumu60 = _mm256_fmadd_ps(k60, x0, accumu60);
                accumu61 = _mm256_fmadd_ps(k70, x1, accumu61);
                accumu62 = _mm256_fmadd_ps(k30, x2, accumu62);
                accumu63 = _mm256_fmsub_ps(k20, x3, accumu63);
                accumu64 = _mm256_fmsub_ps(k50, x4, accumu64);
                accumu65 = _mm256_fmadd_ps(k40, x5, accumu65);
                accumu66 = _mm256_fmadd_ps(k00, x6, accumu66);
                accumu67 = _mm256_fmadd_ps(k10, x7, accumu67);

                accumu70 = _mm256_fmadd_ps(k70, x0, accumu70);
                accumu71 = _mm256_fmadd_ps(k60, x1, accumu71);
                accumu72 = _mm256_fmsub_ps(k50, x2, accumu72);
                accumu73 = _mm256_fmadd_ps(k40, x3, accumu73);
                accumu74 = _mm256_fmadd_ps(k30, x4, accumu74);
                accumu75 = _mm256_fmsub_ps(k20, x5, accumu75);
                accumu76 = _mm256_fmadd_ps(k10, x6, accumu76);
                accumu77 = _mm256_fmadd_ps(k00, x7, accumu77);
            }

            accumu00 = _mm256_fmadd_ps(g0v, accumu01, accumu00);
            accumu03 = _mm256_fmadd_ps(g0v, accumu05, accumu03);
            accumu03 = _mm256_mul_ps(g2v, accumu03);
            accumu02 = _mm256_fmadd_ps(g0v, accumu04, accumu02);
            accumu02 = _mm256_mul_ps(g1v, accumu02);
            accumu06 = _mm256_fmadd_ps(g0v, accumu07, accumu06);
            accumu06 = _mm256_mul_ps(g12v, accumu06);
            accumu00 = _mm256_add_ps(accumu00, accumu03);
            accumu02 = _mm256_add_ps(accumu02, accumu06);
            __m256 accumu0 = _mm256_add_ps(accumu00, accumu02);
            float accumulator0 = accumu0[0] + accumu0[1] + accumu0[2] + accumu0[3] + accumu0[4] +
                                 accumu0[5] + accumu0[6] + accumu0[7];

            accumu10 = _mm256_fmadd_ps(g2v, accumu13, accumu10);
            accumu11 = _mm256_fmadd_ps(g2v, accumu15, accumu11);
            accumu12 = _mm256_add_ps(accumu12, accumu14);
            accumu16 = _mm256_add_ps(accumu16, accumu17);
            accumu10 = _mm256_fmadd_ps(accumu12, g1v, accumu10);
            accumu11 = _mm256_fmadd_ps(g12v, accumu16, accumu11);
            __m256 accumu1 = _mm256_add_ps(accumu10, accumu11);
            float accumulator1 = accumu00[0] + accumu1[1] + accumu1[2] + accumu1[3] + accumu1[4] +
                                 accumu1[5] + accumu1[6] + accumu1[7];

            accumu20 = _mm256_fmadd_ps(g0v, accumu24, accumu20);
            accumu22 = _mm256_fmadd_ps(g0v, accumu21, accumu22);
            accumu25 = _mm256_add_ps(accumu27, accumu25);
            accumu26 = _mm256_add_ps(accumu23, accumu26);
            accumu20 = _mm256_fmadd_ps(accumu25, g02v, accumu20);
            accumu22 = _mm256_fmadd_ps(g2v, accumu26, accumu22);
            __m256 accumu2 = _mm256_add_ps(accumu20, accumu22);
            float accumulator2 = accumu20[0] + accumu2[1] + accumu2[2] + accumu2[3] + accumu2[4] +
                                 accumu2[5] + accumu2[6] + accumu2[7];

            accumu30 = _mm256_fmadd_ps(g0v, accumu31, accumu30);
            accumu32 = _mm256_add_ps(accumu36, accumu32);
            accumu34 = _mm256_add_ps(accumu37, accumu34);
            accumu33 = _mm256_fmadd_ps(g0v, accumu35, accumu33);
            accumu30 = _mm256_fmadd_ps(accumu32, g1v, accumu30);
            accumu33 = _mm256_fmadd_ps(g01v, accumu34, accumu33);
            __m256 accumu3 = _mm256_add_ps(accumu30, accumu33);
            float accumulator3 = accumu30[0] + accumu3[1] + accumu3[2] + accumu3[3] + accumu3[4] +
                                 accumu3[5] + accumu3[6] + accumu3[7];

            accumu40 = _mm256_add_ps(accumu41, accumu40);
            accumu42 = _mm256_add_ps(accumu42, accumu44);
            accumu43 = _mm256_fmadd_ps(g2v, accumu43, accumu45);
            accumu46 = _mm256_fmadd_ps(g2v, accumu46, accumu47);
            accumu40 = _mm256_add_ps(accumu40, accumu42);
            accumu42 = _mm256_fmadd_ps(accumu43, g2v, accumu42);
            __m256 accumu4 = _mm256_add_ps(accumu40, accumu42);
            float accumulator4 = accumu4[0] + accumu4[1] + accumu4[2] + accumu4[3] + accumu4[4] +
                                 accumu4[5] + accumu4[6] + accumu4[7];

            accumu50 = _mm256_add_ps(accumu51, accumu50);
            accumu52 = _mm256_fmadd_ps(g1v, accumu52, accumu54);
            accumu53 = _mm256_add_ps(accumu53, accumu55);
            accumu56 = _mm256_fmadd_ps(g1v, accumu56, accumu57);
            accumu50 = _mm256_add_ps(accumu50, accumu52);
            accumu53 = _mm256_add_ps(accumu53, accumu53);
            __m256 accumu5 = _mm256_add_ps(accumu50, accumu53);
            float accumulator5 = accumu5[0] + accumu5[1] + accumu5[2] + accumu5[3] + accumu5[4] +
                                 accumu5[5] + accumu5[6] + accumu5[7];

            accumu60 = _mm256_add_ps(accumu66, accumu60);
            accumu62 = _mm256_add_ps(accumu63, accumu62);
            accumu64 = _mm256_add_ps(accumu65, accumu64);
            accumu61 = _mm256_add_ps(accumu67, accumu61);

            accumu60 = _mm256_fmadd_ps(g0v, accumu64, accumu60);
            accumu62 = _mm256_fmadd_ps(g0v, accumu61, accumu62);

            __m256 accumu6 = _mm256_add_ps(accumu60, accumu62);
            float accumulator6 = accumu6[0] + accumu6[1] + accumu6[2] + accumu6[3] + accumu6[4] +
                                 accumu6[5] + accumu6[6] + accumu6[7];

            accumu70 = _mm256_add_ps(accumu71, accumu70);
            accumu72 = _mm256_add_ps(accumu73, accumu72);
            accumu74 = _mm256_add_ps(accumu75, accumu74);
            accumu76 = _mm256_add_ps(accumu77, accumu76);

            accumu70 = _mm256_add_ps(accumu74, accumu70);
            accumu72 = _mm256_add_ps(accumu76, accumu72);

            __m256 accumu7 = _mm256_add_ps(accumu70, accumu72);
            float accumulator7 = accumu7[0] + accumu7[1] + accumu7[2] + accumu7[3] + accumu7[4] +
                                 accumu7[5] + accumu7[6] + accumu7[7];

            float accumu00_f = 0.0f, accumu01_f = 0.0f;
            float accumu02_f = 0.0f, accumu03_f = 0.0f;
            float accumu04_f = 0.0f, accumu05_f = 0.0f;
            float accumu06_f = 0.0f, accumu07_f = 0.0f;

            float accumu10_f = 0.0f, accumu11_f = 0.0f;
            float accumu12_f = 0.0f, accumu13_f = 0.0f;
            float accumu14_f = 0.0f, accumu15_f = 0.0f;
            float accumu16_f = 0.0f, accumu17_f = 0.0f;

            float accumu20_f = 0.0f, accumu21_f = 0.0f;
            float accumu22_f = 0.0f, accumu23_f = 0.0f;
            float accumu24_f = 0.0f, accumu25_f = 0.0f;
            float accumu26_f = 0.0f, accumu27_f = 0.0f;

            float accumu30_f = 0.0f, accumu31_f = 0.0f;
            float accumu32_f = 0.0f, accumu33_f = 0.0f;
            float accumu34_f = 0.0f, accumu35_f = 0.0f;
            float accumu36_f = 0.0f, accumu37_f = 0.0f;

            float accumu40_f = 0.0f, accumu41_f = 0.0f;
            float accumu42_f = 0.0f, accumu43_f = 0.0f;
            float accumu44_f = 0.0f, accumu45_f = 0.0f;
            float accumu46_f = 0.0f, accumu47_f = 0.0f;

            float accumu50_f = 0.0f, accumu51_f = 0.0f;
            float accumu52_f = 0.0f, accumu53_f = 0.0f;
            float accumu54_f = 0.0f, accumu55_f = 0.0f;
            float accumu56_f = 0.0f, accumu57_f = 0.0f;

            float accumu60_f = 0.0f, accumu61_f = 0.0f;
            float accumu62_f = 0.0f, accumu63_f = 0.0f;
            float accumu64_f = 0.0f, accumu65_f = 0.0f;
            float accumu66_f = 0.0f, accumu67_f = 0.0f;

            float accumu70_f = 0.0f, accumu71_f = 0.0f;
            float accumu72_f = 0.0f, accumu73_f = 0.0f;
            float accumu74_f = 0.0f, accumu75_f = 0.0f;
            float accumu76_f = 0.0f, accumu77_f = 0.0f;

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
            accumulator0 = accumu00_f + g2 * accumu03_f + g1 * accumu02_f + g12 * accumu06_f;

            accumu10_f += g2 * accumu13_f;
            accumu11_f += g2 * accumu15_f;
            accumu12_f += accumu14_f;
            accumu16_f += accumu17_f;
            accumulator1 = accumu10_f + g1 * accumu12_f + accumu11_f + g12 * accumu16_f;

            accumu20_f += g0 * accumu24_f;
            accumu22_f += g0 * accumu21_f;
            accumu25_f += accumu27_f;
            accumu26_f += accumu23_f;
            accumulator2 = accumu20_f + accumu22_f + g02 * accumu25_f + g2 * accumu26_f;

            accumu30_f += g0 * accumu31_f;
            accumu32_f += accumu36_f;
            accumu34_f += accumu37_f;
            accumu33_f += g0 * accumu35_f;
            accumulator3 = accumu30_f + g1 * accumu32_f + g01 * accumu34_f + accumu33_f;

            accumu40_f += accumu41_f;
            accumu42_f += accumu44_f;
            accumu43_f += accumu45_f;
            accumu46_f += accumu47_f;
            accumulator4 = accumu40_f + accumu42_f + g2 * accumu43_f + g2 * accumu46_f;

            accumu50_f += accumu51_f;
            accumu52_f += accumu54_f;
            accumu53_f += accumu55_f;
            accumu56_f += accumu57_f;
            accumulator5 = accumu50_f + g1 * accumu52_f + accumu53_f + g1 * accumu56_f;

            accumu60_f += accumu66_f;
            accumu62_f += accumu63_f;
            accumu64_f += accumu65_f;
            accumu61_f += accumu67_f;
            accumulator6 = accumu60_f + accumu62_f + g0 * accumu64_f + g0 * accumu61_f;

            accumu70_f += accumu71_f;
            accumu72_f += accumu73_f;
            accumu74_f += accumu75_f;
            accumu76_f += accumu77_f;
            accumulator7 = accumu70_f + accumu72_f + accumu74_f + accumu76_f;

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
            __m256 result0 = _mm256_set_ps(accumulator0, accumulator1, accumulator2, accumulator3,
                                           accumulator4, accumulator5, accumulator6, accumulator7);
            _mm256_storeu_ps(out + N * o, result0);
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
