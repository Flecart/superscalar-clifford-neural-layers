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
