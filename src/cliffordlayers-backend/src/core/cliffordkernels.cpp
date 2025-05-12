#include "cliffordkernels.h"

#include <cmath>

// FLOPS = O*I
void _get_1d_clifford_kernel(const int I, const int O, const float *g_ptr, const float *w_ptr,
                             float *kernel_ptr) {
    const int N = 2;

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            kernel_ptr[o * N * I + i] = w_ptr[0 * O * I + o * I + i];
            kernel_ptr[o * N * I + (I + i)] = g_ptr[0] * w_ptr[1 * O * I + o * I + i];
        }

        for (int i = 0; i < I; ++i) {
            kernel_ptr[(O + o) * N * I + i] = w_ptr[1 * O * I + o * I + i];
            kernel_ptr[(O + o) * N * I + (I + i)] = w_ptr[0 * O * I + o * I + i];
        }
    }
}

// FLOP = O*I * 8
void _get_2d_clifford_kernel(const int I, const int O, const float *g_ptr, const float *w_ptr,
                             float *kernel_ptr) {
    const int N = 4;  // n_blades

    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;
    float g0 = g_ptr[0];
    float g1 = g_ptr[1];

    for (int o = 0; o < O; ++o) {
        int rb0 = o * N * I;
        int rb1 = (O + o) * N * I;
        int rb2 = (2 * O + o) * N * I;
        int rb3 = (3 * O + o) * N * I;

        for (int i = 0; i < I; ++i) {
            kernel_ptr[rb0 + 0 * I + i] = w0[o * I + i];
            kernel_ptr[rb0 + 1 * I + i] = g0 * w1[o * I + i];
            kernel_ptr[rb0 + 2 * I + i] = g1 * w2[o * I + i];
            kernel_ptr[rb0 + 3 * I + i] = -g0 * g1 * w3[o * I + i];

            kernel_ptr[rb1 + 0 * I + i] = w1[o * I + i];
            kernel_ptr[rb1 + 1 * I + i] = w0[o * I + i];
            kernel_ptr[rb1 + 2 * I + i] = -g1 * w3[o * I + i];
            kernel_ptr[rb1 + 3 * I + i] = g1 * w2[o * I + i];

            kernel_ptr[rb2 + 0 * I + i] = w2[o * I + i];
            kernel_ptr[rb2 + 1 * I + i] = g0 * w3[o * I + i];
            kernel_ptr[rb2 + 2 * I + i] = w0[o * I + i];
            kernel_ptr[rb2 + 3 * I + i] = -g0 * w1[o * I + i];

            kernel_ptr[rb3 + 0 * I + i] = w3[o * I + i];
            kernel_ptr[rb3 + 1 * I + i] = w2[o * I + i];
            kernel_ptr[rb3 + 2 * I + i] = -w1[o * I + i];
            kernel_ptr[rb3 + 3 * I + i] = w0[o * I + i];
        }
    }
}

// FLOPS: O*I*(4+4+4+6+12+21) = O*I*51
void _get_2d_clifford_rotation_kernel(const int I, const int O, const float *g, const float *w,
                                      float *kernel) {
    const int N = 4;  // n_blades
    const int KERNEL_COLS = N * I;

    const float *w0 = w + 0 * O * I;
    const float *w1 = w + 1 * O * I;
    const float *w2 = w + 2 * O * I;
    const float *w3 = w + 3 * O * I;
    const float *w4 = w + 4 * O * I;
    const float *w5 = w + 5 * O * I;

    for (int o = 0; o < O; ++o) {
        int row_base0 = o * KERNEL_COLS;
        for (int i = 0; i < I; ++i) {
            kernel[row_base0 + 0 * I + i] = w0[o * I + i];
            kernel[row_base0 + 1 * I + i] = -w1[o * I + i];
            kernel[row_base0 + 2 * I + i] = -w2[o * I + i];
            kernel[row_base0 + 3 * I + i] = -w3[o * I + i];
        }
    }

    float w0_n[O * I], w1_n[O * I], w2_n[O * I], w3_n[O * I];
    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            float s0_ = w0[o * I + i] * w0[o * I + i];
            float s1_ = w1[o * I + i] * w1[o * I + i];
            float s2_ = w2[o * I + i] * w2[o * I + i];
            float s3_ = w3[o * I + i] * w3[o * I + i];

            float norm = sqrt(s0_ + s1_ + s2_ + s3_ + 0.0001);

            w0_n[o * I + i] = w0[o * I + i] / norm;
            w1_n[o * I + i] = w1[o * I + i] / norm;
            w2_n[o * I + i] = w2[o * I + i] / norm;
            w3_n[o * I + i] = w3[o * I + i] / norm;
        }
    }

    float norm_factor = 2.0;
    float s1[O * I], s2[O * I], s3[O * I];
    float rot01[O * I], rot02[O * I], rot03[O * I], rot12[O * I], rot13[O * I], rot23[O * I];
    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            s1[o * I + i] = norm_factor * (w1_n[o * I + i] * w1_n[o * I + i]);
            s2[o * I + i] = norm_factor * (w2_n[o * I + i] * w2_n[o * I + i]);
            s3[o * I + i] = norm_factor * (w3_n[o * I + i] * w3_n[o * I + i]);

            rot01[o * I + i] = norm_factor * w0_n[o * I + i] * w1_n[o * I + i];
            rot02[o * I + i] = norm_factor * w0_n[o * I + i] * w2_n[o * I + i];
            rot03[o * I + i] = norm_factor * w0_n[o * I + i] * w3_n[o * I + i];
            rot12[o * I + i] = norm_factor * w1_n[o * I + i] * w2_n[o * I + i];
            rot13[o * I + i] = norm_factor * w1_n[o * I + i] * w3_n[o * I + i];
            rot23[o * I + i] = norm_factor * w2_n[o * I + i] * w3_n[o * I + i];
        }
    }

    for (int o = 0; o < O; ++o) {
        int row_base1 = (O + o) * KERNEL_COLS;
        int row_base2 = (2 * O + o) * KERNEL_COLS;
        int row_base3 = (3 * O + o) * KERNEL_COLS;
        for (int i = 0; i < I; ++i) {
            kernel[row_base1 + 0 * I + i] = w5[o * I + i];
            kernel[row_base1 + 1 * I + i] = w4[o * I + i] * (1.0 - (s2[o * I + i] + s3[o * I + i]));
            kernel[row_base1 + 2 * I + i] = w4[o * I + i] * (rot12[o * I + i] - rot03[o * I + i]);
            kernel[row_base1 + 3 * I + i] = w4[o * I + i] * (rot13[o * I + i] + rot02[o * I + i]);

            kernel[row_base2 + 0 * I + i] = w5[o * I + i];
            kernel[row_base2 + 1 * I + i] = w4[o * I + i] * (rot12[o * I + i] + rot03[o * I + i]);
            kernel[row_base2 + 2 * I + i] = w4[o * I + i] * (1.0 - (s1[o * I + i] + s3[o * I + i]));
            kernel[row_base2 + 3 * I + i] = w4[o * I + i] * (rot23[o * I + i] - rot01[o * I + i]);

            kernel[row_base3 + 0 * I + i] = w5[o * I + i];
            kernel[row_base3 + 1 * I + i] = w4[o * I + i] * (rot13[o * I + i] - rot02[o * I + i]);
            kernel[row_base3 + 2 * I + i] = w4[o * I + i] * (rot23[o * I + i] + rot01[o * I + i]);
            kernel[row_base3 + 3 * I + i] = w4[o * I + i] * (1.0 - (s1[o * I + i] + s2[o * I + i]));
        }
    }
}

// FLOP = O*I * 37
void _get_3d_clifford_kernel(const int I, const int O, const float *g, const float *w,
                             float *kernel) {
    const int N = 8;

    const float *w0 = w + 0 * O * I;
    const float *w1 = w + 1 * O * I;
    const float *w2 = w + 2 * O * I;
    const float *w3 = w + 3 * O * I;
    const float *w4 = w + 4 * O * I;
    const float *w5 = w + 5 * O * I;
    const float *w6 = w + 6 * O * I;
    const float *w7 = w + 7 * O * I;

    float g0 = g[0], g1 = g[1], g2 = g[2];
    float g01 = g0 * g1, g02 = g0 * g2, g12 = g1 * g2, g012 = g0 * g1 * g2;

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            int rb0 = (0 * O + o) * N * I;
            kernel[rb0 + 0 * I + i] = w0[o * I + i];
            kernel[rb0 + 1 * I + i] = g0 * w1[o * I + i];
            kernel[rb0 + 2 * I + i] = g1 * w2[o * I + i];
            kernel[rb0 + 3 * I + i] = g2 * w3[o * I + i];
            kernel[rb0 + 4 * I + i] = -g01 * w4[o * I + i];
            kernel[rb0 + 5 * I + i] = -g02 * w5[o * I + i];
            kernel[rb0 + 6 * I + i] = -g12 * w6[o * I + i];
            kernel[rb0 + 7 * I + i] = -g012 * w7[o * I + i];

            int rb1 = (1 * O + o) * N * I;
            kernel[rb1 + 0 * I + i] = w1[o * I + i];
            kernel[rb1 + 1 * I + i] = w0[o * I + i];
            kernel[rb1 + 2 * I + i] = -g1 * w4[o * I + i];
            kernel[rb1 + 3 * I + i] = -g2 * w5[o * I + i];
            kernel[rb1 + 4 * I + i] = g1 * w2[o * I + i];
            kernel[rb1 + 5 * I + i] = g2 * w3[o * I + i];
            kernel[rb1 + 6 * I + i] = -g12 * w7[o * I + i];
            kernel[rb1 + 7 * I + i] = -g12 * w6[o * I + i];

            int rb2 = (2 * O + o) * N * I;
            kernel[rb2 + 0 * I + i] = w2[o * I + i];
            kernel[rb2 + 1 * I + i] = g0 * w4[o * I + i];
            kernel[rb2 + 2 * I + i] = w0[o * I + i];
            kernel[rb2 + 3 * I + i] = -g2 * w6[o * I + i];
            kernel[rb2 + 4 * I + i] = -g0 * w1[o * I + i];
            kernel[rb2 + 5 * I + i] = g02 * w7[o * I + i];
            kernel[rb2 + 6 * I + i] = g2 * w3[o * I + i];
            kernel[rb2 + 7 * I + i] = g02 * w5[o * I + i];

            int rb3 = (3 * O + o) * N * I;
            kernel[rb3 + 0 * I + i] = w3[o * I + i];
            kernel[rb3 + 1 * I + i] = g0 * w5[o * I + i];
            kernel[rb3 + 2 * I + i] = g1 * w6[o * I + i];
            kernel[rb3 + 3 * I + i] = w0[o * I + i];
            kernel[rb3 + 4 * I + i] = -g01 * w7[o * I + i];
            kernel[rb3 + 5 * I + i] = -g0 * w1[o * I + i];
            kernel[rb3 + 6 * I + i] = -g1 * w2[o * I + i];
            kernel[rb3 + 7 * I + i] = -g01 * w4[o * I + i];

            int rb4 = (4 * O + o) * N * I;
            kernel[rb4 + 0 * I + i] = w4[o * I + i];
            kernel[rb4 + 1 * I + i] = w2[o * I + i];
            kernel[rb4 + 2 * I + i] = -w1[o * I + i];
            kernel[rb4 + 3 * I + i] = g2 * w7[o * I + i];
            kernel[rb4 + 4 * I + i] = w0[o * I + i];
            kernel[rb4 + 5 * I + i] = -g2 * w6[o * I + i];
            kernel[rb4 + 6 * I + i] = g2 * w5[o * I + i];
            kernel[rb4 + 7 * I + i] = g2 * w3[o * I + i];

            int rb5 = (5 * O + o) * N * I;
            kernel[rb5 + 0 * I + i] = w5[o * I + i];
            kernel[rb5 + 1 * I + i] = w3[o * I + i];
            kernel[rb5 + 2 * I + i] = -g1 * w7[o * I + i];
            kernel[rb5 + 3 * I + i] = -w1[o * I + i];
            kernel[rb5 + 4 * I + i] = g1 * w6[o * I + i];
            kernel[rb5 + 5 * I + i] = w0[o * I + i];
            kernel[rb5 + 6 * I + i] = -g1 * w4[o * I + i];
            kernel[rb5 + 7 * I + i] = -g1 * w2[o * I + i];

            int rb6 = (6 * O + o) * N * I;
            kernel[rb6 + 0 * I + i] = w6[o * I + i];
            kernel[rb6 + 1 * I + i] = g0 * w7[o * I + i];
            kernel[rb6 + 2 * I + i] = w3[o * I + i];
            kernel[rb6 + 3 * I + i] = -w2[o * I + i];
            kernel[rb6 + 4 * I + i] = -g0 * w5[o * I + i];
            kernel[rb6 + 5 * I + i] = g0 * w4[o * I + i];
            kernel[rb6 + 6 * I + i] = w0[o * I + i];
            kernel[rb6 + 7 * I + i] = g0 * w1[o * I + i];

            int rb7 = (7 * O + o) * N * I;
            kernel[rb7 + 0 * I + i] = w7[o * I + i];
            kernel[rb7 + 1 * I + i] = w6[o * I + i];
            kernel[rb7 + 2 * I + i] = -w5[o * I + i];
            kernel[rb7 + 3 * I + i] = w4[o * I + i];
            kernel[rb7 + 4 * I + i] = w3[o * I + i];
            kernel[rb7 + 5 * I + i] = -w2[o * I + i];
            kernel[rb7 + 6 * I + i] = w1[o * I + i];
            kernel[rb7 + 7 * I + i] = w0[o * I + i];
        }
    }
}

void _get_clifford_g3_kernel(const int I, const int O, const float *w, float *kernel) {
    const int N = 3;  // n_blades

    const float *w0 = w + 0 * O * I;
    const float *w1 = w + 1 * O * I;
    const float *w2 = w + 2 * O * I;
    const float *w3 = w + 3 * O * I;
    const float *w4 = w + 4 * O * I;
    const float *w5 = w + 5 * O * I;

    float w1_n[O * I], w2_n[O * I], w3_n[O * I], w4_n[O * I];
    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            float s1_ = w0[o * I + i] * w0[o * I + i];
            float s2_ = w1[o * I + i] * w1[o * I + i];
            float s3_ = w2[o * I + i] * w2[o * I + i];
            float s4_ = w3[o * I + i] * w3[o * I + i];

            double norm = sqrtf(s1_ + s2_ + s3_ + s4_ + 0.0001);

            w1_n[o * I + i] = w0[o * I + i] / norm;
            w2_n[o * I + i] = w1[o * I + i] / norm;
            w3_n[o * I + i] = w2[o * I + i] / norm;
            w4_n[o * I + i] = w3[o * I + i] / norm;
        }
    }

    float norm_factor = 2.0;
    float s2[O * I], s3[O * I], s4[O * I];
    float rot12[O * I], rot13[O * I], rot14[O * I], rot23[O * I], rot24[O * I], rot34[O * I];
    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            s2[o * I + i] = norm_factor * (w2_n[o * I + i] * w2_n[o * I + i]);
            s3[o * I + i] = norm_factor * (w3_n[o * I + i] * w3_n[o * I + i]);
            s4[o * I + i] = norm_factor * (w4_n[o * I + i] * w4_n[o * I + i]);

            rot12[o * I + i] = norm_factor * w1_n[o * I + i] * w2_n[o * I + i];
            rot13[o * I + i] = norm_factor * w1_n[o * I + i] * w3_n[o * I + i];
            rot14[o * I + i] = norm_factor * w1_n[o * I + i] * w4_n[o * I + i];
            rot23[o * I + i] = norm_factor * w2_n[o * I + i] * w3_n[o * I + i];
            rot24[o * I + i] = norm_factor * w2_n[o * I + i] * w4_n[o * I + i];
            rot34[o * I + i] = norm_factor * w3_n[o * I + i] * w4_n[o * I + i];
        }
    }

    for (int o = 0; o < O; ++o) {
        int row_base0 = (0 * O + o) * N * I;
        int row_base1 = (1 * O + o) * N * I;
        int row_base2 = (2 * O + o) * N * I;
        for (int i = 0; i < I; ++i) {
            kernel[row_base0 + 0 * I + i] = w4[o * I + i] * (1.0 - (s3[o * I + i] + s4[o * I + i]));
            kernel[row_base0 + 1 * I + i] = w4[o * I + i] * (rot23[o * I + i] - rot14[o * I + i]);
            kernel[row_base0 + 2 * I + i] = w4[o * I + i] * (rot24[o * I + i] + rot13[o * I + i]);

            kernel[row_base1 + 0 * I + i] = w4[o * I + i] * (rot23[o * I + i] + rot14[o * I + i]);
            kernel[row_base1 + 1 * I + i] = w4[o * I + i] * (1.0 - (s2[o * I + i] + s4[o * I + i]));
            kernel[row_base1 + 2 * I + i] = w4[o * I + i] * (rot34[o * I + i] - rot12[o * I + i]);

            kernel[row_base2 + 0 * I + i] = w4[o * I + i] * (rot24[o * I + i] - rot13[o * I + i]);
            kernel[row_base2 + 1 * I + i] = w4[o * I + i] * (rot34[o * I + i] + rot12[o * I + i]);
            kernel[row_base2 + 2 * I + i] = w4[o * I + i] * (1.0 - (s2[o * I + i] + s3[o * I + i]));
        }
    }
}
