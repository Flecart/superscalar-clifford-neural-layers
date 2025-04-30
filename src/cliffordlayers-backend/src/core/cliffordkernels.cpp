#include "cliffordkernels.h"

// FLOPS = O*I
void _get_1d_clifford_kernel(const int I, const int O, const float *g, const float *w,
                             float *kernel) {
    const int N = 2;
    const int KERNEL_COLS = N * I;

    // Equivalent to:
    // k0 = torch::cat({w[0], g[0] * w[1]}, 1);
    // k1 = torch::cat({w[1], w[0]}, 1);
    // k = torch::cat({k0, k1}, 0);

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            kernel[o * KERNEL_COLS + i] = w[0 * O * I + o * I + i];
            kernel[o * KERNEL_COLS + (I + i)] = g[0] * w[1 * O * I + o * I + i];
        }

        for (int i = 0; i < I; ++i) {
            kernel[(O + o) * KERNEL_COLS + i] = w[1 * O * I + o * I + i];
            kernel[(O + o) * KERNEL_COLS + (I + i)] = w[0 * O * I + o * I + i];
        }
    }
}

// FLOP = O*I * 8
void _get_2d_clifford_kernel(const int I, const int O, const float *g, const float *w,
                             float *kernel) {
    const int N = 4;  // n_blades
    const int KERNEL_COLS = N * I;

    const float *w0 = w + 0 * O * I;
    const float *w1 = w + 1 * O * I;
    const float *w2 = w + 2 * O * I;
    const float *w3 = w + 3 * O * I;
    float g0 = g[0];
    float g1 = g[1];

    // Equivalent to:
    // k0 = torch.cat([w[0], g[0] * w[1], g[1] *
    //                w[2], -g[0] * g[1] * w[3]], dim=1)
    // k1 = torch.cat([w[1], w[0], -g[1] * w[3], g[1] * w[2]], dim=1)
    // k2 = torch.cat([w[2], g[0] * w[3], w[0], -g[0] * w[1]], dim=1)
    // k3 = torch.cat([w[3], w[2], -w[1], w[0]], dim=1)
    // k = torch.cat([k0, k1, k2, k3], dim=0)

    for (int o = 0; o < O; ++o) {
        int row_base0 = o * KERNEL_COLS;
        int row_base1 = (O + o) * KERNEL_COLS;
        int row_base2 = (2 * O + o) * KERNEL_COLS;
        int row_base3 = (3 * O + o) * KERNEL_COLS;

        for (int i = 0; i < I; ++i) {
            kernel[row_base0 + 0 * I + i] = w0[o * I + i];
            kernel[row_base0 + 1 * I + i] = g0 * w1[o * I + i];
            kernel[row_base0 + 2 * I + i] = g1 * w2[o * I + i];
            kernel[row_base0 + 3 * I + i] = -g0 * g1 * w3[o * I + i];

            kernel[row_base1 + 0 * I + i] = w1[o * I + i];
            kernel[row_base1 + 1 * I + i] = w0[o * I + i];
            kernel[row_base1 + 2 * I + i] = -g1 * w3[o * I + i];
            kernel[row_base1 + 3 * I + i] = g1 * w2[o * I + i];

            kernel[row_base2 + 0 * I + i] = w2[o * I + i];
            kernel[row_base2 + 1 * I + i] = g0 * w3[o * I + i];
            kernel[row_base2 + 2 * I + i] = w0[o * I + i];
            kernel[row_base2 + 3 * I + i] = -g0 * w1[o * I + i];

            kernel[row_base3 + 0 * I + i] = w3[o * I + i];
            kernel[row_base3 + 1 * I + i] = w2[o * I + i];
            kernel[row_base3 + 2 * I + i] = -w1[o * I + i];
            kernel[row_base3 + 3 * I + i] = w0[o * I + i];
        }
    }
}

// FLOP = O*I * 37
void _get_3d_clifford_kernel(const int I, const int O, const float *g, const float *w,
                             float *kernel) {
    const int N = 8;
    const int KERNEL_COLS = N * I;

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
            int oi = o * I + i;

            int rb0 = (0 * O + o) * KERNEL_COLS;
            kernel[rb0 + 0 * I + i] = w0[oi];
            kernel[rb0 + 1 * I + i] = g0 * w1[oi];
            kernel[rb0 + 2 * I + i] = g1 * w2[oi];
            kernel[rb0 + 3 * I + i] = g2 * w3[oi];
            kernel[rb0 + 4 * I + i] = -g01 * w4[oi];
            kernel[rb0 + 5 * I + i] = -g02 * w5[oi];
            kernel[rb0 + 6 * I + i] = -g12 * w6[oi];
            kernel[rb0 + 7 * I + i] = -g012 * w7[oi];

            int rb1 = (1 * O + o) * KERNEL_COLS;
            kernel[rb1 + 0 * I + i] = w1[oi];
            kernel[rb1 + 1 * I + i] = w0[oi];
            kernel[rb1 + 2 * I + i] = -g1 * w4[oi];
            kernel[rb1 + 3 * I + i] = -g2 * w5[oi];
            kernel[rb1 + 4 * I + i] = g1 * w2[oi];
            kernel[rb1 + 5 * I + i] = g2 * w3[oi];
            kernel[rb1 + 6 * I + i] = -g12 * w7[oi];
            kernel[rb1 + 7 * I + i] = -g12 * w6[oi];

            int rb2 = (2 * O + o) * KERNEL_COLS;
            kernel[rb2 + 0 * I + i] = w2[oi];
            kernel[rb2 + 1 * I + i] = g0 * w4[oi];
            kernel[rb2 + 2 * I + i] = w0[oi];
            kernel[rb2 + 3 * I + i] = -g2 * w6[oi];
            kernel[rb2 + 4 * I + i] = -g0 * w1[oi];
            kernel[rb2 + 5 * I + i] = g02 * w7[oi];
            kernel[rb2 + 6 * I + i] = g2 * w3[oi];
            kernel[rb2 + 7 * I + i] = g02 * w5[oi];

            int rb3 = (3 * O + o) * KERNEL_COLS;
            kernel[rb3 + 0 * I + i] = w3[oi];
            kernel[rb3 + 1 * I + i] = g0 * w5[oi];
            kernel[rb3 + 2 * I + i] = g1 * w6[oi];
            kernel[rb3 + 3 * I + i] = w0[oi];
            kernel[rb3 + 4 * I + i] = -g01 * w7[oi];
            kernel[rb3 + 5 * I + i] = -g0 * w1[oi];
            kernel[rb3 + 6 * I + i] = -g1 * w2[oi];
            kernel[rb3 + 7 * I + i] = -g01 * w4[oi];

            int rb4 = (4 * O + o) * KERNEL_COLS;
            kernel[rb4 + 0 * I + i] = w4[oi];
            kernel[rb4 + 1 * I + i] = w2[oi];
            kernel[rb4 + 2 * I + i] = -w1[oi];
            kernel[rb4 + 3 * I + i] = g2 * w7[oi];
            kernel[rb4 + 4 * I + i] = w0[oi];
            kernel[rb4 + 5 * I + i] = -g2 * w6[oi];
            kernel[rb4 + 6 * I + i] = g2 * w5[oi];
            kernel[rb4 + 7 * I + i] = g2 * w3[oi];

            int rb5 = (5 * O + o) * KERNEL_COLS;
            kernel[rb5 + 0 * I + i] = w5[oi];
            kernel[rb5 + 1 * I + i] = w3[oi];
            kernel[rb5 + 2 * I + i] = -g1 * w7[oi];
            kernel[rb5 + 3 * I + i] = -w1[oi];
            kernel[rb5 + 4 * I + i] = g1 * w6[oi];
            kernel[rb5 + 5 * I + i] = w0[oi];
            kernel[rb5 + 6 * I + i] = -g1 * w4[oi];
            kernel[rb5 + 7 * I + i] = -g1 * w2[oi];

            int rb6 = (6 * O + o) * KERNEL_COLS;
            kernel[rb6 + 0 * I + i] = w6[oi];
            kernel[rb6 + 1 * I + i] = g0 * w7[oi];
            kernel[rb6 + 2 * I + i] = w3[oi];
            kernel[rb6 + 3 * I + i] = -w2[oi];
            kernel[rb6 + 4 * I + i] = -g0 * w5[oi];
            kernel[rb6 + 5 * I + i] = g0 * w4[oi];
            kernel[rb6 + 6 * I + i] = w0[oi];
            kernel[rb6 + 7 * I + i] = g0 * w1[oi];

            int rb7 = (7 * O + o) * KERNEL_COLS;
            kernel[rb7 + 0 * I + i] = w7[oi];
            kernel[rb7 + 1 * I + i] = w6[oi];
            kernel[rb7 + 2 * I + i] = -w5[oi];
            kernel[rb7 + 3 * I + i] = w4[oi];
            kernel[rb7 + 4 * I + i] = w3[oi];
            kernel[rb7 + 5 * I + i] = -w2[oi];
            kernel[rb7 + 6 * I + i] = w1[oi];
            kernel[rb7 + 7 * I + i] = w0[oi];
        }
    }
}
