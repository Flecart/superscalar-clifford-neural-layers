#include "cliffordlinear.h"

// FLOP = bach_size * n_blades*in_channels  * out_channels * 2
void _clifford_linear_forward(const float *input, const float *kernel, float *output,
                              int in_channels, int out_channels, int batch_size, int n_blades,
                              const float *bias) {
    const int N = n_blades;  // same as n_blades.
    const int I = in_channels;

    const int FEATURES_IN = N * I;
    const int FEATURES_OUT = out_channels;

    //    Perform the matrix multiplication: output_flat = input_flat @ kernel^T
    //    + bias_flat input_flat: (B, channels, blades), but computations hould
    //    be done on the transpose kernel:     (FEATURES_OUT, FEATURES_IN)
    //    bias_flat:  (FEATURES_OUT)
    //    output_flat:(B, FEATURES_OUT)

    for (int b = 0; b < batch_size; ++b) {
        const float *current_input_batch = &input[b * FEATURES_IN];
        float *current_output_batch = &output[b * FEATURES_OUT];

        for (int j = 0; j < FEATURES_OUT; ++j) {
            float sum = 0.0f;

            for (int k = 0; k < FEATURES_IN; ++k) {
                float kernel_val = kernel[(long)j * FEATURES_IN + k];
                float input_val =
                    current_input_batch[(k % I) * N + (k / I)];  // ATTENTION: it is not rare
                                                                 // that N is a power of two,
                                                                 // not much cache friendly,
                                                                 // optimize this later.
                sum += input_val * kernel_val;
            }

            if (bias != nullptr) {
                sum += bias[j];
            }

            current_output_batch[j] = sum;
        }
    }
}

void _clifford_linear_1d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    // Compute kernel
    for (int o = 0; o < O; o++) {
        for (int i = 0; i < I; i++) {
            kernel_ptr[o * N * I + i] = w_ptr[0 * O * I + o * I + i];
            kernel_ptr[o * N * I + (I + i)] = g_ptr[0] * w_ptr[1 * O * I + o * I + i];
        }

        for (int i = 0; i < I; ++i) {
            kernel_ptr[(O + o) * N * I + i] = w_ptr[1 * O * I + o * I + i];
            kernel_ptr[(O + o) * N * I + (I + i)] = w_ptr[0 * O * I + o * I + i];
        }
    }

    // Compute forward pass
    for (int b = 0; b < B; b++) {
        const float *current_x_ptr = &x_ptr[b * N * I];
        float *current_out_ptr = &out_ptr[b * N * O];
        for (int n = 0; n < N; n++) {
            for (int i = 0; i < O; i++) {
                float accumulator = 0.0f;
                for (int j = 0; j < N * I; j++) {
                    accumulator +=
                        kernel_ptr[N * I * (n * O + i) + j] * current_x_ptr[(j % I) * N + (j / I)];
                }
                if (bias_ptr != nullptr) {
                    accumulator += bias_ptr[n * O + i];
                }
                current_out_ptr[N * i + n] = accumulator;
            }
        }
    }
}

void _clifford_linear_2d_forward(const int B, const int I, const int N /* = 4*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    // Compute kernel
    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;
    float g0 = g_ptr[0];
    float g1 = g_ptr[1];

    for (int o = 0; o < O; ++o) {
        int row_base0 = o * N * I;
        int row_base1 = (O + o) * N * I;
        int row_base2 = (2 * O + o) * N * I;
        int row_base3 = (3 * O + o) * N * I;

        for (int i = 0; i < I; ++i) {
            kernel_ptr[row_base0 + 0 * I + i] = w0[o * I + i];
            kernel_ptr[row_base0 + 1 * I + i] = g0 * w1[o * I + i];
            kernel_ptr[row_base0 + 2 * I + i] = g1 * w2[o * I + i];
            kernel_ptr[row_base0 + 3 * I + i] = -g0 * g1 * w3[o * I + i];

            kernel_ptr[row_base1 + 0 * I + i] = w1[o * I + i];
            kernel_ptr[row_base1 + 1 * I + i] = w0[o * I + i];
            kernel_ptr[row_base1 + 2 * I + i] = -g1 * w3[o * I + i];
            kernel_ptr[row_base1 + 3 * I + i] = g1 * w2[o * I + i];

            kernel_ptr[row_base2 + 0 * I + i] = w2[o * I + i];
            kernel_ptr[row_base2 + 1 * I + i] = g0 * w3[o * I + i];
            kernel_ptr[row_base2 + 2 * I + i] = w0[o * I + i];
            kernel_ptr[row_base2 + 3 * I + i] = -g0 * w1[o * I + i];

            kernel_ptr[row_base3 + 0 * I + i] = w3[o * I + i];
            kernel_ptr[row_base3 + 1 * I + i] = w2[o * I + i];
            kernel_ptr[row_base3 + 2 * I + i] = -w1[o * I + i];
            kernel_ptr[row_base3 + 3 * I + i] = w0[o * I + i];
        }
    }

    // Compute forward pass
    for (int b = 0; b < B; b++) {
        const float *current_x_ptr = &x_ptr[b * N * I];
        float *current_out_ptr = &out_ptr[b * N * O];
        for (int n = 0; n < N; n++) {
            for (int i = 0; i < O; i++) {
                float accumulator = 0.0f;
                for (int j = 0; j < N * I; j++) {
                    accumulator +=
                        kernel_ptr[N * I * (n * O + i) + j] * current_x_ptr[(j % I) * N + (j / I)];
                }
                if (bias_ptr != nullptr) {
                    accumulator += bias_ptr[n * O + i];
                }
                current_out_ptr[N * i + n] = accumulator;
            }
        }
    }
}
