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
        for (int i = 0; i < O; i++) {
            float accumulator1 = 0.0f;
            float accumulator2 = 0.0f;
            for (int j = 0; j < N * I; j++) {
                accumulator1 += kernel_ptr[N * I * i + j] * current_x_ptr[(j % I) * N + (j / I)];
                accumulator2 +=
                    kernel_ptr[N * I * (O + i) + j] * current_x_ptr[(j % I) * N + (j / I)];
            }
            if (bias_ptr != nullptr) {
                accumulator1 += bias_ptr[i];
                accumulator2 += bias_ptr[O + i];
            }
            current_out_ptr[N * i] = accumulator1;
            current_out_ptr[N * i + 1] = accumulator2;
        }
    }
}
