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
