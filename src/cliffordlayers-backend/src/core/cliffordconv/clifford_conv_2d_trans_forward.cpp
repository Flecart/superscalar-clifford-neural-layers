// tests: test_gcan_layers
// 2D convolutional layer where the features are vectors in G3.

// CliffordG3Conv2d::forward

#include <algorithm>

#include "cliffordconv.h"

void *_clifford_conv_2d_trans_forward_base(const float *input, const float *kernel_ptr,
                                           const float *bias_ptr, int stride1, int stride2,
                                           int padding1, int padding2, int dilation1, int dilation2,
                                           int groups, int CI, int CO, int LO1, int LO2, int LI1,
                                           int LI2, int K1, int K2, int B, float *output_ptr) {
    // Calculate dimensions for groups
    int CO_group = CO / groups;
    int CI_group = CI / groups;

    // Initialize output with zeros
    for (int i = 0; i < B * CO * LO1 * LO2; i++) {
        output_ptr[i] = 0.0f;
    }

    // Add bias if provided
    if (bias_ptr != nullptr) {
        for (int b = 0; b < B; b++) {
            for (int co = 0; co < CO; co++) {
                float bias_val = bias_ptr[co];
                for (int lo1 = 0; lo1 < LO1; lo1++) {
                    for (int lo2 = 0; lo2 < LO2; lo2++) {
                        int out_idx = b * CO * LO1 * LO2 + co * LO1 * LO2 + lo1 * LO2 + lo2;
                        output_ptr[out_idx] = bias_val;
                    }
                }
            }
        }
    }

    // Perform transposed convolution
    for (int b = 0; b < B; b++) {
        for (int g = 0; g < groups; g++) {
            for (int ci = 0; ci < CI_group; ci++) {
                for (int co = 0; co < CO_group; co++) {
                    for (int li1 = 0; li1 < LI1; li1++) {
                        for (int li2 = 0; li2 < LI2; li2++) {
                            // Get input value
                            float input_val =
                                input[b * CI * LI1 * LI2 + (g * CI_group + ci) * LI1 * LI2 +
                                      li1 * LI2 + li2];

                            // Iterate over kernel dimensions
                            for (int k1 = 0; k1 < K1; k1++) {
                                for (int k2 = 0; k2 < K2; k2++) {
                                    // Calculate output position
                                    // For transposed conv: output_pos = stride * input_pos -
                                    // padding + k * dilation + output_padding
                                    int lo1_start = li1 * stride1 - padding1 + k1 * dilation1;
                                    int lo2_start = li2 * stride2 - padding2 + k2 * dilation2;

                                    // Check if output position is valid
                                    if (lo1_start >= 0 && lo1_start < LO1 && lo2_start >= 0 &&
                                        lo2_start < LO2) {
                                        // Get kernel value (with reversed indices for transposed
                                        // conv)
                                        float kernel_val =
                                            kernel_ptr[(g * CO_group + co) * CI_group * K1 * K2 +
                                                       ci * K1 * K2 + (K1 - 1 - k1) * K2 +
                                                       (K2 - 1 - k2)];

                                        // Get output index
                                        int out_idx = b * CO * LO1 * LO2 +
                                                      (g * CO_group + co) * LO1 * LO2 +
                                                      lo1_start * LO2 + lo2_start;

                                        // Add contribution to output
                                        output_ptr[out_idx] += input_val * kernel_val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void _clifford_conv_2d_trans_forward(const float *input, const float *kernel_ptr,
                                     const float *bias_ptr, int stride1, int stride2, int padding1,
                                     int padding2, int dilation1, int dilation2, int groups, int CI,
                                     int CO, int LO1, int LO2, int LI1, int LI2, int K1, int K2,
                                     int B, float *output_ptr) {
    _clifford_conv_2d_trans_forward_base(input, kernel_ptr, bias_ptr, stride1, stride2, padding1,
                                         padding2, dilation1, dilation2, groups, CI, CO, LO1, LO2,
                                         LI1, LI2, K1, K2, B, output_ptr);
}
