#include "cliffordconv.h"

void _clifford_conv_1d_forward_baseline(const float *input, const float *kernel_ptr,
                                        const float *bias_ptr, int stride, int padding,
                                        int dilation, int groups, int CI, int CO, int LO, int LI,
                                        int K, int B, float *output_ptr) {
    // we assume that c in and out are divisible by groups

    int CI_group = CI / groups;
    int CO_group = CO / groups;

    for (int b = 0; b < B; b++) {
        for (int g = 0; g < groups; g++) {
            // now it is basically implementing the 1d convolution with those groups
            for (int co = 0; co < CO_group; co++) {
                float bias = 0;
                if (bias_ptr != nullptr) {
                    bias = bias_ptr[g * CO_group + co];
                }

                for (int lo = 0; lo < LO; lo++) {
                    float sum = 0;
                    for (int ci = 0; ci < CI_group; ci++) {
                        for (int k = 0; k < K; k++) {
                            int li = lo * stride + k * dilation - padding;
                            if (li >= 0 && li < LI) {
                                sum += input[b * CI * LI + (g * CI_group + ci) * LI + li] *
                                       kernel_ptr[(g * CO_group + co) * CI_group * K + ci * K + k];
                            }
                        }
                    }
                    int write_idx = b * CO * LO + (g * CO_group + co) * LO + lo;
                    output_ptr[write_idx] = sum + bias;
                }
            }
        }
    }
}

void _clifford_conv_1d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride, int padding, int dilation, int groups, int CI, int CO,
                               int LO, int LI, int K, int B, float *output_ptr) {
    _clifford_conv_1d_forward_baseline(input, kernel_ptr, bias_ptr, stride, padding, dilation,
                                       groups, CI, CO, LO, LI, K, B, output_ptr);
}
