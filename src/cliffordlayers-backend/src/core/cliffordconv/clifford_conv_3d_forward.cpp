#include "cliffordconv.h"

void _clifford_conv_3d_forward_baseline(const float *input, const float *kernel_ptr,
                                        const float *bias_ptr, int stride1, int stride2,
                                        int stride3, int padding1, int padding2, int padding3,
                                        int dilation1, int dilation2, int dilation3, int groups,
                                        int CI, int CO, int LO1, int LO2, int LO3, int LI1, int LI2,
                                        int LI3, int K1, int K2, int K3, int B, float *output_ptr) {
    int CI_group = CI / groups;
    int CO_group = CO / groups;

    for (int b = 0; b < B; b++) {
        for (int g = 0; g < groups; g++) {
            for (int co = 0; co < CO_group; co++) {
                float bias = 0;
                if (bias_ptr != nullptr) {
                    bias = bias_ptr[g * CO_group + co];
                }

                for (int lo1 = 0; lo1 < LO1; lo1++) {
                    for (int lo2 = 0; lo2 < LO2; lo2++) {
                        for (int lo3 = 0; lo3 < LO3; lo3++) {
                            float sum = 0;
                            for (int ci = 0; ci < CI_group; ci++) {
                                for (int k1 = 0; k1 < K1; k1++) {
                                    for (int k2 = 0; k2 < K2; k2++) {
                                        for (int k3 = 0; k3 < K3; k3++) {
                                            int li1 = lo1 * stride1 + k1 * dilation1 - padding1;
                                            int li2 = lo2 * stride2 + k2 * dilation2 - padding2;
                                            int li3 = lo3 * stride3 + k3 * dilation3 - padding3;
                                            if (li1 >= 0 && li1 < LI1 && li2 >= 0 && li2 < LI2 &&
                                                li3 >= 0 && li3 < LI3) {
                                                sum += input[b * CI * LI1 * LI2 * LI3 +
                                                             (g * CI_group + ci) * LI1 * LI2 * LI3 +
                                                             li1 * LI2 * LI3 + li2 * LI3 + li3] *
                                                       kernel_ptr[(g * CO_group + co) * CI_group *
                                                                      K1 * K2 * K3 +
                                                                  ci * K1 * K2 * K3 + k1 * K2 * K3 +
                                                                  k2 * K3 + k3];
                                            }
                                        }
                                    }
                                }
                            }
                            int write_idx = b * CO * LO1 * LO2 * LO3 +
                                            (g * CO_group + co) * LO1 * LO2 * LO3 +
                                            lo1 * LO2 * LO3 + lo2 * LO3 + lo3;
                            output_ptr[write_idx] = sum + bias;
                        }
                    }
                }
            }
        }
    }
}
void _clifford_conv_3d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride1, int stride2, int stride3, int padding1, int padding2,
                               int padding3, int dilation1, int dilation2, int dilation3,
                               int groups, int CI, int CO, int LO1, int LO2, int LO3, int LI1,
                               int LI2, int LI3, int K1, int K2, int K3, int B, float *output_ptr) {
    _clifford_conv_3d_forward_baseline(input, kernel_ptr, bias_ptr, stride1, stride2, stride3,
                                       padding1, padding2, padding3, dilation1, dilation2,
                                       dilation3, groups, CI, CO, LO1, LO2, LO3, LI1, LI2, LI3, K1,
                                       K2, K3, B, output_ptr);
}
