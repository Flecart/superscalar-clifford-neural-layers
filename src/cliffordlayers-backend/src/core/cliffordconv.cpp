void _clifford_conv_1d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride, int padding, int dilation, int groups, int CI, int CO,
                               int LO, int LI, int K, int B, float *output_ptr) {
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

void _clifford_conv_2d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride1, int stride2, int padding1, int padding2, int dilation1,
                               int dilation2, int groups, int CI, int CO, int LO1, int LO2, int LI1,
                               int LI2, int K1, int K2, int B, float *output_ptr) {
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
                        float sum = 0;
                        for (int ci = 0; ci < CI_group; ci++) {
                            for (int k1 = 0; k1 < K1; k1++) {
                                for (int k2 = 0; k2 < K2; k2++) {
                                    int li1 = lo1 * stride1 + k1 * dilation1 - padding1;
                                    int li2 = lo2 * stride2 + k2 * dilation2 - padding2;
                                    if (li1 >= 0 && li1 < LI1 && li2 >= 0 && li2 < LI2) {
                                        sum += input[b * CI * LI1 * LI2 +
                                                     (g * CI_group + ci) * LI1 * LI2 + li1 * LI2 +
                                                     li2] *
                                               kernel_ptr[(g * CO_group + co) * CI_group * K1 * K2 +
                                                          ci * K1 * K2 + k1 * K2 + k2];
                                    }
                                }
                            }
                        }
                        int write_idx =
                            b * CO * LO1 * LO2 + (g * CO_group + co) * LO1 * LO2 + lo1 * LO2 + lo2;
                        output_ptr[write_idx] = sum + bias;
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
