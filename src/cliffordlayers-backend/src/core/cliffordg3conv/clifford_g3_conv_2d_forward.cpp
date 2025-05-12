#include "cliffordg3conv.h"
#include "cliffordkernels.h"

void _clifford_g3_conv_2d_forward_baseline(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *bias_ptr,
    float *kernel_ptr, float *out_ptr) {
    const int NCI = CI * N;
    const int NCO = CO * N;

    const int NCI_group = NCI / groups;
    const int NCO_group = NCO / groups;

    _get_clifford_g3_kernel((CI / groups) * K1 * K2, CO, w_ptr, kernel_ptr);

    for (int b = 0; b < B; b++) {
        for (int g = 0; g < groups; g++) {
            for (int co = 0; co < NCO_group; co++) {
                float bias = 0;
                if (bias_ptr != nullptr) {
                    bias = bias_ptr[g * NCO_group + co];
                }

                for (int lo1 = 0; lo1 < LO1; lo1++) {
                    for (int lo2 = 0; lo2 < LO2; lo2++) {
                        float sum = 0;
                        for (int ci = 0; ci < NCI_group; ci++) {
                            for (int k1 = 0; k1 < K1; k1++) {
                                for (int k2 = 0; k2 < K2; k2++) {
                                    int li1 = lo1 * stride1 + k1 * dilation1 - padding1;
                                    int li2 = lo2 * stride2 + k2 * dilation2 - padding2;
                                    if (li1 >= 0 && li1 < LI1 && li2 >= 0 && li2 < LI2) {
                                        sum +=
                                            x_ptr[b * NCI * LI1 * LI2 +
                                                  (g * NCI_group + ci) * LI1 * LI2 + li1 * LI2 +
                                                  li2] *
                                            kernel_ptr[(g * NCO_group + co) * NCI_group * K1 * K2 +
                                                       ci * K1 * K2 + k1 * K2 + k2];
                                    }
                                }
                            }
                        }
                        int write_idx = b * NCO * LO1 * LO2 + (g * NCO_group + co) * LO1 * LO2 +
                                        lo1 * LO2 + lo2;
                        out_ptr[write_idx] = sum + bias;
                    }
                }
            }
        }
    }
}

void _clifford_g3_conv_2d_forward(const int B, const int CI, const int LI1, const int LI2,
                                  const int N, const int CO, const int LO1, const int LO2,
                                  const int K1, const int K2, const int stride1, const int stride2,
                                  const int padding1, const int padding2, const int dilation1,
                                  const int dilation2, const int groups, const float *x_ptr,
                                  const float *w_ptr, const float *bias_ptr, float *kernel_ptr,
                                  float *out_ptr) {
    _clifford_g3_conv_2d_forward_baseline(B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1,
                                          stride2, padding1, padding2, dilation1, dilation2, groups,
                                          x_ptr, w_ptr, bias_ptr, kernel_ptr, out_ptr);
}
