#include <algorithm>
#include <cstring>

#include "cliffordg3conv.h"
#include "cliffordkernels.h"

void _clifford_g3_conv_2d_trans_forward_baseline(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *bias_ptr,
    float *kernel_ptr, float *out_ptr) {
    const int NCI = CI * N;
    const int NCO = CO * N;

    const int NCO_group = NCO / groups;
    const int NCI_group = NCI / groups;

    _get_clifford_g3_kernel((CI / groups) * K1 * K2, CO, w_ptr, kernel_ptr);

    size_t total = (size_t)B * NCO * LO1 * LO2;
    memset(out_ptr, 0, total * sizeof(float));

    for (int b = 0; b < B; ++b) {
        for (int g = 0; g < groups; ++g) {
            int in_start = g * NCI_group;
            int out_start = g * NCO_group;

            for (int ci = 0; ci < NCI_group; ++ci) {
                int global_ci = in_start + ci;
                for (int hi = 0; hi < LI1; ++hi) {
                    for (int wi = 0; wi < LI2; ++wi) {
                        float val = x_ptr[((b * NCI + global_ci) * LI1 + hi) * LI2 + wi];
                        if (val == 0.f) continue;

                        int h0 = hi * stride1 - padding1;
                        int w0 = wi * stride2 - padding2;

                        for (int kh = 0; kh < K1; ++kh) {
                            int ho = h0 + kh * dilation1;
                            for (int kw = 0; kw < K2; ++kw) {
                                int wo = w0 + kw * dilation2;

                                for (int co = 0; co < NCO_group; ++co) {
                                    float w =
                                        kernel_ptr[((global_ci * NCO_group + co) * K1 + kh) * K2 +
                                                   kw];
                                    float *out_elem =
                                        &out_ptr[((b * NCO + (out_start + co)) * LO1 + ho) * LO2 +
                                                 wo];
                                    *out_elem += val * w;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Add bias
    if (bias_ptr) {
        for (int b = 0; b < B; ++b) {
            for (int co = 0; co < NCO; ++co) {
                float bias = bias_ptr[co];
                for (int h = 0; h < LO1; ++h) {
                    for (int w = 0; w < LO2; ++w) {
                        out_ptr[((b * NCO + co) * LO1 + h) * LO2 + w] += bias;
                    }
                }
            }
        }
    }
}

void _clifford_g3_conv_2d_trans_forward(const int B, const int CI, const int LI1, const int LI2,
                                        const int N, const int CO, const int LO1, const int LO2,
                                        const int K1, const int K2, const int stride1,
                                        const int stride2, const int padding1, const int padding2,
                                        const int dilation1, const int dilation2, const int groups,
                                        const float *x_ptr, const float *w_ptr,
                                        const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_g3_conv_2d_trans_forward_baseline(
        B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2, padding1, padding2, dilation1,
        dilation2, groups, x_ptr, w_ptr, bias_ptr, kernel_ptr, out_ptr);
}
