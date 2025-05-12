#include "cliffordconv.h"
#include "cliffordkernels.h"

void _clifford_conv_2d_forward_baseline(const int B, const int CI, const int LI1, const int LI2,
                                        const int N, const int CO, const int LO1, const int LO2,
                                        const int K1, const int K2, const int stride1,
                                        const int stride2, const int padding1, const int padding2,
                                        const int dilation1, const int dilation2, const int groups,
                                        const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                        const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int NCI = CI * N;
    const int NCO = CO * N;

    const int NCI_group = NCI / groups;
    const int NCO_group = NCO / groups;

    const int x_stride_li2 = N;
    const int x_stride_li1 = LI2 * N;
    const int x_stride_ci_base = LI1 * LI2 * N;
    const int x_stride_b = CI * LI1 * LI2 * N;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = LO2 * N;
    const int out_stride_co_base = LO1 * LO2 * N;
    const int out_stride_b = CO * LO1 * LO2 * N;

    _get_2d_clifford_kernel((CI / groups) * K1 * K2, CO, g_ptr, w_ptr, kernel_ptr);

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int g_idx = 0; g_idx < groups; g_idx++) {
            for (int co_kernel_g = 0; co_kernel_g < NCO_group; co_kernel_g++) {
                int abs_kernel_out_ch_idx = g_idx * NCO_group + co_kernel_g;

                int n_out_idx = abs_kernel_out_ch_idx / CO;
                int co_base_idx = abs_kernel_out_ch_idx % CO;

                float bias_val = 0;
                if (bias_ptr != nullptr) {
                    bias_val = bias_ptr[abs_kernel_out_ch_idx];
                }

                for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                    for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                        float sum = 0;
                        for (int ci_kernel_g = 0; ci_kernel_g < NCI_group; ci_kernel_g++) {
                            int abs_kernel_in_ch_idx = g_idx * NCI_group + ci_kernel_g;

                            int n_in_idx = abs_kernel_in_ch_idx / CI;
                            int ci_base_idx = abs_kernel_in_ch_idx % CI;

                            for (int k1_idx = 0; k1_idx < K1; k1_idx++) {
                                for (int k2_idx = 0; k2_idx < K2; k2_idx++) {
                                    int li1_eff = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                    int li2_eff = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                    if (li1_eff >= 0 && li1_eff < LI1 && li2_eff >= 0 &&
                                        li2_eff < LI2) {
                                        int current_x_idx = b_idx * x_stride_b +
                                                            ci_base_idx * x_stride_ci_base +
                                                            li1_eff * x_stride_li1 +
                                                            li2_eff * x_stride_li2 + n_in_idx;

                                        int current_kernel_idx =
                                            abs_kernel_out_ch_idx * NCI_group * K1 * K2 +
                                            ci_kernel_g * K1 * K2 + k1_idx * K2 + k2_idx;

                                        sum +=
                                            x_ptr[current_x_idx] * kernel_ptr[current_kernel_idx];
                                    }
                                }
                            }
                        }

                        int out_write_idx =
                            b_idx * out_stride_b + co_base_idx * out_stride_co_base +
                            lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 + n_out_idx;
                        out_ptr[out_write_idx] = sum + bias_val;
                    }
                }
            }
        }
    }
}

void _clifford_conv_2d_forward(const int B, const int CI, const int LI1, const int LI2, const int N,
                               const int CO, const int LO1, const int LO2, const int K1,
                               const int K2, const int stride1, const int stride2,
                               const int padding1, const int padding2, const int dilation1,
                               const int dilation2, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr) {
    _clifford_conv_2d_forward_baseline(B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2,
                                       padding1, padding2, dilation1, dilation2, groups, x_ptr,
                                       w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string,f_signature_clifford_conv_2d_forward> map_clifford_conv_2d_forward={
    {"baseline", _clifford_conv_2d_forward_baseline},
};
