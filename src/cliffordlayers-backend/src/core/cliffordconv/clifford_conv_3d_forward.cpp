#include "cliffordconv.h"
#include "cliffordkernels.h"

void _clifford_conv_3d_forward_baseline(const int B, const int CI, const int LI1, const int LI2,
                                        const int LI3, const int N, const int CO, const int LO1,
                                        const int LO2, const int LO3, const int K1, const int K2,
                                        const int K3, const int stride1, const int stride2,
                                        const int stride3, const int padding1, const int padding2,
                                        const int padding3, const int dilation1,
                                        const int dilation2, const int dilation3, const int groups,
                                        const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                        const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int NCI = CI * N;
    const int NCO = CO * N;

    const int NCI_group = (CI == 0) ? 0 : NCI / groups;
    const int NCO_group = (CO == 0) ? 0 : NCO / groups;

    const int x_stride_li3 = N;
    const int x_stride_li2 = LI3 * N;
    const int x_stride_li1 = LI2 * LI3 * N;
    const int x_stride_ci_base = LI1 * LI2 * LI3 * N;
    const int x_stride_b = CI * LI1 * LI2 * LI3 * N;

    const int out_stride_lo3 = N;
    const int out_stride_lo2 = LO3 * N;
    const int out_stride_lo1 = LO2 * LO3 * N;
    const int out_stride_co_base = LO1 * LO2 * LO3 * N;
    const int out_stride_b = CO * LO1 * LO2 * LO3 * N;

    const int K_kernel_stride_k3 = 1;
    const int K_kernel_stride_k2 = K3;
    const int K_kernel_stride_k1 = K2 * K3;
    const int K_vol_per_input_ch_group = K1 * K2 * K3;

    _get_3d_clifford_kernel((CI / groups) * K1 * K2 * K3, CO, g_ptr, w_ptr, kernel_ptr);

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int g_idx = 0; g_idx < groups; g_idx++) {
            for (int co_g = 0; co_g < NCO_group; co_g++) {
                const int abs_eff_out_ch_idx = g_idx * NCO_group + co_g;

                const int n_out_idx = (CO == 0) ? 0 : abs_eff_out_ch_idx / CO;
                const int co_base_idx = (CO == 0) ? 0 : abs_eff_out_ch_idx % CO;

                float bias_val = 0;
                if (bias_ptr != nullptr) {
                    bias_val = bias_ptr[abs_eff_out_ch_idx];
                }

                for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                    for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                        for (int lo3_idx = 0; lo3_idx < LO3; lo3_idx++) {
                            float current_sum = 0;
                            for (int ci_g = 0; ci_g < NCI_group; ci_g++) {
                                const int abs_eff_in_ch_idx = g_idx * NCI_group + ci_g;

                                const int n_in_idx = (CI == 0) ? 0 : abs_eff_in_ch_idx / CI;
                                const int ci_base_idx = (CI == 0) ? 0 : abs_eff_in_ch_idx % CI;

                                for (int k1_idx = 0; k1_idx < K1; k1_idx++) {
                                    for (int k2_idx = 0; k2_idx < K2; k2_idx++) {
                                        for (int k3_idx = 0; k3_idx < K3; k3_idx++) {
                                            const int li1_eff =
                                                lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                            const int li2_eff =
                                                lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                            const int li3_eff =
                                                lo3_idx * stride3 + k3_idx * dilation3 - padding3;

                                            if (li1_eff >= 0 && li1_eff < LI1 && li2_eff >= 0 &&
                                                li2_eff < LI2 && li3_eff >= 0 && li3_eff < LI3) {
                                                const int current_x_idx =
                                                    b_idx * x_stride_b +
                                                    ci_base_idx * x_stride_ci_base +
                                                    li1_eff * x_stride_li1 +
                                                    li2_eff * x_stride_li2 +
                                                    li3_eff * x_stride_li3 + n_in_idx;

                                                const int current_kernel_idx =
                                                    abs_eff_out_ch_idx * NCI_group *
                                                        K_vol_per_input_ch_group +
                                                    ci_g * K_vol_per_input_ch_group +
                                                    k1_idx * K_kernel_stride_k1 +
                                                    k2_idx * K_kernel_stride_k2 +
                                                    k3_idx * K_kernel_stride_k3;

                                                current_sum += x_ptr[current_x_idx] *
                                                               kernel_ptr[current_kernel_idx];
                                            }
                                        }
                                    }
                                }
                            }

                            const int out_write_idx =
                                b_idx * out_stride_b + co_base_idx * out_stride_co_base +
                                lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                lo3_idx * out_stride_lo3 + n_out_idx;
                            out_ptr[out_write_idx] = current_sum + bias_val;
                        }
                    }
                }
            }
        }
    }
}

void _clifford_conv_3d_forward(const int B, const int CI, const int LI1, const int LI2,
                               const int LI3, const int N, const int CO, const int LO1,
                               const int LO2, const int LO3, const int K1, const int K2,
                               const int K3, const int stride1, const int stride2,
                               const int stride3, const int padding1, const int padding2,
                               const int padding3, const int dilation1, const int dilation2,
                               const int dilation3, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr) {
    _clifford_conv_3d_forward_baseline(B, CI, LI1, LI2, LI3, N, CO, LO1, LO2, LO3, K1, K2, K3,
                                       stride1, stride2, stride3, padding1, padding2, padding3,
                                       dilation1, dilation2, dilation3, groups, x_ptr, w_ptr, g_ptr,
                                       bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string,f_signature_clifford_conv_3d_forward> map_clifford_conv_3d_forward={
    {"baseline", _clifford_conv_3d_forward_baseline},
};
