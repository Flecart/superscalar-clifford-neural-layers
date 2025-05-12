#include "cliffordconv.h"
#include "cliffordkernels.h"

void _clifford_conv_1d_forward_baseline(const int B, const int CI, const int LI, const int N,
                                        const int CO, const int LO, const int K, const int stride,
                                        const int padding, const int dilation, const int groups,
                                        const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                        const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int NCI = N * CI;
    const int NCO = N * CO;

    const int NCI_group = NCI / groups;
    const int NCO_group = NCO / groups;

    const int x_stride_li = N;
    const int x_stride_ci_base = LI * N;
    const int x_stride_b = CI * LI * N;

    const int out_stride_lo = N;
    const int out_stride_co_base = LO * N;
    const int out_stride_b = CO * LO * N;

    _get_1d_clifford_kernel((CI / groups) * K, CO, g_ptr, w_ptr, kernel_ptr);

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

                for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                    float sum = 0;
                    for (int ci_kernel_g = 0; ci_kernel_g < NCI_group; ci_kernel_g++) {
                        int abs_kernel_in_ch_idx = g_idx * NCI_group + ci_kernel_g;

                        int n_in_idx = abs_kernel_in_ch_idx / CI;
                        int ci_base_idx = abs_kernel_in_ch_idx % CI;

                        for (int k_idx = 0; k_idx < K; k_idx++) {
                            int li_eff = lo_idx * stride + k_idx * dilation - padding;

                            if (li_eff >= 0 && li_eff < LI) {
                                int current_x_idx = b_idx * x_stride_b +
                                                    ci_base_idx * x_stride_ci_base +
                                                    li_eff * x_stride_li + n_in_idx;

                                int current_kernel_idx =
                                    (int)abs_kernel_out_ch_idx * NCI_group * K +
                                    (int)ci_kernel_g * K + k_idx;

                                sum += x_ptr[current_x_idx] * kernel_ptr[current_kernel_idx];
                            }
                        }
                    }
                    int out_write_idx = (int)b_idx * out_stride_b +
                                        (int)co_base_idx * out_stride_co_base +
                                        (int)lo_idx * out_stride_lo + n_out_idx;
                    out_ptr[out_write_idx] = sum + bias_val;
                }
            }
        }
    }
}

void _clifford_conv_1d_forward(const int B, const int CI, const int LI, const int N, const int CO,
                               const int LO, const int K, const int stride, const int padding,
                               const int dilation, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr) {
    _clifford_conv_1d_forward_baseline(B, CI, LI, N, CO, LO, K, stride, padding, dilation, groups,
                                       x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string,f_signature_clifford_conv_1d_forward> map_clifford_conv_1d_forward={
    {"baseline", _clifford_conv_1d_forward_baseline},
};
