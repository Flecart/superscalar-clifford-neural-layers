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

void _clifford_conv_1d_first_optimization(const int B, const int CI, const int LI, const int N,
                                          const int CO, const int LO, const int K, const int stride,
                                          const int padding, const int dilation, const int groups,
                                          const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    const int x_stride_li = N;
    const int x_stride_ci = N * LI;
    const int x_stride_b = N * LI * CI;

    const int w_stride_ci = K;
    const int w_stride_co = K * CI;
    const int w_stride_n = K * CI * CO;

    const int out_stride_lo = N;
    const int out_stride_co = N * LO;
    const int out_stride_b = N * LO * CO;

    float e1_sqrd = g_ptr[0];

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                float sum_scalar = 0;
                float sum_e1 = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;
                        a0 = x_ptr[b_idx * x_stride_b + ci_idx * x_stride_ci +
                                   li_idx * x_stride_li + 0];
                        a1 = x_ptr[b_idx * x_stride_b + ci_idx * x_stride_ci +
                                   li_idx * x_stride_li + 1];
                        b0 = w_ptr[0 * w_stride_n + co_idx * w_stride_co + ci_idx * w_stride_ci +
                                   k_idx];
                        b1 = w_ptr[1 * w_stride_n + co_idx * w_stride_co + ci_idx * w_stride_ci +
                                   k_idx];
                        sum_scalar += a0 * b0 + e1_sqrd * a1 * b1;
                        sum_e1 += a0 * b1 + a1 * b0;
                    }
                }

                out_ptr[b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo +
                        0] = sum_scalar;

                out_ptr[b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo +
                        1] = sum_e1;
            }
        }
    }
    if (bias_ptr != nullptr) {
        for (int b_idx = 0; b_idx < B; b_idx++) {
            for (int co_idx = 0; co_idx < CO; co_idx++) {
                for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                    float bias_scalar = bias_ptr[co_idx];
                    float bias_e1 = bias_ptr[CO + co_idx];
                    out_ptr[b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo +
                            0] += bias_scalar;

                    out_ptr[b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo +
                            1] += bias_e1;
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
    _clifford_conv_1d_first_optimization(B, CI, LI, N, CO, LO, K, stride, padding, dilation, groups,
                                         x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_conv_1d_forward> map_clifford_conv_1d_forward = {
    {"baseline", _clifford_conv_1d_forward_baseline},
    {"first_optimization", _clifford_conv_1d_first_optimization},
};
