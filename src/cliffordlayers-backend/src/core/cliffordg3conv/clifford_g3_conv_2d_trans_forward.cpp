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

    const int NCI_group = NCI / groups;
    const int NCO_group = NCO / groups;

    _get_clifford_g3_kernel((CI / groups) * K1 * K2, CO, w_ptr, kernel_ptr);

    const int total_output_elements = B * CO * LO1 * LO2 * N;
    memset(out_ptr, 0, total_output_elements * sizeof(float));

    const int input_stride_li2 = N;
    const int input_stride_li1 = LI2 * N;
    const int input_stride_ci_base = LI1 * LI2 * N;
    const int input_stride_b = CI * LI1 * LI2 * N;

    const int output_stride_lo2 = N;
    const int output_stride_lo1 = LO2 * N;
    const int output_stride_co_base = LO1 * LO2 * N;
    const int output_stride_b = CO * LO1 * LO2 * N;

    for (int b = 0; b < B; ++b) {
        for (int g = 0; g < groups; ++g) {
            int in_start = g * NCI_group;
            int out_start = g * NCO_group;

            for (int ci = 0; ci < NCI_group; ++ci) {
                int global_ci = in_start + ci;

                int n_in_idx = (CI == 0) ? 0 : global_ci / CI;
                int ci_base_idx = (CI == 0) ? 0 : global_ci % CI;

                for (int hi = 0; hi < LI1; ++hi) {
                    for (int wi = 0; wi < LI2; ++wi) {
                        int current_input_idx =
                            b * input_stride_b + ci_base_idx * input_stride_ci_base +
                            hi * input_stride_li1 + wi * input_stride_li2 + n_in_idx;
                        float val = x_ptr[current_input_idx];

                        if (val == 0.f) continue;

                        int h0 = hi * stride1 - padding1;
                        int w0 = wi * stride2 - padding2;

                        for (int kh = 0; kh < K1; ++kh) {
                            int ho = h0 + kh * dilation1;
                            if (ho < 0 || ho >= LO1) continue;

                            for (int kw = 0; kw < K2; ++kw) {
                                int wo = w0 + kw * dilation2;
                                if (wo < 0 || wo >= LO2) continue;

                                for (int co = 0; co < NCO_group; ++co) {
                                    int current_kernel_idx =
                                        (global_ci * NCO_group + co) * K1 * K2 + kh * K2 + kw;
                                    float w = kernel_ptr[current_kernel_idx];

                                    int global_co = out_start + co;
                                    int n_out_idx = (CO == 0) ? 0 : global_co / CO;
                                    int co_base_idx = (CO == 0) ? 0 : global_co % CO;

                                    int output_write_idx =
                                        b * output_stride_b + co_base_idx * output_stride_co_base +
                                        ho * output_stride_lo1 + wo * output_stride_lo2 + n_out_idx;

                                    out_ptr[output_write_idx] += val * w;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (bias_ptr) {
        for (int b = 0; b < B; ++b) {
            for (int co_abs = 0; co_abs < NCO; ++co_abs) {
                int n_out_idx = (CO == 0) ? 0 : co_abs / CO;
                int co_base_idx = (CO == 0) ? 0 : co_abs % CO;
                float bias_val = bias_ptr[co_abs];

                for (int h = 0; h < LO1; ++h) {
                    for (int w = 0; w < LO2; ++w) {
                        int output_write_idx =
                            b * output_stride_b + co_base_idx * output_stride_co_base +
                            h * output_stride_lo1 + w * output_stride_lo2 + n_out_idx;

                        out_ptr[output_write_idx] += bias_val;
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

std::map<std::string,f_signature_clifford_g3_conv_2d_forward> map_clifford_g3_conv_2d_trans_forward={
    {"baseline", _clifford_g3_conv_2d_trans_forward_baseline},
};
