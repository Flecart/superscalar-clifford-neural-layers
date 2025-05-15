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

void _clifford_g3_conv_2d_trans_forward_first_optimization(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *bias_ptr,
    float *kernel_ptr, float *out_ptr) {
    // const int N = 3;  n_blades

    int I = CI * CO * K1 * K2;
    const float *w0 = w_ptr + 0 * I;
    const float *w1 = w_ptr + 1 * I;
    const float *w2 = w_ptr + 2 * I;
    const float *w3 = w_ptr + 3 * I;
    const float *w4 = w_ptr + 4 * I;

    const int total_output_elements = B * CO * LO1 * LO2 * N;
    memset(out_ptr, 0, total_output_elements * sizeof(float));

    // assert CI and C0 are not 0
    if (CI == 0 || CO == 0) {
        return;
    }

    float fCI = 1.0f / CI;
    const int K12 = K1 * K2;
    const int LI12N = LI1 * LI2 * N;
    const int LO12N = LO1 * LO2 * N;

    // int g=0; for (int g=0; g<groups; ++g) we are not using groups, groups=1

    for (int co = 0; co < CO; ++co) {
        // get bias value
        float bias_val0 = 0.0f;
        float bias_val1 = 0.0f;
        float bias_val2 = 0.0f;
        if (bias_ptr != nullptr) {
            bias_val0 = bias_ptr[0 * CO + co] * fCI;
            bias_val1 = bias_ptr[1 * CO + co] * fCI;
            bias_val2 = bias_ptr[2 * CO + co] * fCI;
        }
        for (int ci = 0; ci < CI; ++ci) {
            for (int kh = 0; kh < K1; ++kh) {
                for (int kw = 0; kw < K2; ++kw) {
                    // compute "kernel" values
                    int idx = (ci * CO + co) * K12 + kh * K2 + kw;
                    float w0_val = w0[idx];
                    float w1_val = w1[idx];
                    float w2_val = w2[idx];
                    float w3_val = w3[idx];
                    float w4_val = w4[idx];

                    float s1 = w0_val * w0_val;
                    float s2 = w1_val * w1_val;
                    float s3 = w2_val * w2_val;
                    float s4 = w3_val * w3_val;

                    float norm = s1 + s2 + s3 + s4 + 0.0001;
                    float half_norm = 0.5 * norm;
                    float w4factor = w4_val * 2.0 / norm;

                    float rot12 = w0_val * w1_val;
                    float rot13 = w0_val * w2_val;
                    float rot14 = w0_val * w3_val;
                    float rot23 = w1_val * w2_val;
                    float rot24 = w1_val * w3_val;
                    float rot34 = w2_val * w3_val;

                    float w00 = (half_norm - s3 - s4) * w4factor;
                    float w11 = (half_norm - s2 - s4) * w4factor;
                    float w22 = (half_norm - s2 - s3) * w4factor;

                    float w01 = (rot23 - rot14) * w4factor;
                    float w10 = (rot23 + rot14) * w4factor;

                    float w12 = (rot34 - rot12) * w4factor;
                    float w21 = (rot34 + rot12) * w4factor;

                    float w02 = (rot24 + rot13) * w4factor;
                    float w20 = (rot24 - rot13) * w4factor;

                    for (int b = 0; b < B; ++b) {
                        for (int hi = 0; hi < LI1; ++hi) {
                            int ho = hi * stride1 - padding1 + kh * dilation1;
                            // check bounds
                            if (ho < 0 || ho >= LO1) continue;
                            for (int wi = 0; wi < LI2; ++wi) {
                                int wo = wi * stride2 - padding2 + kw * dilation2;
                                // check bounds
                                if (wo < 0 || wo >= LO2) continue;

                                int input_read_idx = (b * CI + ci) * LI12N + (hi * LI2 + wi) * N;
                                float val0 = x_ptr[input_read_idx + 0];
                                float val1 = x_ptr[input_read_idx + 1];
                                float val2 = x_ptr[input_read_idx + 2];

                                int output_write_idx = (b * CO + co) * LO12N + (ho * LO2 + wo) * N;
                                out_ptr[output_write_idx + 0] +=
                                    val0 * w00 + val1 * w10 + val2 * w20 + bias_val0;
                                out_ptr[output_write_idx + 1] +=
                                    val0 * w01 + val1 * w11 + val2 * w21 + bias_val1;
                                out_ptr[output_write_idx + 2] +=
                                    val0 * w02 + val1 * w12 + val2 * w22 + bias_val2;
                            }
                        }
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
    _clifford_g3_conv_2d_trans_forward_first_optimization(
        B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2, padding1, padding2, dilation1,
        dilation2, groups, x_ptr, w_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_g3_conv_2d_forward>
    map_clifford_g3_conv_2d_trans_forward = {
        {"baseline", _clifford_g3_conv_2d_trans_forward_baseline},
        {"first_optimization", _clifford_g3_conv_2d_trans_forward_first_optimization},
};
