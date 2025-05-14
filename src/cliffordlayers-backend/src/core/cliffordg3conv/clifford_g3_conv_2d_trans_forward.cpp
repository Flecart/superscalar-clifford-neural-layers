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
    // const int NCI = CI * N;
    // const int NCO = CO * N;

    int I = CI * K1 * K2;
    int O = CO;
    // const int N = 3;  // n_blades

    const float *w0 = w_ptr + 0 * O * I;
    const float *w1 = w_ptr + 1 * O * I;
    const float *w2 = w_ptr + 2 * O * I;
    const float *w3 = w_ptr + 3 * O * I;
    const float *w4 = w_ptr + 4 * O * I;

    float w1_n[O * I], w2_n[O * I], w3_n[O * I], w4_n[O * I];
    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            float s1_ = w0[o * I + i] * w0[o * I + i];
            float s2_ = w1[o * I + i] * w1[o * I + i];
            float s3_ = w2[o * I + i] * w2[o * I + i];
            float s4_ = w3[o * I + i] * w3[o * I + i];

            double norm = sqrtf(s1_ + s2_ + s3_ + s4_ + 0.0001);

            w1_n[o * I + i] = w0[o * I + i] / norm;
            w2_n[o * I + i] = w1[o * I + i] / norm;
            w3_n[o * I + i] = w2[o * I + i] / norm;
            w4_n[o * I + i] = w3[o * I + i] / norm;
        }
    }

    float norm_factor = 2.0;
    float s2[O * I], s3[O * I], s4[O * I];
    float rot12[O * I], rot13[O * I], rot14[O * I], rot23[O * I], rot24[O * I], rot34[O * I];
    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            s2[o * I + i] = norm_factor * (w2_n[o * I + i] * w2_n[o * I + i]);
            s3[o * I + i] = norm_factor * (w3_n[o * I + i] * w3_n[o * I + i]);
            s4[o * I + i] = norm_factor * (w4_n[o * I + i] * w4_n[o * I + i]);

            rot12[o * I + i] = norm_factor * w1_n[o * I + i] * w2_n[o * I + i];
            rot13[o * I + i] = norm_factor * w1_n[o * I + i] * w3_n[o * I + i];
            rot14[o * I + i] = norm_factor * w1_n[o * I + i] * w4_n[o * I + i];
            rot23[o * I + i] = norm_factor * w2_n[o * I + i] * w3_n[o * I + i];
            rot24[o * I + i] = norm_factor * w2_n[o * I + i] * w4_n[o * I + i];
            rot34[o * I + i] = norm_factor * w3_n[o * I + i] * w4_n[o * I + i];
        }
    }

    for (int o = 0; o < O; ++o) {
        int row_base0 = (0 * O + o) * N * I;
        int row_base1 = (1 * O + o) * N * I;
        int row_base2 = (2 * O + o) * N * I;
        for (int i = 0; i < I; ++i) {
            kernel_ptr[row_base0 + 0 * I + i] =
                w4[o * I + i] * (1.0 - (s3[o * I + i] + s4[o * I + i]));
            kernel_ptr[row_base0 + 1 * I + i] =
                w4[o * I + i] * (rot23[o * I + i] - rot14[o * I + i]);
            kernel_ptr[row_base0 + 2 * I + i] =
                w4[o * I + i] * (rot24[o * I + i] + rot13[o * I + i]);

            kernel_ptr[row_base1 + 0 * I + i] =
                w4[o * I + i] * (rot23[o * I + i] + rot14[o * I + i]);
            kernel_ptr[row_base1 + 1 * I + i] =
                w4[o * I + i] * (1.0 - (s2[o * I + i] + s4[o * I + i]));
            kernel_ptr[row_base1 + 2 * I + i] =
                w4[o * I + i] * (rot34[o * I + i] - rot12[o * I + i]);

            kernel_ptr[row_base2 + 0 * I + i] =
                w4[o * I + i] * (rot24[o * I + i] - rot13[o * I + i]);
            kernel_ptr[row_base2 + 1 * I + i] =
                w4[o * I + i] * (rot34[o * I + i] + rot12[o * I + i]);
            kernel_ptr[row_base2 + 2 * I + i] =
                w4[o * I + i] * (1.0 - (s2[o * I + i] + s3[o * I + i]));
        }
    }

    const int total_output_elements = B * CO * LO1 * LO2 * N;
    memset(out_ptr, 0, total_output_elements * sizeof(float));

    // const int input_stride_li2 = N;
    // const int input_stride_li1 = LI2 * N;
    // const int input_stride_ci_base = LI1 * LI2 * N;
    // const int input_stride_b = CI * LI1 * LI2 * N;

    // const int output_stride_lo2 = N;
    // const int output_stride_lo1 = LO2 * N;
    // const int output_stride_co_base = LO1 * LO2 * N;
    // const int output_stride_b = CO * LO1 * LO2 * N;

    // assert CI and C0 are not 0
    if (CI == 0 || CO == 0) {
        return;
    }

    const int K12 = K1 * K2;
    const int LI12 = LI1 * LI2;
    const int LO12 = LO1 * LO2;
    // int g=0; for (int g=0; g<groups; ++g)
    for (int b = 0; b < B; ++b) {
        for (int co = 0; co < CO; ++co) {
            float bias_val0 = 0.0f;
            float bias_val1 = 0.0f;
            float bias_val2 = 0.0f;
            if (bias_ptr != nullptr) {
                bias_val0 = bias_ptr[0 * CO + co];
                bias_val1 = bias_ptr[1 * CO + co];
                bias_val2 = bias_ptr[2 * CO + co];
            }
            for (int kh = 0; kh < K1; ++kh) {
                for (int kw = 0; kw < K2; ++kw) {
                    for (int hi = 0; hi < LI1; ++hi) {
                        for (int wi = 0; wi < LI2; ++wi) {
                            // check bounds
                            int ho = hi * stride1 - padding1 + kh * dilation1;
                            if (ho < 0 || ho >= LO1) continue;

                            // check bounds
                            int wo = wi * stride2 - padding2 + kw * dilation2;
                            if (wo < 0 || wo >= LO2) continue;

                            float accum0 = 0.0f;
                            float accum1 = 0.0f;
                            float accum2 = 0.0f;
                            for (int ci = 0; ci < CI; ++ci) {
                                float val0 =
                                    x_ptr[(b * CI + ci) * LI12 * N + (hi * LI2 + wi) * N + 0];
                                float val1 =
                                    x_ptr[(b * CI + ci) * LI12 * N + (hi * LI2 + wi) * N + 1];
                                float val2 =
                                    x_ptr[(b * CI + ci) * LI12 * N + (hi * LI2 + wi) * N + 2];

                                float w00 =
                                    kernel_ptr[((0 * CI + ci) * CO * N + 0 * CO + co) * K12 +
                                               kh * K2 + kw];
                                float w01 =
                                    kernel_ptr[((0 * CI + ci) * CO * N + 1 * CO + co) * K12 +
                                               kh * K2 + kw];
                                float w02 =
                                    kernel_ptr[((0 * CI + ci) * CO * N + 2 * CO + co) * K12 +
                                               kh * K2 + kw];

                                float w10 =
                                    kernel_ptr[((1 * CI + ci) * CO * N + 0 * CO + co) * K12 +
                                               kh * K2 + kw];
                                float w11 =
                                    kernel_ptr[((1 * CI + ci) * CO * N + 1 * CO + co) * K12 +
                                               kh * K2 + kw];
                                float w12 =
                                    kernel_ptr[((1 * CI + ci) * CO * N + 2 * CO + co) * K12 +
                                               kh * K2 + kw];

                                float w20 =
                                    kernel_ptr[((2 * CI + ci) * CO * N + 0 * CO + co) * K12 +
                                               kh * K2 + kw];
                                float w21 =
                                    kernel_ptr[((2 * CI + ci) * CO * N + 1 * CO + co) * K12 +
                                               kh * K2 + kw];
                                float w22 =
                                    kernel_ptr[((2 * CI + ci) * CO * N + 2 * CO + co) * K12 +
                                               kh * K2 + kw];

                                accum0 += val0 * w00;
                                accum1 += val0 * w01;
                                accum2 += val0 * w02;

                                accum0 += val1 * w10;
                                accum1 += val1 * w11;
                                accum2 += val1 * w12;

                                accum0 += val2 * w20;
                                accum1 += val2 * w21;
                                accum2 += val2 * w22;
                            }
                            int output_write_idx = (b * CO + co) * LO12 * N + (ho * LO2 + wo) * N;
                            out_ptr[output_write_idx + 0] = bias_val0 + accum0;
                            out_ptr[output_write_idx + 1] = bias_val1 + accum1;
                            out_ptr[output_write_idx + 2] = bias_val2 + accum2;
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
