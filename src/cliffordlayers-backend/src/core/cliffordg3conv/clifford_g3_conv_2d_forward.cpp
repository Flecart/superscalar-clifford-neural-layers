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

    const int input_stride_li2 = N;
    const int input_stride_li1 = LI2 * N;
    const int input_stride_ci_base = LI1 * LI2 * N;
    const int input_stride_b = CI * LI1 * LI2 * N;

    const int output_stride_lo2 = N;
    const int output_stride_lo1 = LO2 * N;
    const int output_stride_co_base = LO1 * LO2 * N;
    const int output_stride_b = CO * LO1 * LO2 * N;

    for (int b = 0; b < B; b++) {
        for (int g = 0; g < groups; g++) {
            for (int co = 0; co < NCO_group; co++) {
                int abs_kernel_out_ch_idx = g * NCO_group + co;
                int n_out_idx = (CO == 0) ? 0 : abs_kernel_out_ch_idx / CO;
                int co_base_idx = (CO == 0) ? 0 : abs_kernel_out_ch_idx % CO;

                float bias = 0;
                if (bias_ptr != nullptr) {
                    if (abs_kernel_out_ch_idx < NCO) {
                        bias = bias_ptr[abs_kernel_out_ch_idx];
                    }
                }

                for (int lo1 = 0; lo1 < LO1; lo1++) {
                    for (int lo2 = 0; lo2 < LO2; lo2++) {
                        float sum = 0;
                        for (int ci = 0; ci < NCI_group; ci++) {
                            int abs_kernel_in_ch_idx = g * NCI_group + ci;
                            int n_in_idx = (CI == 0) ? 0 : abs_kernel_in_ch_idx / CI;
                            int ci_base_idx = (CI == 0) ? 0 : abs_kernel_in_ch_idx % CI;

                            for (int k1 = 0; k1 < K1; k1++) {
                                for (int k2 = 0; k2 < K2; k2++) {
                                    int li1 = lo1 * stride1 + k1 * dilation1 - padding1;
                                    int li2 = lo2 * stride2 + k2 * dilation2 - padding2;

                                    if (li1 >= 0 && li1 < LI1 && li2 >= 0 && li2 < LI2) {
                                        int current_input_idx = b * input_stride_b +
                                                                ci_base_idx * input_stride_ci_base +
                                                                li1 * input_stride_li1 +
                                                                li2 * input_stride_li2 + n_in_idx;

                                        int current_kernel_idx =
                                            abs_kernel_out_ch_idx * NCI_group * K1 * K2 +
                                            ci * K1 * K2 + k1 * K2 + k2;

                                        sum += x_ptr[current_input_idx] *
                                               kernel_ptr[current_kernel_idx];
                                    }
                                }
                            }
                        }

                        int write_idx = b * output_stride_b + co_base_idx * output_stride_co_base +
                                        lo1 * output_stride_lo1 + lo2 * output_stride_lo2 +
                                        n_out_idx;

                        out_ptr[write_idx] = sum + bias;
                    }
                }
            }
        }
    }
}

void _clifford_g3_conv_2d_forward_first_optimization(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *bias_ptr,
    float *kernel_ptr, float *out_ptr) {
    int I = CI * K1 * K2;
    int O = CO;

    const int N = 3;  // n_blades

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

    int K12 = K1 * K2;
    for (int b = 0; b < B; b++) {
        for (int co = 0; co < CO; co++) {
            float bias0 = 0;
            float bias1 = 0;
            float bias2 = 0;
            if (bias_ptr != nullptr) {
                if (co < N * CO) {
                    bias0 = bias_ptr[0 * CO + co];
                    bias1 = bias_ptr[1 * CO + co];
                    bias2 = bias_ptr[2 * CO + co];
                }
            }

            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    for (int ci = 0; ci < CI; ci++) {
                        for (int k1 = 0; k1 < K1; k1++) {
                            for (int k2 = 0; k2 < K2; k2++) {
                                int li1 = lo1 * stride1 + k1 * dilation1 - padding1;
                                int li2 = lo2 * stride2 + k2 * dilation2 - padding2;

                                if (li1 >= 0 && li1 < LI1 && li2 >= 0 && li2 < LI2) {
                                    int current_kernel_idx = k1 * K2 + k2;
                                    float k00 =
                                        kernel_ptr[(0 * CI + ci) * K12 + (0 * CO + co) * N * I +
                                                   current_kernel_idx];
                                    float k01 =
                                        kernel_ptr[(1 * CI + ci) * K12 + (0 * CO + co) * N * I +
                                                   current_kernel_idx];
                                    float k02 =
                                        kernel_ptr[(2 * CI + ci) * K12 + (0 * CO + co) * N * I +
                                                   current_kernel_idx];

                                    float k10 =
                                        kernel_ptr[(0 * CI + ci) * K12 + (1 * CO + co) * N * I +
                                                   current_kernel_idx];
                                    float k11 =
                                        kernel_ptr[(1 * CI + ci) * K12 + (1 * CO + co) * N * I +
                                                   current_kernel_idx];
                                    float k12 =
                                        kernel_ptr[(2 * CI + ci) * K12 + (1 * CO + co) * N * I +
                                                   current_kernel_idx];

                                    float k20 =
                                        kernel_ptr[(0 * CI + ci) * K12 + (2 * CO + co) * N * I +
                                                   current_kernel_idx];
                                    float k21 =
                                        kernel_ptr[(1 * CI + ci) * K12 + (2 * CO + co) * N * I +
                                                   current_kernel_idx];
                                    float k22 =
                                        kernel_ptr[(2 * CI + ci) * K12 + (2 * CO + co) * N * I +
                                                   current_kernel_idx];

                                    int current_input_idx =
                                        (b * CI + ci) * LI1 * LI2 * N + (li1 * LI2 + li2) * N;
                                    float x0 = x_ptr[current_input_idx + 0];
                                    float x1 = x_ptr[current_input_idx + 1];
                                    float x2 = x_ptr[current_input_idx + 2];

                                    sum0 += x0 * k00;
                                    sum0 += x1 * k01;
                                    sum0 += x2 * k02;

                                    sum1 += x0 * k10;
                                    sum1 += x1 * k11;
                                    sum1 += x2 * k12;

                                    sum2 += x0 * k20;
                                    sum2 += x1 * k21;
                                    sum2 += x2 * k22;
                                }
                            }
                        }
                    }

                    int write_idx =
                        b * CO * LO1 * LO2 * N + co * LO1 * LO2 * N + lo1 * LO2 * N + lo2 * N;

                    out_ptr[write_idx + 0] = sum0 + bias0;
                    out_ptr[write_idx + 1] = sum1 + bias1;
                    out_ptr[write_idx + 2] = sum2 + bias2;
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
    _clifford_g3_conv_2d_forward_first_optimization(
        B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2, padding1, padding2, dilation1,
        dilation2, groups, x_ptr, w_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_g3_conv_2d_forward> map_clifford_g3_conv_2d_forward = {
    {"baseline", _clifford_g3_conv_2d_forward_baseline},
};
