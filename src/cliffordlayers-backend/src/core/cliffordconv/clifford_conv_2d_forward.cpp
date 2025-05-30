#include "cliffordconv.h"
#include "cliffordkernels.h"

#ifdef __x86_64__
#include "immintrin.h"
#endif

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




void _clifford_conv_2d_forward_first_optimization(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    float sum12 = 0;
                    int k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    int k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                float a0, a1, a2, a12;
                                float b0, b1, b2, b12;
                                int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                 li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0 = x_ptr[a_base_idx + 0];
                                a1 = x_ptr[a_base_idx + 1];
                                a2 = x_ptr[a_base_idx + 2];
                                a12 = x_ptr[a_base_idx + 3];
                                int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                 k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0 += a0 * b0 + g1 * a1 * b1 + g2 * a2 * b2 - g1 * g2 * a12 * b12;
                                sum1 += a0 * b1 + a1 * b0 - g2 * a2 * b12 + g2 * a12 * b2;
                                sum2 += a0 * b2 + g1 * a1 * b12 + a2 * b0 - g1 * a12 * b1;
                                sum12 += a0 * b12 + a1 * b2 - a2 * b1 + a12 * b0;
                            }
                        }
                    }
                    int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                       lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_base_idx + 0] = sum0 + bias0;
                    out_ptr[out_base_idx + 1] = sum1 + bias1;
                    out_ptr[out_base_idx + 2] = sum2 + bias2;
                    out_ptr[out_base_idx + 3] = sum12 + bias12;
                }
            }
        }
    }
}

void _clifford_conv_2d_forward_unroll_compute(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];
    float g12 = g1 * g2;

    float a0_0, a0_1, a0_2, a0_12;
    float b0_0, b0_1, b0_2, b0_12;
    float a1_0, a1_1, a1_2, a1_12;
    float b1_0, b1_1, b1_2, b1_12;

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            int index_bias = co_idx;
            float bias0_0 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            index_bias += CO;
            float bias0_1 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            index_bias += CO;
            float bias0_2 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            index_bias += CO;
            float bias0_12 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    float sum0_0 = 0;
                    float sum0_1 = 0;
                    float sum0_2 = 0;
                    float sum0_12 = 0;
                    int k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    int k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                 li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0_0 = x_ptr[a_base_idx + 0];
                                a0_1 = x_ptr[a_base_idx + 1];
                                a0_2 = x_ptr[a_base_idx + 2];
                                a0_12 = x_ptr[a_base_idx + 3];
                                int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                 k1_idx * w_stride_k1 + k2_idx;

                                b0_0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b0_1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b0_2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b0_12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0_0 += a0_0 * b0_0;
                                sum0_2 += a0_0 * b0_2;
                                sum0_12 += a0_0 * b0_12;
                                sum0_1 += a0_0 * b0_1;
                                sum0_0 += g1 * a0_1 * b0_1;
                                sum0_1 += a0_1 * b0_0;
                                sum0_2 += g1 * a0_1 * b0_12;
                                sum0_12 += a0_1 * b0_2;
                                sum0_0 += g2 * a0_2 * b0_2;
                                sum0_1 -= g2 * a0_2 * b0_12;
                                sum0_2 += a0_2 * b0_0;
                                sum0_12 -= a0_2 * b0_1;
                                sum0_0 -= g12 * a0_12 * b0_12;
                                sum0_1 += g2 * a0_12 * b0_2;
                                sum0_2 -= g1 * a0_12 * b0_1;
                                sum0_12 += a0_12 * b0_0;
                            }
                        }
                    }
                    int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                       lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_base_idx + 0] = sum0_0 + bias0_0;
                    out_ptr[out_base_idx + 1] = sum0_1 + bias0_1;
                    out_ptr[out_base_idx + 2] = sum0_2 + bias0_2;
                    out_ptr[out_base_idx + 3] = sum0_12 + bias0_12;
                }
            }
        }
    }
}

void _clifford_conv_2d_forward_2co_first_optimization(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];
    float g12 = g1 * g2;

    float a0_0, a0_1, a0_2, a0_12;
    float b0_0, b0_1, b0_2, b0_12;
    float a1_0, a1_1, a1_2, a1_12;
    float b1_0, b1_1, b1_2, b1_12;

    for (int b_idx = 0; b_idx < B; b_idx++) {
        int co_idx = 0;
        for (; co_idx + 1 < CO; co_idx += 2) {
            int index_bias = co_idx;
            float bias0_0 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            float bias1_0 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias + 1];
            index_bias += CO;
            float bias0_1 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            float bias1_1 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias + 1];
            index_bias += CO;
            float bias0_2 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            float bias1_2 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias + 1];
            index_bias += CO;
            float bias0_12 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias];
            float bias1_12 = bias_ptr == nullptr ? 0 : bias_ptr[index_bias + 1];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    float sum0_0 = 0;
                    float sum0_1 = 0;
                    float sum0_2 = 0;
                    float sum0_12 = 0;
                    float sum1_0 = 0;
                    float sum1_1 = 0;
                    float sum1_2 = 0;
                    float sum1_12 = 0;
                    int k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    int k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                 li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0_0 = x_ptr[a_base_idx + 0];
                                a0_1 = x_ptr[a_base_idx + 1];
                                a0_2 = x_ptr[a_base_idx + 2];
                                a0_12 = x_ptr[a_base_idx + 3];
                                int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                 k1_idx * w_stride_k1 + k2_idx;

                                b0_0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b0_1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b0_2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b0_12 = w_ptr[3 * w_stride_n + b_base_idx];
                                b1_0 = w_ptr[0 * w_stride_n + b_base_idx + w_stride_co];
                                b1_1 = w_ptr[1 * w_stride_n + b_base_idx + w_stride_co];
                                b1_2 = w_ptr[2 * w_stride_n + b_base_idx + w_stride_co];
                                b1_12 = w_ptr[3 * w_stride_n + b_base_idx + w_stride_co];

                                sum0_0 += a0_0 * b0_0;
                                sum0_2 += a0_0 * b0_2;
                                sum0_12 += a0_0 * b0_12;
                                sum0_1 += a0_0 * b0_1;
                                sum0_0 += g1 * a0_1 * b0_1;
                                sum0_1 += a0_1 * b0_0;
                                sum0_2 += g1 * a0_1 * b0_12;
                                sum0_12 += a0_1 * b0_2;
                                sum0_0 += g2 * a0_2 * b0_2;
                                sum0_1 -= g2 * a0_2 * b0_12;
                                sum0_2 += a0_2 * b0_0;
                                sum0_12 -= a0_2 * b0_1;
                                sum0_0 -= g12 * a0_12 * b0_12;
                                sum0_1 += g2 * a0_12 * b0_2;
                                sum0_2 -= g1 * a0_12 * b0_1;
                                sum0_12 += a0_12 * b0_0;

                                sum1_0 += a0_0 * b1_0;
                                sum1_2 += a0_0 * b1_2;
                                sum1_12 += a0_0 * b1_12;
                                sum1_1 += a0_0 * b1_1;
                                sum1_0 += g1 * a0_1 * b1_1;
                                sum1_1 += a0_1 * b1_0;
                                sum1_2 += g1 * a0_1 * b1_12;
                                sum1_12 += a0_1 * b1_2;
                                sum1_0 += g2 * a0_2 * b1_2;
                                sum1_1 -= g2 * a0_2 * b1_12;
                                sum1_2 += a0_2 * b1_0;
                                sum1_12 -= a0_2 * b1_1;
                                sum1_0 -= g12 * a0_12 * b1_12;
                                sum1_1 += g2 * a0_12 * b1_2;
                                sum1_2 -= g1 * a0_12 * b1_1;
                                sum1_12 += a0_12 * b1_0;
                            }
                        }
                    }
                    int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                       lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_base_idx + 0] = sum0_0 + bias0_0;
                    out_ptr[out_base_idx + 1] = sum0_1 + bias0_1;
                    out_ptr[out_base_idx + 2] = sum0_2 + bias0_2;
                    out_ptr[out_base_idx + 3] = sum0_12 + bias0_12;
                    out_ptr[out_base_idx + 0 + out_stride_co] = sum1_0 + bias1_0;
                    out_ptr[out_base_idx + 1 + out_stride_co] = sum1_1 + bias1_1;
                    out_ptr[out_base_idx + 2 + out_stride_co] = sum1_2 + bias1_2;
                    out_ptr[out_base_idx + 3 + out_stride_co] = sum1_12 + bias1_12;
                }
            }
        }
        for (; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    float sum12 = 0;
                    int k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    int k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                float a0, a1, a2, a12;
                                float b0, b1, b2, b12;
                                int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                 li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0 = x_ptr[a_base_idx + 0];
                                a1 = x_ptr[a_base_idx + 1];
                                a2 = x_ptr[a_base_idx + 2];
                                a12 = x_ptr[a_base_idx + 3];
                                int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                 k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0 += a0 * b0 + g1 * a1 * b1 + g2 * a2 * b2 - g1 * g2 * a12 * b12;
                                sum1 += a0 * b1 + a1 * b0 - g2 * a2 * b12 + g2 * a12 * b2;
                                sum2 += a0 * b2 + g1 * a1 * b12 + a2 * b0 - g1 * a12 * b1;
                                sum12 += a0 * b12 + a1 * b2 - a2 * b1 + a12 * b0;
                            }
                        }
                    }
                    int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                       lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_base_idx + 0] = sum0 + bias0;
                    out_ptr[out_base_idx + 1] = sum1 + bias1;
                    out_ptr[out_base_idx + 2] = sum2 + bias2;
                    out_ptr[out_base_idx + 3] = sum12 + bias12;
                }
            }
        }
    }
}

void _clifford_conv_2d_forward_second_mem(const int B, const int CI, const int LI1, const int LI2,
                                          const int N, const int CO, const int LO1, const int LO2,
                                          const int K1, const int K2, const int stride1,
                                          const int stride2, const int padding1, const int padding2,
                                          const int dilation1, const int dilation2,
                                          const int groups, const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];

    alignas(64) int k1_start[LO1];
    alignas(64) int k1_end[LO1];
    alignas(64) int k2_start[LO2];
    alignas(64) int k2_end[LO2];

    /**
     * @brief This is actually slower for 2D, probably not good to have this kind of overhead.
     * In 1D we can get some 0.17 speedup with this simple thing
     *
     */
    for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
        k1_start[lo1_idx] = std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
        k1_end[lo1_idx] =
            std::min(K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
    }

    for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
        k2_start[lo2_idx] = std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
        k2_end[lo2_idx] =
            std::min(K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
    }

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    float sum12 = 0;

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start[lo1_idx]; k1_idx < k1_end[lo1_idx]; k1_idx++) {
                            int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start[lo2_idx]; k2_idx < k2_end[lo2_idx];
                                 k2_idx++) {
                                int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                float a0, a1, a2, a12;
                                float b0, b1, b2, b12;
                                int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                 li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0 = x_ptr[a_base_idx + 0];
                                a1 = x_ptr[a_base_idx + 1];
                                a2 = x_ptr[a_base_idx + 2];
                                a12 = x_ptr[a_base_idx + 3];
                                int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                 k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0 += a0 * b0 + g1 * a1 * b1 + g2 * a2 * b2 - g1 * g2 * a12 * b12;
                                sum1 += a0 * b1 + a1 * b0 - g2 * a2 * b12 + g2 * a12 * b2;
                                sum2 += a0 * b2 + g1 * a1 * b12 + a2 * b0 - g1 * a12 * b1;
                                sum12 += a0 * b12 + a1 * b2 - a2 * b1 + a12 * b0;
                            }
                        }
                    }
                    int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                       lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_base_idx + 0] = sum0 + bias0;
                    out_ptr[out_base_idx + 1] = sum1 + bias1;
                    out_ptr[out_base_idx + 2] = sum2 + bias2;
                    out_ptr[out_base_idx + 3] = sum12 + bias12;
                }
            }
        }
    }
}

void _clifford_conv_2d_forward_unroll_compute_optimized(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];
    float g12 = g1 * g2;

    float a0, a1, a2, a12;
    float b0, b1, b2, b12;

    int k1_start, k1_end, k2_start, k2_end;
    int a_base_idx, b_base_idx, out_base_idx;
    int li1_idx, li2_idx;

    float sum0_0;
    float sum0_1;
    float sum0_2;
    float sum0_12;
    float sum1_0;
    float sum1_1;
    float sum1_2;
    float sum1_12;
    float sum2_0;
    float sum2_1;
    float sum2_2;
    float sum2_12;
    float sum12_0;
    float sum12_1;
    float sum12_2;
    float sum12_12;
    float sum0;
    float sum1;
    float sum2;
    float sum12;

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    sum0_0 = 0;
                    sum0_1 = 0;
                    sum0_2 = 0;
                    sum0_12 = 0;
                    sum1_0 = 0;
                    sum1_1 = 0;
                    sum1_2 = 0;
                    sum1_12 = 0;
                    sum2_0 = 0;
                    sum2_2 = 0;
                    sum2_1 = 0;
                    sum2_12 = 0;
                    sum12_0 = 0;
                    sum12_1 = 0;
                    sum12_2 = 0;
                    sum12_12 = 0;
                    k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                             li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0 = x_ptr[a_base_idx + 0];
                                a1 = x_ptr[a_base_idx + 1];
                                a2 = x_ptr[a_base_idx + 2];
                                a12 = x_ptr[a_base_idx + 3];

                                b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                             k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0_0 += a0 * b0;
                                sum0_1 += a0 * b1;
                                sum0_2 += a0 * b2;
                                sum0_12 += a0 * b12;
                                sum1_0 += a1 * b0;
                                sum1_1 += a1 * b1;
                                sum1_2 += a1 * b2;
                                sum1_12 += a1 * b12;
                                sum2_0 += a2 * b0;
                                sum2_2 += a2 * b2;
                                sum2_1 += a2 * b1;
                                sum2_12 += a2 * b12;
                                sum12_0 += a12 * b0;
                                sum12_1 += a12 * b1;
                                sum12_2 += a12 * b2;
                                sum12_12 += a12 * b12;
                            }
                        }
                    }
                    sum0 = sum0_0 + g1 * sum1_1 + g2 * sum2_2 - g1 * g2 * sum12_12;
                    sum1 = sum0_1 + sum1_0 - g2 * sum2_12 + g2 * sum12_2;
                    sum2 = sum0_2 + g1 * sum1_12 + sum2_0 - g1 * sum12_1;
                    sum12 = sum0_12 + sum1_2 - sum2_1 + sum12_0;

                    out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                   lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_base_idx + 0] = sum0 + bias0;
                    out_ptr[out_base_idx + 1] = sum1 + bias1;
                    out_ptr[out_base_idx + 2] = sum2 + bias2;
                    out_ptr[out_base_idx + 3] = sum12 + bias12;
                }
            }
        }
    }
}

// const float epsilon =  1e-5;
// inline void Log(const __m256 & value)
// {
//     const size_t n = sizeof(__m256) / sizeof(float);
//     float buffer[n];
//     _mm256_storeu_ps(buffer, value);
//     for (int i = 0; i < n; i++)
//         std::cout << buffer[i] << " ";
//     std::cout << std::endl;
// }

void _clifford_conv_2d_forward_unrolling_2b_associativity_vector(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
#ifndef __x86_64__
    return _clifford_conv_2d_forward_unroll_compute_optimized(
        B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2, padding1, padding2, dilation1,
        dilation2, groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
#else
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];
    float g12 = g1 * g2;
    __m256 m_a1 = _mm256_setr_ps(g1, 1, g1, 1, g1, 1, g1, 1);
    __m256 m_a2 = _mm256_setr_ps(g2, -g2, 1, -1, g2, -g2, 1, -1);
    __m256 m_a3 = _mm256_setr_ps(-g12, g2, -g1, 1, -g12, g2, -g1, 1);

    float a0_b0, a1_b0, a2_b0, a12_b0;
    float a0_b1, a1_b1, a2_b1, a12_b1;
    float b0, b1, b2, b12;

    int k1_start, k1_end, k2_start, k2_end;
    int a_b0_base_idx, a_b1_base_idx;
    int b_base_idx;
    int out_b0_base_idx, out_b1_base_idx;
    int li1_idx, li2_idx;

    float sum0_0_b0;
    float sum0_1_b0;
    float sum0_2_b0;
    float sum0_12_b0;
    float sum1_0_b0;
    float sum1_1_b0;
    float sum1_2_b0;
    float sum1_12_b0;
    float sum2_0_b0;
    float sum2_1_b0;
    float sum2_2_b0;
    float sum2_12_b0;
    float sum12_0_b0;
    float sum12_1_b0;
    float sum12_2_b0;
    float sum12_12_b0;
    float sum0_b0;
    float sum1_b0;
    float sum2_b0;
    float sum12_b0;

    float sum0_0_b1;
    float sum0_1_b1;
    float sum0_2_b1;
    float sum0_12_b1;
    float sum1_0_b1;
    float sum1_1_b1;
    float sum1_2_b1;
    float sum1_12_b1;
    float sum2_0_b1;
    float sum2_1_b1;
    float sum2_2_b1;
    float sum2_12_b1;
    float sum12_0_b1;
    float sum12_1_b1;
    float sum12_2_b1;
    float sum12_12_b1;
    float sum0_b1;
    float sum1_b1;
    float sum2_b1;
    float sum12_b1;

    int b_idx = 0;
    for (; b_idx < B - 1; b_idx += 2) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            __m256 bias = _mm256_setr_ps(bias0, bias1, bias2, bias12, bias0, bias1, bias2, bias12);
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    __m256 sum_a0;

                    if (bias_ptr != nullptr) {
                        sum_a0 = bias;
                    } else {
                        sum_a0 = _mm256_setzero_ps();
                    }
                    __m256 sum_a1 = _mm256_setzero_ps();
                    __m256 sum_a2 = _mm256_setzero_ps();
                    __m256 sum_a3 = _mm256_setzero_ps();

                    k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                __m128 a_values_b0 = _mm_load_ps(&x_ptr[a_b0_base_idx]);

                                a_b1_base_idx = a_b0_base_idx + x_stride_b;
                                __m128 a_values_b1 = _mm_load_ps(&x_ptr[a_b1_base_idx]);
                                __m256 a0 = _mm256_set_m128(_mm_set1_ps(a_values_b0[0]),
                                                            _mm_set1_ps(a_values_b1[0]));
                                __m256 a1 = _mm256_set_m128(_mm_set1_ps(a_values_b0[1]),
                                                            _mm_set1_ps(a_values_b1[1]));
                                __m256 a2 = _mm256_set_m128(_mm_set1_ps(a_values_b0[2]),
                                                            _mm_set1_ps(a_values_b1[2]));
                                __m256 a3 = _mm256_set_m128(_mm_set1_ps(a_values_b0[3]),
                                                            _mm_set1_ps(a_values_b1[3]));

                                b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                             k1_idx * w_stride_k1 + k2_idx;
                                __m128i b_indices = _mm_set_epi32(
                                    3 * w_stride_n + b_base_idx, 2 * w_stride_n + b_base_idx,
                                    1 * w_stride_n + b_base_idx, 0 * w_stride_n + b_base_idx);

                                __m128 b_values = _mm_i32gather_ps(w_ptr, b_indices, 4);
                                __m128 sh_b1 =
                                    _mm_shuffle_ps(b_values, b_values, _MM_SHUFFLE(2, 3, 0, 1));
                                __m128 sh_b2 =
                                    _mm_shuffle_ps(b_values, b_values, _MM_SHUFFLE(1, 0, 3, 2));
                                __m128 sh_b3 =
                                    _mm_shuffle_ps(b_values, b_values, _MM_SHUFFLE(0, 1, 2, 3));

                                __m256 b_a0 = _mm256_set_m128(b_values, b_values);
                                __m256 b_a1 = _mm256_set_m128(sh_b1, sh_b1);
                                __m256 b_a2 = _mm256_set_m128(sh_b2, sh_b2);
                                __m256 b_a3 = _mm256_set_m128(sh_b3, sh_b3);

                                sum_a0 = _mm256_fmadd_ps(a0, b_a0, sum_a0);
                                sum_a1 = _mm256_fmadd_ps(a1, b_a1, sum_a1);
                                sum_a2 = _mm256_fmadd_ps(a2, b_a2, sum_a2);
                                sum_a3 = _mm256_fmadd_ps(a3, b_a3, sum_a3);
                            }
                        }
                    }
                    sum_a0 = _mm256_fmadd_ps(sum_a1, m_a1, sum_a0);
                    sum_a2 = _mm256_mul_ps(sum_a2, m_a2);
                    sum_a3 = _mm256_mul_ps(sum_a3, m_a3);
                    sum_a0 = _mm256_add_ps(sum_a2, sum_a0);
                    sum_a0 = _mm256_add_ps(sum_a3, sum_a0);

                    out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                      lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    _mm_store_ps(&out_ptr[out_b0_base_idx], _mm256_extractf128_ps(sum_a0, 1));
                    out_b1_base_idx = out_b0_base_idx + out_stride_b;
                    _mm_store_ps(&out_ptr[out_b1_base_idx], _mm256_extractf128_ps(sum_a0, 0));
                }
            }
        }
    }
    // Handle remaining batches
    for (; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    sum0_0_b0 = 0;
                    sum0_1_b0 = 0;
                    sum0_2_b0 = 0;
                    sum0_12_b0 = 0;
                    sum1_0_b0 = 0;
                    sum1_1_b0 = 0;
                    sum1_2_b0 = 0;
                    sum1_12_b0 = 0;
                    sum2_0_b0 = 0;
                    sum2_2_b0 = 0;
                    sum2_1_b0 = 0;
                    sum2_12_b0 = 0;
                    sum12_0_b0 = 0;
                    sum12_1_b0 = 0;
                    sum12_2_b0 = 0;
                    sum12_12_b0 = 0;

                    k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0_b0 = x_ptr[a_b0_base_idx + 0];
                                a1_b0 = x_ptr[a_b0_base_idx + 1];
                                a2_b0 = x_ptr[a_b0_base_idx + 2];
                                a12_b0 = x_ptr[a_b0_base_idx + 3];

                                b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                             k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0_0_b0 += a0_b0 * b0;
                                sum0_1_b0 += a0_b0 * b1;
                                sum0_2_b0 += a0_b0 * b2;
                                sum0_12_b0 += a0_b0 * b12;
                                sum1_0_b0 += a1_b0 * b0;
                                sum1_1_b0 += a1_b0 * b1;
                                sum1_2_b0 += a1_b0 * b2;
                                sum1_12_b0 += a1_b0 * b12;
                                sum2_0_b0 += a2_b0 * b0;
                                sum2_2_b0 += a2_b0 * b2;
                                sum2_1_b0 += a2_b0 * b1;
                                sum2_12_b0 += a2_b0 * b12;
                                sum12_0_b0 += a12_b0 * b0;
                                sum12_1_b0 += a12_b0 * b1;
                                sum12_2_b0 += a12_b0 * b2;
                                sum12_12_b0 += a12_b0 * b12;
                            }
                        }
                    }
                    sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 - g1 * g2 * sum12_12_b0;
                    sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 + g2 * sum12_2_b0;
                    sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g1 * sum12_1_b0;
                    sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + sum12_0_b0;

                    out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                      lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                    out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                    out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                    out_ptr[out_b0_base_idx + 3] = sum12_b0 + bias12;
                }
            }
        }
    }
#endif
}

void _clifford_conv_2d_forward_unrolling_2b_associativity(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];
    float g12 = g1 * g2;

    float a0_b0, a1_b0, a2_b0, a12_b0;
    float a0_b1, a1_b1, a2_b1, a12_b1;
    float b0, b1, b2, b12;

    int k1_start, k1_end, k2_start, k2_end;
    int a_b0_base_idx, a_b1_base_idx;
    int b_base_idx;
    int out_b0_base_idx, out_b1_base_idx;
    int li1_idx, li2_idx;

    float sum0_0_b0;
    float sum0_1_b0;
    float sum0_2_b0;
    float sum0_12_b0;
    float sum1_0_b0;
    float sum1_1_b0;
    float sum1_2_b0;
    float sum1_12_b0;
    float sum2_0_b0;
    float sum2_1_b0;
    float sum2_2_b0;
    float sum2_12_b0;
    float sum12_0_b0;
    float sum12_1_b0;
    float sum12_2_b0;
    float sum12_12_b0;
    float sum0_b0;
    float sum1_b0;
    float sum2_b0;
    float sum12_b0;

    float sum0_0_b1;
    float sum0_1_b1;
    float sum0_2_b1;
    float sum0_12_b1;
    float sum1_0_b1;
    float sum1_1_b1;
    float sum1_2_b1;
    float sum1_12_b1;
    float sum2_0_b1;
    float sum2_1_b1;
    float sum2_2_b1;
    float sum2_12_b1;
    float sum12_0_b1;
    float sum12_1_b1;
    float sum12_2_b1;
    float sum12_12_b1;
    float sum0_b1;
    float sum1_b1;
    float sum2_b1;
    float sum12_b1;

    int b_idx = 0;
    for (; b_idx < B - 1; b_idx += 2) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    sum0_0_b0 = 0;
                    sum0_1_b0 = 0;
                    sum0_2_b0 = 0;
                    sum0_12_b0 = 0;
                    sum1_0_b0 = 0;
                    sum1_1_b0 = 0;
                    sum1_2_b0 = 0;
                    sum1_12_b0 = 0;
                    sum2_0_b0 = 0;
                    sum2_2_b0 = 0;
                    sum2_1_b0 = 0;
                    sum2_12_b0 = 0;
                    sum12_0_b0 = 0;
                    sum12_1_b0 = 0;
                    sum12_2_b0 = 0;
                    sum12_12_b0 = 0;

                    sum0_0_b1 = 0;
                    sum0_1_b1 = 0;
                    sum0_2_b1 = 0;
                    sum0_12_b1 = 0;
                    sum1_0_b1 = 0;
                    sum1_1_b1 = 0;
                    sum1_2_b1 = 0;
                    sum1_12_b1 = 0;
                    sum2_0_b1 = 0;
                    sum2_2_b1 = 0;
                    sum2_1_b1 = 0;
                    sum2_12_b1 = 0;
                    sum12_0_b1 = 0;
                    sum12_1_b1 = 0;
                    sum12_2_b1 = 0;
                    sum12_12_b1 = 0;

                    k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0_b0 = x_ptr[a_b0_base_idx + 0];
                                a1_b0 = x_ptr[a_b0_base_idx + 1];
                                a2_b0 = x_ptr[a_b0_base_idx + 2];
                                a12_b0 = x_ptr[a_b0_base_idx + 3];

                                a_b1_base_idx = a_b0_base_idx + x_stride_b;
                                a0_b1 = x_ptr[a_b1_base_idx + 0];
                                a1_b1 = x_ptr[a_b1_base_idx + 1];
                                a2_b1 = x_ptr[a_b1_base_idx + 2];
                                a12_b1 = x_ptr[a_b1_base_idx + 3];

                                b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                             k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0_0_b0 += a0_b0 * b0;
                                sum0_1_b0 += a0_b0 * b1;
                                sum0_2_b0 += a0_b0 * b2;
                                sum0_12_b0 += a0_b0 * b12;
                                sum1_0_b0 += a1_b0 * b0;
                                sum1_1_b0 += a1_b0 * b1;
                                sum1_2_b0 += a1_b0 * b2;
                                sum1_12_b0 += a1_b0 * b12;
                                sum2_0_b0 += a2_b0 * b0;
                                sum2_2_b0 += a2_b0 * b2;
                                sum2_1_b0 += a2_b0 * b1;
                                sum2_12_b0 += a2_b0 * b12;
                                sum12_0_b0 += a12_b0 * b0;
                                sum12_1_b0 += a12_b0 * b1;
                                sum12_2_b0 += a12_b0 * b2;
                                sum12_12_b0 += a12_b0 * b12;

                                sum0_0_b1 += a0_b1 * b0;
                                sum0_1_b1 += a0_b1 * b1;
                                sum0_2_b1 += a0_b1 * b2;
                                sum0_12_b1 += a0_b1 * b12;
                                sum1_0_b1 += a1_b1 * b0;
                                sum1_1_b1 += a1_b1 * b1;
                                sum1_2_b1 += a1_b1 * b2;
                                sum1_12_b1 += a1_b1 * b12;
                                sum2_0_b1 += a2_b1 * b0;
                                sum2_2_b1 += a2_b1 * b2;
                                sum2_1_b1 += a2_b1 * b1;
                                sum2_12_b1 += a2_b1 * b12;
                                sum12_0_b1 += a12_b1 * b0;
                                sum12_1_b1 += a12_b1 * b1;
                                sum12_2_b1 += a12_b1 * b2;
                                sum12_12_b1 += a12_b1 * b12;
                            }
                        }
                    }
                    sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 - g1 * g2 * sum12_12_b0;
                    sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 + g2 * sum12_2_b0;
                    sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g1 * sum12_1_b0;
                    sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + sum12_0_b0;

                    sum0_b1 = sum0_0_b1 + g1 * sum1_1_b1 + g2 * sum2_2_b1 - g1 * g2 * sum12_12_b1;
                    sum1_b1 = sum0_1_b1 + sum1_0_b1 - g2 * sum2_12_b1 + g2 * sum12_2_b1;
                    sum2_b1 = sum0_2_b1 + g1 * sum1_12_b1 + sum2_0_b1 - g1 * sum12_1_b1;
                    sum12_b1 = sum0_12_b1 + sum1_2_b1 - sum2_1_b1 + sum12_0_b1;

                    out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                      lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                    out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                    out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                    out_ptr[out_b0_base_idx + 3] = sum12_b0 + bias12;

                    out_b1_base_idx = out_b0_base_idx + out_stride_b;
                    out_ptr[out_b1_base_idx + 0] = sum0_b1 + bias0;
                    out_ptr[out_b1_base_idx + 1] = sum1_b1 + bias1;
                    out_ptr[out_b1_base_idx + 2] = sum2_b1 + bias2;
                    out_ptr[out_b1_base_idx + 3] = sum12_b1 + bias12;
                }
            }
        }
    }
    // Handle remaining batches
    for (; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    sum0_0_b0 = 0;
                    sum0_1_b0 = 0;
                    sum0_2_b0 = 0;
                    sum0_12_b0 = 0;
                    sum1_0_b0 = 0;
                    sum1_1_b0 = 0;
                    sum1_2_b0 = 0;
                    sum1_12_b0 = 0;
                    sum2_0_b0 = 0;
                    sum2_2_b0 = 0;
                    sum2_1_b0 = 0;
                    sum2_12_b0 = 0;
                    sum12_0_b0 = 0;
                    sum12_1_b0 = 0;
                    sum12_2_b0 = 0;
                    sum12_12_b0 = 0;

                    k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0_b0 = x_ptr[a_b0_base_idx + 0];
                                a1_b0 = x_ptr[a_b0_base_idx + 1];
                                a2_b0 = x_ptr[a_b0_base_idx + 2];
                                a12_b0 = x_ptr[a_b0_base_idx + 3];

                                b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                             k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0_0_b0 += a0_b0 * b0;
                                sum0_1_b0 += a0_b0 * b1;
                                sum0_2_b0 += a0_b0 * b2;
                                sum0_12_b0 += a0_b0 * b12;
                                sum1_0_b0 += a1_b0 * b0;
                                sum1_1_b0 += a1_b0 * b1;
                                sum1_2_b0 += a1_b0 * b2;
                                sum1_12_b0 += a1_b0 * b12;
                                sum2_0_b0 += a2_b0 * b0;
                                sum2_2_b0 += a2_b0 * b2;
                                sum2_1_b0 += a2_b0 * b1;
                                sum2_12_b0 += a2_b0 * b12;
                                sum12_0_b0 += a12_b0 * b0;
                                sum12_1_b0 += a12_b0 * b1;
                                sum12_2_b0 += a12_b0 * b2;
                                sum12_12_b0 += a12_b0 * b12;
                            }
                        }
                    }
                    sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 - g1 * g2 * sum12_12_b0;
                    sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 + g2 * sum12_2_b0;
                    sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g1 * sum12_1_b0;
                    sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + sum12_0_b0;

                    out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                      lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                    out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                    out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                    out_ptr[out_b0_base_idx + 3] = sum12_b0 + bias12;
                }
            }
        }
    }
}

void _clifford_conv_2d_forward_unrolling_4b_associativity(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];
    float g12 = g1 * g2;

    float a0_b0, a1_b0, a2_b0, a12_b0;
    float a0_b1, a1_b1, a2_b1, a12_b1;
    float a0_b2, a1_b2, a2_b2, a12_b2;
    float a0_b3, a1_b3, a2_b3, a12_b3;
    float b0, b1, b2, b12;

    int k1_start, k1_end, k2_start, k2_end;
    int a_b0_base_idx, a_b1_base_idx, a_b2_base_idx, a_b3_base_idx;
    int b_base_idx;
    int out_b0_base_idx, out_b1_base_idx, out_b2_base_idx, out_b3_base_idx;
    int li1_idx, li2_idx;

    float sum0_0_b0;
    float sum0_1_b0;
    float sum0_2_b0;
    float sum0_12_b0;
    float sum1_0_b0;
    float sum1_1_b0;
    float sum1_2_b0;
    float sum1_12_b0;
    float sum2_0_b0;
    float sum2_1_b0;
    float sum2_2_b0;
    float sum2_12_b0;
    float sum12_0_b0;
    float sum12_1_b0;
    float sum12_2_b0;
    float sum12_12_b0;
    float sum0_b0;
    float sum1_b0;
    float sum2_b0;
    float sum12_b0;

    float sum0_0_b1;
    float sum0_1_b1;
    float sum0_2_b1;
    float sum0_12_b1;
    float sum1_0_b1;
    float sum1_1_b1;
    float sum1_2_b1;
    float sum1_12_b1;
    float sum2_0_b1;
    float sum2_1_b1;
    float sum2_2_b1;
    float sum2_12_b1;
    float sum12_0_b1;
    float sum12_1_b1;
    float sum12_2_b1;
    float sum12_12_b1;
    float sum0_b1;
    float sum1_b1;
    float sum2_b1;
    float sum12_b1;

    float sum0_0_b2;
    float sum0_1_b2;
    float sum0_2_b2;
    float sum0_12_b2;
    float sum1_0_b2;
    float sum1_1_b2;
    float sum1_2_b2;
    float sum1_12_b2;
    float sum2_0_b2;
    float sum2_1_b2;
    float sum2_2_b2;
    float sum2_12_b2;
    float sum12_0_b2;
    float sum12_1_b2;
    float sum12_2_b2;
    float sum12_12_b2;
    float sum0_b2;
    float sum1_b2;
    float sum2_b2;
    float sum12_b2;

    float sum0_0_b3;
    float sum0_1_b3;
    float sum0_2_b3;
    float sum0_12_b3;
    float sum1_0_b3;
    float sum1_1_b3;
    float sum1_2_b3;
    float sum1_12_b3;
    float sum2_0_b3;
    float sum2_1_b3;
    float sum2_2_b3;
    float sum2_12_b3;
    float sum12_0_b3;
    float sum12_1_b3;
    float sum12_2_b3;
    float sum12_12_b3;
    float sum0_b3;
    float sum1_b3;
    float sum2_b3;
    float sum12_b3;

    int b_idx = 0;
    for (; b_idx < B - 1; b_idx += 2) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    sum0_0_b0 = 0;
                    sum0_1_b0 = 0;
                    sum0_2_b0 = 0;
                    sum0_12_b0 = 0;
                    sum1_0_b0 = 0;
                    sum1_1_b0 = 0;
                    sum1_2_b0 = 0;
                    sum1_12_b0 = 0;
                    sum2_0_b0 = 0;
                    sum2_2_b0 = 0;
                    sum2_1_b0 = 0;
                    sum2_12_b0 = 0;
                    sum12_0_b0 = 0;
                    sum12_1_b0 = 0;
                    sum12_2_b0 = 0;
                    sum12_12_b0 = 0;

                    sum0_0_b1 = 0;
                    sum0_1_b1 = 0;
                    sum0_2_b1 = 0;
                    sum0_12_b1 = 0;
                    sum1_0_b1 = 0;
                    sum1_1_b1 = 0;
                    sum1_2_b1 = 0;
                    sum1_12_b1 = 0;
                    sum2_0_b1 = 0;
                    sum2_2_b1 = 0;
                    sum2_1_b1 = 0;
                    sum2_12_b1 = 0;
                    sum12_0_b1 = 0;
                    sum12_1_b1 = 0;
                    sum12_2_b1 = 0;
                    sum12_12_b1 = 0;

                    sum0_0_b2 = 0;
                    sum0_1_b2 = 0;
                    sum0_2_b2 = 0;
                    sum0_12_b2 = 0;
                    sum1_0_b2 = 0;
                    sum1_1_b2 = 0;
                    sum1_2_b2 = 0;
                    sum1_12_b2 = 0;
                    sum2_0_b2 = 0;
                    sum2_2_b2 = 0;
                    sum2_1_b2 = 0;
                    sum2_12_b2 = 0;
                    sum12_0_b2 = 0;
                    sum12_1_b2 = 0;
                    sum12_2_b2 = 0;
                    sum12_12_b2 = 0;

                    sum0_0_b3 = 0;
                    sum0_1_b3 = 0;
                    sum0_2_b3 = 0;
                    sum0_12_b3 = 0;
                    sum1_0_b3 = 0;
                    sum1_1_b3 = 0;
                    sum1_2_b3 = 0;
                    sum1_12_b3 = 0;
                    sum2_0_b3 = 0;
                    sum2_2_b3 = 0;
                    sum2_1_b3 = 0;
                    sum2_12_b3 = 0;
                    sum12_0_b3 = 0;
                    sum12_1_b3 = 0;
                    sum12_2_b3 = 0;
                    sum12_12_b3 = 0;

                    k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0_b0 = x_ptr[a_b0_base_idx + 0];
                                a1_b0 = x_ptr[a_b0_base_idx + 1];
                                a2_b0 = x_ptr[a_b0_base_idx + 2];
                                a12_b0 = x_ptr[a_b0_base_idx + 3];

                                a_b1_base_idx = a_b0_base_idx + 1 * x_stride_b;
                                a0_b1 = x_ptr[a_b1_base_idx + 0];
                                a1_b1 = x_ptr[a_b1_base_idx + 1];
                                a2_b1 = x_ptr[a_b1_base_idx + 2];
                                a12_b1 = x_ptr[a_b1_base_idx + 3];

                                a_b2_base_idx = a_b0_base_idx + 2 * x_stride_b;
                                a0_b2 = x_ptr[a_b2_base_idx + 0];
                                a1_b2 = x_ptr[a_b2_base_idx + 1];
                                a2_b2 = x_ptr[a_b2_base_idx + 2];
                                a12_b2 = x_ptr[a_b2_base_idx + 3];

                                a_b3_base_idx = a_b0_base_idx + 3 * x_stride_b;
                                a0_b3 = x_ptr[a_b3_base_idx + 0];
                                a1_b3 = x_ptr[a_b3_base_idx + 1];
                                a2_b3 = x_ptr[a_b3_base_idx + 2];
                                a12_b3 = x_ptr[a_b3_base_idx + 3];

                                b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                             k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0_0_b0 += a0_b0 * b0;
                                sum0_1_b0 += a0_b0 * b1;
                                sum0_2_b0 += a0_b0 * b2;
                                sum0_12_b0 += a0_b0 * b12;
                                sum1_0_b0 += a1_b0 * b0;
                                sum1_1_b0 += a1_b0 * b1;
                                sum1_2_b0 += a1_b0 * b2;
                                sum1_12_b0 += a1_b0 * b12;
                                sum2_0_b0 += a2_b0 * b0;
                                sum2_2_b0 += a2_b0 * b2;
                                sum2_1_b0 += a2_b0 * b1;
                                sum2_12_b0 += a2_b0 * b12;
                                sum12_0_b0 += a12_b0 * b0;
                                sum12_1_b0 += a12_b0 * b1;
                                sum12_2_b0 += a12_b0 * b2;
                                sum12_12_b0 += a12_b0 * b12;

                                sum0_0_b1 += a0_b1 * b0;
                                sum0_1_b1 += a0_b1 * b1;
                                sum0_2_b1 += a0_b1 * b2;
                                sum0_12_b1 += a0_b1 * b12;
                                sum1_0_b1 += a1_b1 * b0;
                                sum1_1_b1 += a1_b1 * b1;
                                sum1_2_b1 += a1_b1 * b2;
                                sum1_12_b1 += a1_b1 * b12;
                                sum2_0_b1 += a2_b1 * b0;
                                sum2_2_b1 += a2_b1 * b2;
                                sum2_1_b1 += a2_b1 * b1;
                                sum2_12_b1 += a2_b1 * b12;
                                sum12_0_b1 += a12_b1 * b0;
                                sum12_1_b1 += a12_b1 * b1;
                                sum12_2_b1 += a12_b1 * b2;
                                sum12_12_b1 += a12_b1 * b12;

                                sum0_0_b2 += a0_b2 * b0;
                                sum0_1_b2 += a0_b2 * b1;
                                sum0_2_b2 += a0_b2 * b2;
                                sum0_12_b2 += a0_b2 * b12;
                                sum1_0_b2 += a1_b2 * b0;
                                sum1_1_b2 += a1_b2 * b1;
                                sum1_2_b2 += a1_b2 * b2;
                                sum1_12_b2 += a1_b2 * b12;
                                sum2_0_b2 += a2_b2 * b0;
                                sum2_2_b2 += a2_b2 * b2;
                                sum2_1_b2 += a2_b2 * b1;
                                sum2_12_b2 += a2_b2 * b12;
                                sum12_0_b2 += a12_b2 * b0;
                                sum12_1_b2 += a12_b2 * b1;
                                sum12_2_b2 += a12_b2 * b2;
                                sum12_12_b2 += a12_b2 * b12;

                                sum0_0_b3 += a0_b3 * b0;
                                sum0_1_b3 += a0_b3 * b1;
                                sum0_2_b3 += a0_b3 * b2;
                                sum0_12_b3 += a0_b3 * b12;
                                sum1_0_b3 += a1_b3 * b0;
                                sum1_1_b3 += a1_b3 * b1;
                                sum1_2_b3 += a1_b3 * b2;
                                sum1_12_b3 += a1_b3 * b12;
                                sum2_0_b3 += a2_b3 * b0;
                                sum2_2_b3 += a2_b3 * b2;
                                sum2_1_b3 += a2_b3 * b1;
                                sum2_12_b3 += a2_b3 * b12;
                                sum12_0_b3 += a12_b3 * b0;
                                sum12_1_b3 += a12_b3 * b1;
                                sum12_2_b3 += a12_b3 * b2;
                                sum12_12_b3 += a12_b3 * b12;
                            }
                        }
                    }
                    sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 - g1 * g2 * sum12_12_b0;
                    sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 + g2 * sum12_2_b0;
                    sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g1 * sum12_1_b0;
                    sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + sum12_0_b0;

                    sum0_b1 = sum0_0_b1 + g1 * sum1_1_b1 + g2 * sum2_2_b1 - g1 * g2 * sum12_12_b1;
                    sum1_b1 = sum0_1_b1 + sum1_0_b1 - g2 * sum2_12_b1 + g2 * sum12_2_b1;
                    sum2_b1 = sum0_2_b1 + g1 * sum1_12_b1 + sum2_0_b1 - g1 * sum12_1_b1;
                    sum12_b1 = sum0_12_b1 + sum1_2_b1 - sum2_1_b1 + sum12_0_b1;

                    sum0_b2 = sum0_0_b2 + g1 * sum1_1_b2 + g2 * sum2_2_b2 - g1 * g2 * sum12_12_b2;
                    sum1_b2 = sum0_1_b2 + sum1_0_b2 - g2 * sum2_12_b2 + g2 * sum12_2_b2;
                    sum2_b2 = sum0_2_b2 + g1 * sum1_12_b2 + sum2_0_b2 - g1 * sum12_1_b2;
                    sum12_b2 = sum0_12_b2 + sum1_2_b2 - sum2_1_b2 + sum12_0_b2;

                    sum0_b3 = sum0_0_b3 + g1 * sum1_1_b3 + g2 * sum2_2_b3 - g1 * g2 * sum12_12_b3;
                    sum1_b3 = sum0_1_b3 + sum1_0_b3 - g2 * sum2_12_b3 + g2 * sum12_2_b3;
                    sum2_b3 = sum0_2_b3 + g1 * sum1_12_b3 + sum2_0_b3 - g1 * sum12_1_b3;
                    sum12_b3 = sum0_12_b3 + sum1_2_b3 - sum2_1_b3 + sum12_0_b3;

                    out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                      lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                    out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                    out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                    out_ptr[out_b0_base_idx + 3] = sum12_b0 + bias12;

                    out_b1_base_idx = out_b0_base_idx + 1 * out_stride_b;
                    out_ptr[out_b1_base_idx + 0] = sum0_b1 + bias0;
                    out_ptr[out_b1_base_idx + 1] = sum1_b1 + bias1;
                    out_ptr[out_b1_base_idx + 2] = sum2_b1 + bias2;
                    out_ptr[out_b1_base_idx + 3] = sum12_b1 + bias12;

                    out_b2_base_idx = out_b0_base_idx + 2 * out_stride_b;
                    out_ptr[out_b2_base_idx + 0] = sum0_b2 + bias0;
                    out_ptr[out_b2_base_idx + 1] = sum1_b2 + bias1;
                    out_ptr[out_b2_base_idx + 2] = sum2_b2 + bias2;
                    out_ptr[out_b2_base_idx + 3] = sum12_b2 + bias12;

                    out_b3_base_idx = out_b0_base_idx + 3 * out_stride_b;
                    out_ptr[out_b3_base_idx + 0] = sum0_b3 + bias0;
                    out_ptr[out_b3_base_idx + 1] = sum1_b3 + bias1;
                    out_ptr[out_b3_base_idx + 2] = sum2_b3 + bias2;
                    out_ptr[out_b3_base_idx + 3] = sum12_b3 + bias12;
                }
            }
        }
    }
    // Handle remaining batches
    for (; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx += 1) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    sum0_0_b0 = 0;
                    sum0_1_b0 = 0;
                    sum0_2_b0 = 0;
                    sum0_12_b0 = 0;
                    sum1_0_b0 = 0;
                    sum1_1_b0 = 0;
                    sum1_2_b0 = 0;
                    sum1_12_b0 = 0;
                    sum2_0_b0 = 0;
                    sum2_2_b0 = 0;
                    sum2_1_b0 = 0;
                    sum2_12_b0 = 0;
                    sum12_0_b0 = 0;
                    sum12_1_b0 = 0;
                    sum12_2_b0 = 0;
                    sum12_12_b0 = 0;

                    k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;

                                a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                li1_idx * x_stride_li1 + li2_idx * x_stride_li2;
                                a0_b0 = x_ptr[a_b0_base_idx + 0];
                                a1_b0 = x_ptr[a_b0_base_idx + 1];
                                a2_b0 = x_ptr[a_b0_base_idx + 2];
                                a12_b0 = x_ptr[a_b0_base_idx + 3];

                                b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                             k1_idx * w_stride_k1 + k2_idx;
                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                sum0_0_b0 += a0_b0 * b0;
                                sum0_1_b0 += a0_b0 * b1;
                                sum0_2_b0 += a0_b0 * b2;
                                sum0_12_b0 += a0_b0 * b12;
                                sum1_0_b0 += a1_b0 * b0;
                                sum1_1_b0 += a1_b0 * b1;
                                sum1_2_b0 += a1_b0 * b2;
                                sum1_12_b0 += a1_b0 * b12;
                                sum2_0_b0 += a2_b0 * b0;
                                sum2_2_b0 += a2_b0 * b2;
                                sum2_1_b0 += a2_b0 * b1;
                                sum2_12_b0 += a2_b0 * b12;
                                sum12_0_b0 += a12_b0 * b0;
                                sum12_1_b0 += a12_b0 * b1;
                                sum12_2_b0 += a12_b0 * b2;
                                sum12_12_b0 += a12_b0 * b12;
                            }
                        }
                    }
                    sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 - g1 * g2 * sum12_12_b0;
                    sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 + g2 * sum12_2_b0;
                    sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g1 * sum12_1_b0;
                    sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + sum12_0_b0;

                    out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                      lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                    out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                    out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                    out_ptr[out_b0_base_idx + 3] = sum12_b0 + bias12;
                }
            }
        }
    }
}


void _clifford_conv_2d_forward_kernel_vectorization(
    const int B, const int CI, const int LI1, const int LI2, const int N, const int CO,
    const int LO1, const int LO2, const int K1, const int K2, const int stride1, const int stride2,
    const int padding1, const int padding2, const int dilation1, const int dilation2,
    const int groups, const float *x_ptr, const float *w_ptr, const float *g_ptr,
    const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
#if defined(__x86_64__)
    if (dilation2 != 1) {
        _clifford_conv_2d_forward_unrolling_2b_associativity(
            B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2, padding1, padding2,
            dilation1, dilation2, groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
        return;
    }

    const int x_stride_li2 = N;
    const int x_stride_li1 = N * LI2;
    const int x_stride_ci = N * LI2 * LI1;
    const int x_stride_b = N * LI2 * LI1 * CI;

    const int w_stride_k1 = K2;
    const int w_stride_ci = K2 * K1;
    const int w_stride_co = K2 * K1 * CI;
    const int w_stride_n = K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo2 = N;
    const int out_stride_lo1 = N * LO2;
    const int out_stride_co = N * LO2 * LO1;
    const int out_stride_b = N * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];

    __m256 g1v = _mm256_set1_ps(g1);
    __m256 g2v = _mm256_set1_ps(g2);
    __m256 g12v = _mm256_mul_ps(g1v, g2v);
    __m256 mg1v = _mm256_set1_ps(-g1);
    __m256 mg2v = _mm256_set1_ps(-g2);
    __m256 mg12v = _mm256_mul_ps(mg1v, g2v);

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            float bias2 = bias_ptr == nullptr ? 0 : bias_ptr[2 * bias_stride_n + co_idx];
            float bias12 = bias_ptr == nullptr ? 0 : bias_ptr[3 * bias_stride_n + co_idx];
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    float sum12 = 0;

                    __m256 a0_b0 = _mm256_setzero_ps();
                    __m256 a1_b0 = _mm256_setzero_ps();
                    __m256 a2_b0 = _mm256_setzero_ps();
                    __m256 a12_b0 = _mm256_setzero_ps();
                    __m256 a0_b1 = _mm256_setzero_ps();
                    __m256 a1_b1 = _mm256_setzero_ps();
                    __m256 a2_b1 = _mm256_setzero_ps();
                    __m256 a12_b1 = _mm256_setzero_ps();
                    __m256 a0_b2 = _mm256_setzero_ps();
                    __m256 a1_b2 = _mm256_setzero_ps();
                    __m256 a2_b2 = _mm256_setzero_ps();
                    __m256 a12_b2 = _mm256_setzero_ps();
                    __m256 a0_b12 = _mm256_setzero_ps();
                    __m256 a1_b12 = _mm256_setzero_ps();
                    __m256 a2_b12 = _mm256_setzero_ps();
                    __m256 a12_b12 = _mm256_setzero_ps();


                    int k1_start =
                        std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k1_end = std::min(
                        K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                    int k2_start =
                        std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                    int k2_end = std::min(
                        K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);

                    for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                        for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                            int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                            int k2_idx = k2_start;
                            for (; k2_idx < k2_end-7; k2_idx+=8) {
                                int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                float a0, a1, a2, a12;
                                float b0, b1, b2, b12;
                                int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                 li1_idx * x_stride_li1 + li2_idx * x_stride_li2;

                                __m256 x0_init =
                                    _mm256_loadu_ps(a_base_idx + 0);  // [a0, b0, c0, d0, a1, b1, c1, d1]
                                __m256 x1_init =
                                    _mm256_loadu_ps(a_base_idx + 8);  // [a2, b2, c2, d2, a3, b3, c3, d3]
                                __m256 x2_init =
                                    _mm256_loadu_ps(a_base_idx + 16);  // [a4, b4, c4, d4, a5, b5, c5, d5]
                                __m256 x3_init =
                                    _mm256_loadu_ps(a_base_idx + 24);  // [a6, b6, c6, d6, a7, b7, c7, d7]

                                __m256 tmp0, tmp1, tmp2, tmp3;

                                tmp0 = _mm256_unpacklo_ps(x0_init, x1_init);  // [a0,a2,b0,b2 | a1,a3,b1,b3]
                                tmp1 = _mm256_unpackhi_ps(x0_init, x1_init);  // [c0,c2,d0,d2 | c1,c3,d1,d3]
                                tmp2 = _mm256_unpacklo_ps(x2_init, x3_init);  // [a4,a6,b4,b6 | a5,a7,b5,b7]
                                tmp3 = _mm256_unpackhi_ps(x2_init, x3_init);  // [c4,c6,d4,d6 | c5,c7,d5,d7]

                                __m256 m0, m1, m2, m3;

                                m0 = _mm256_shuffle_ps(
                                    tmp0, tmp2, _MM_SHUFFLE(1, 0, 1, 0));  // [a0, a2, a4, a6 | a1, a3, a5, a7]
                                m1 = _mm256_shuffle_ps(
                                    tmp0, tmp2, _MM_SHUFFLE(3, 2, 3, 2));  // [b0, b2, b4, b6 | b1, b3, b5, b7]
                                m2 = _mm256_shuffle_ps(
                                    tmp1, tmp3, _MM_SHUFFLE(1, 0, 1, 0));  // [c0, c2, c4, c6 | c1, c3, c5, c7]
                                m3 = _mm256_shuffle_ps(
                                    tmp1, tmp3, _MM_SHUFFLE(3, 2, 3, 2));  // [d0, d2, d4, d6 | d1, d3, d5, d7]
                                // We need to reorder [e0,e2,e4,e6, e1,e3,e5,e7] to [e0,e1,e2,e3,e4,e5,e6,e7]
                                // The indices for the source elements are (in memory order):
                                // Target index: 0  1  2  3  4  5  6  7
                                // Source index: 0  4  1  5  2  6  3  7
                                __m256i p_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

                                __m256 a0 = _mm256_permutevar8x32_ps(m0, p_idx);
                                __m256 a1 = _mm256_permutevar8x32_ps(m1, p_idx);
                                __m256 a2 = _mm256_permutevar8x32_ps(m2, p_idx);
                                __m256 a12 = _mm256_permutevar8x32_ps(m3, p_idx);
                                // a0 = x_ptr[a_base_idx + 0];
                                // a1 = x_ptr[a_base_idx + 1];
                                // a2 = x_ptr[a_base_idx + 2];
                                // a12 = x_ptr[a_base_idx + 3];
                                int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                 k1_idx * w_stride_k1 + k2_idx;

                                __m256 w0 = _mm256_loadu_ps(w_ptr + 0 * w_stride_n + b_base_idx);
                                __m256 w1 = _mm256_loadu_ps(w_ptr + 1 * w_stride_n + b_base_idx);
                                __m256 w2 = _mm256_loadu_ps(w_ptr + 2 * w_stride_n + b_base_idx);
                                __m256 w12 =
                                    _mm256_loadu_ps(w_ptr + 3 * w_stride_n + b_base_idx);

                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                a0_b0 = _mm256_fmadd_ps(a0, w0, a0_b0);
                                a1_b0 = _mm256_fmadd_ps(a1, w0, a1_b0);
                                a2_b0 = _mm256_fmadd_ps(a2, w0, a2_b0);
                                a12_b0 = _mm256_fmadd_ps(a12, w0, a12_b0);
                                a0_b1 = _mm256_fmadd_ps(a0, w1, a0_b1);
                                a1_b1 = _mm256_fmadd_ps(a1, w1, a1_b1);
                                a2_b1 = _mm256_fmadd_ps(a2, w1, a2_b1);
                                a12_b1 = _mm256_fmadd_ps(a12, w1, a12_b1);
                                a0_b2 = _mm256_fmadd_ps(a0, w2, a0_b2);
                                a1_b2 = _mm256_fmadd_ps(a1, w2, a1_b2);
                                a2_b2 = _mm256_fmadd_ps(a2, w2, a2_b2);
                                a12_b2 = _mm256_fmadd_ps(a12, w2, a12_b2);
                                a0_b12 = _mm256_fmadd_ps(a0, w12, a0_b12);
                                a1_b12 = _mm256_fmadd_ps(a1, w12, a1_b12);
                                a2_b12 = _mm256_fmadd_ps(a2, w12, a2_b12);
                                a12_b12 = _mm256_fmadd_ps(a12, w12, a12_b12);

                                // sum0 += a0 * b0 + g1 * a1 * b1 + g2 * a2 * b2 - g1 * g2 * a12 * b12;
                                // sum1 += a0 * b1 + a1 * b0 - g2 * a2 * b12 + g2 * a12 * b2;
                                // sum2 += a0 * b2 + g1 * a1 * b12 + a2 * b0 - g1 * a12 * b1;
                                // sum12 += a0 * b12 + a1 * b2 - a2 * b1 + a12 * b0;
                            }
                            for (; k2_idx < k2_end; k2_idx++) {
                                int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                float a0, a1, a2, a12;
                                float b0, b1, b2, b12;
                                int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                 li1_idx * x_stride_li1 + li2_idx * x_stride_li2;

                                a0 = x_ptr[a_base_idx + 0];
                                a1 = x_ptr[a_base_idx + 1];
                                a2 = x_ptr[a_base_idx + 2];
                                a12 = x_ptr[a_base_idx + 3];
                                int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                 k1_idx * w_stride_k1 + k2_idx;

                                b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                b12 = w_ptr[3 * w_stride_n + b_base_idx];

                                a0_b0 = _mm256_fmadd_ps(_mm256_set1_ps(a0), _mm256_set1_ps(b0), a0_b0);
                                a1_b0 = _mm256_fmadd_ps(_mm256_set1_ps(a1), _mm256_set1_ps(b0), a1_b0);
                                a2_b0 = _mm256_fmadd_ps(_mm256_set1_ps(a2), _mm256_set1_ps(b0), a2_b0);
                                a12_b0 =
                                    _mm256_fmadd_ps(_mm256_set1_ps(a12), _mm256_set1_ps(b0), a12_b0);
                                a0_b1 = _mm256_fmadd_ps(_mm256_set1_ps(a0), _mm256_set1_ps(b1), a0_b1);
                                a1_b1 = _mm256_fmadd_ps(_mm256_set1_ps(a1), _mm256_set1_ps(b1), a1_b1);
                                a2_b1 = _mm256_fmadd_ps(_mm256_set1_ps(a2), _mm256
                        }
                    }

                    a1_b1 = _mm256_mul_ps(a1_b1, g1v);
                    a2_b2 = _mm256_mul_ps(a2_b2, g2v);
                    a12_b12 = _mm256_mul_ps(a12_b12, mg12v);
                    a2_b12 = _mm256_mul_ps(a2_b12, mg2v);
                    a12_b2 = _mm256_mul_ps(a12_b2, g2v);
                    a1_b12 = _mm256_mul_ps(a1_b12, g1v);
                    a12_b1 = _mm256_mul_ps(a12_b1, mg1v);

                    __m256 sum0v = a0_b0 + a1_b1 + a2_b2 + a12_b12;
                    __m256 sum1v = a0_b1 + a1_b0 + a2_b12 + a12_b2;
                    __m256 sum2v = a0_b2 + a1_b12 + a2_b0 + a12_b1;
                    __m256 sum12v = a0_b12 + a1_b2 + a2_b1 + a12_b0;

                    sum0v = _mm256_hadd_ps(sum0v, sum0v);
                    sum1v = _mm256_hadd_ps(sum1v, sum1v);
                    sum2v = _mm256_hadd_ps(sum2v, sum2v);
                    sum12v = _mm256_hadd_ps(sum12v, sum12v);

                    sum0 += sum0v[0] + sum0v[1] + sum0v[4] + sum0v[5];
                    sum1 += sum1v[0] + sum1v[1] + sum1v[4] + sum1v[5];
                    sum2 += sum2v[0] + sum2v[1] + sum2v[4] + sum2v[5];
                    sum12 += sum12v[0] + sum12v[1] + sum12v[4] + sum12v[5];


                    int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                       lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2;
                    out_ptr[out_base_idx + 0] = sum0 + bias0;
                    out_ptr[out_base_idx + 1] = sum1 + bias1;
                    out_ptr[out_base_idx + 2] = sum2 + bias2;
                    out_ptr[out_base_idx + 3] = sum12 + bias12;
                }
            }
        }
    }

#else
    _clifford_conv_2d_forward_unrolling_2b_associativity(
        B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2, padding1, padding2,
        dilation1, dilation2, groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
#endif
}


void _clifford_conv_2d_forward(const int B, const int CI, const int LI1, const int LI2, const int N,
                               const int CO, const int LO1, const int LO2, const int K1,
                               const int K2, const int stride1, const int stride2,
                               const int padding1, const int padding2, const int dilation1,
                               const int dilation2, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr) {
    _clifford_conv_2d_forward_unrolling_2b_associativity_vector(
        B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2, padding1, padding2, dilation1,
        dilation2, groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_conv_2d_forward> map_clifford_conv_2d_forward = {
    {"baseline", _clifford_conv_2d_forward_baseline},
    {"first_optimization", _clifford_conv_2d_forward_first_optimization},
    // {"2co", _clifford_conv_2d_forward_2co_first_optimization},
    // {"unroll_compute", _clifford_conv_2d_forward_unroll_compute},
    // {"unroll_compute_optimized", _clifford_conv_2d_forward_unroll_compute_optimized},
    // {"unrolling_2b_associativity", _clifford_conv_2d_forward_unrolling_2b_associativity},
    {"unrolling_4b_associativity", _clifford_conv_2d_forward_unrolling_4b_associativity},
    // {"second_optimization", _clifford_conv_2d_forward_second_mem},
    {"vectorized_2b", _clifford_conv_2d_forward_unrolling_2b_associativity_vector},
};
