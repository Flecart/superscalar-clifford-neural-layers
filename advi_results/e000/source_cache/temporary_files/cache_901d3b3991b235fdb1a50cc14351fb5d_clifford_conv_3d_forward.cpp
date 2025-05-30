#include "cliffordconv.h"
#include "cliffordkernels.h"

#ifdef __x86_64__
#include "immintrin.h"
#endif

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
void _clifford_conv_3d_forward_unroll_kernel(
    const int B, const int CI, const int LI1, const int LI2, const int LI3, const int N,
    const int CO, const int LO1, const int LO2, const int LO3, const int K1, const int K2,
    const int K3, const int stride1, const int stride2, const int stride3, const int padding1,
    const int padding2, const int padding3, const int dilation1, const int dilation2,
    const int dilation3, const int groups, const float *x_ptr, const float *w_ptr,
    const float *g_ptr, const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li3 = N;
    const int x_stride_li2 = N * LI3;
    const int x_stride_li1 = N * LI3 * LI2;
    const int x_stride_ci = N * LI3 * LI2 * LI1;
    const int x_stride_b = N * LI3 * LI2 * LI1 * CI;

    const int w_stride_k2 = K3;
    const int w_stride_k1 = K3 * K2;
    const int w_stride_ci = K3 * K2 * K1;
    const int w_stride_co = K3 * K2 * K1 * CI;
    const int w_stride_n = K3 * K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo3 = N;
    const int out_stride_lo2 = N * LO3;
    const int out_stride_lo1 = N * LO3 * LO2;
    const int out_stride_co = N * LO3 * LO2 * LO1;
    const int out_stride_b = N * LO3 * LO2 * LO1 * CO;

    const float g1 = g_ptr[0];
    const float g2 = g_ptr[1];
    const float g3 = g_ptr[2];
    const float g12 = g1 * g2;
    const float g13 = g1 * g3;
    const float g23 = g2 * g3;
    const float g123 = g1 * g2 * g3;

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = 0;
            float bias1 = 0;
            float bias2 = 0;
            float bias3 = 0;
            float bias12 = 0;
            float bias13 = 0;
            float bias23 = 0;
            float bias123 = 0;
            if (bias_ptr != nullptr) {
                bias0 = bias_ptr[0 * bias_stride_n + co_idx];
                bias1 = bias_ptr[1 * bias_stride_n + co_idx];
                bias2 = bias_ptr[2 * bias_stride_n + co_idx];
                bias3 = bias_ptr[3 * bias_stride_n + co_idx];
                bias12 = bias_ptr[4 * bias_stride_n + co_idx];
                bias13 = bias_ptr[5 * bias_stride_n + co_idx];
                bias23 = bias_ptr[6 * bias_stride_n + co_idx];
                bias123 = bias_ptr[7 * bias_stride_n + co_idx];
            }
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < LO3; lo3_idx++) {
                        float sum0 = 0;
                        float sum1 = 0;
                        float sum2 = 0;
                        float sum3 = 0;
                        float sum12 = 0;
                        float sum13 = 0;
                        float sum23 = 0;
                        float sum123 = 0;
                        int k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        int k1_end = std::min(
                            K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        int k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        int k2_end = std::min(
                            K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        int k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        int k3_end = std::min(
                            K3, (LI3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        int li3_idx =
                                            lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                        float a0, a1, a2, a3, a12, a13, a23, a123;
                                        float b0, b1, b2, b3, b12, b13, b23, b123;
                                        int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                         li1_idx * x_stride_li1 +
                                                         li2_idx * x_stride_li2 +
                                                         li3_idx * x_stride_li3;
                                        a0 = x_ptr[a_base_idx + 0];
                                        a1 = x_ptr[a_base_idx + 1];
                                        a2 = x_ptr[a_base_idx + 2];
                                        a3 = x_ptr[a_base_idx + 3];
                                        a12 = x_ptr[a_base_idx + 4];
                                        a13 = x_ptr[a_base_idx + 5];
                                        a23 = x_ptr[a_base_idx + 6];
                                        a123 = x_ptr[a_base_idx + 7];
                                        int b_base_idx =
                                            co_idx * w_stride_co + ci_idx * w_stride_ci +
                                            k1_idx * w_stride_k1 + k2_idx * w_stride_k2 + k3_idx;
                                        b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                        b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                        b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                        b3 = w_ptr[3 * w_stride_n + b_base_idx];
                                        b12 = w_ptr[4 * w_stride_n + b_base_idx];
                                        b13 = w_ptr[5 * w_stride_n + b_base_idx];
                                        b23 = w_ptr[6 * w_stride_n + b_base_idx];
                                        b123 = w_ptr[7 * w_stride_n + b_base_idx];

                                        sum0 += a0 * b0;
                                        sum1 += a0 * b1;
                                        sum12 += a0 * b12;
                                        sum123 += a0 * b123;
                                        sum13 += a0 * b13;
                                        sum2 += a0 * b2;
                                        sum23 += a0 * b23;
                                        sum3 += a0 * b3;
                                        sum0 -= g123 * a123 * b123;
                                        sum1 -= g23 * a123 * b23;
                                        sum12 += g3 * a123 * b3;
                                        sum123 += a123 * b0;
                                        sum13 -= g2 * a123 * b2;
                                        sum2 += g13 * a123 * b13;
                                        sum23 += g1 * a123 * b1;
                                        sum3 -= g12 * a123 * b12;
                                        sum0 -= g12 * a12 * b12;
                                        sum1 += g2 * a12 * b2;
                                        sum12 += a12 * b0;
                                        sum123 += a12 * b3;
                                        sum13 += g2 * a12 * b23;
                                        sum2 -= g1 * a12 * b1;
                                        sum23 -= g1 * a12 * b13;
                                        sum3 -= g12 * a12 * b123;
                                        sum0 -= g13 * a13 * b13;
                                        sum1 += g3 * a13 * b3;
                                        sum12 -= g3 * a13 * b23;
                                        sum123 -= a13 * b2;
                                        sum13 += a13 * b0;
                                        sum2 += g13 * a13 * b123;
                                        sum23 += g1 * a13 * b12;
                                        sum3 -= g1 * a13 * b1;
                                        sum0 += g1 * a1 * b1;
                                        sum1 += a1 * b0;
                                        sum12 += a1 * b2;
                                        sum123 += a1 * b23;
                                        sum13 += a1 * b3;
                                        sum2 += g1 * a1 * b12;
                                        sum23 += g1 * a1 * b123;
                                        sum3 += g1 * a1 * b13;
                                        sum0 -= g23 * a23 * b23;
                                        sum1 -= g23 * a23 * b123;
                                        sum12 += g3 * a23 * b13;
                                        sum123 += a23 * b1;
                                        sum13 -= g2 * a23 * b12;
                                        sum2 += g3 * a23 * b3;
                                        sum23 += a23 * b0;
                                        sum3 -= g2 * a23 * b2;
                                        sum0 += g2 * a2 * b2;
                                        sum1 -= g2 * a2 * b12;
                                        sum12 -= a2 * b1;
                                        sum123 -= a2 * b13;
                                        sum13 -= g2 * a2 * b123;
                                        sum2 += a2 * b0;
                                        sum23 += a2 * b3;
                                        sum3 += g2 * a2 * b23;
                                        sum0 += g3 * a3 * b3;
                                        sum1 -= g3 * a3 * b13;
                                        sum12 += g3 * a3 * b123;
                                        sum123 += a3 * b12;
                                        sum13 -= a3 * b1;
                                        sum2 -= g3 * a3 * b23;
                                        sum23 -= a3 * b2;
                                        sum3 += a3 * b0;
                                    }
                                }
                            }
                        }
                        int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                           lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                           lo3_idx * out_stride_lo3;
                        out_ptr[out_base_idx + 0] = sum0 + bias0;
                        out_ptr[out_base_idx + 1] = sum1 + bias1;
                        out_ptr[out_base_idx + 2] = sum2 + bias2;
                        out_ptr[out_base_idx + 3] = sum3 + bias3;
                        out_ptr[out_base_idx + 4] = sum12 + bias12;
                        out_ptr[out_base_idx + 5] = sum13 + bias13;
                        out_ptr[out_base_idx + 6] = sum23 + bias23;
                        out_ptr[out_base_idx + 7] = sum123 + bias123;
                    }
                }
            }
        }
    }
}

void _clifford_conv_3d_forward_unroll_kernel_optimized(
    const int B, const int CI, const int LI1, const int LI2, const int LI3, const int N,
    const int CO, const int LO1, const int LO2, const int LO3, const int K1, const int K2,
    const int K3, const int stride1, const int stride2, const int stride3, const int padding1,
    const int padding2, const int padding3, const int dilation1, const int dilation2,
    const int dilation3, const int groups, const float *x_ptr, const float *w_ptr,
    const float *g_ptr, const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li3 = N;
    const int x_stride_li2 = N * LI3;
    const int x_stride_li1 = N * LI3 * LI2;
    const int x_stride_ci = N * LI3 * LI2 * LI1;
    const int x_stride_b = N * LI3 * LI2 * LI1 * CI;

    const int w_stride_k2 = K3;
    const int w_stride_k1 = K3 * K2;
    const int w_stride_ci = K3 * K2 * K1;
    const int w_stride_co = K3 * K2 * K1 * CI;
    const int w_stride_n = K3 * K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo3 = N;
    const int out_stride_lo2 = N * LO3;
    const int out_stride_lo1 = N * LO3 * LO2;
    const int out_stride_co = N * LO3 * LO2 * LO1;
    const int out_stride_b = N * LO3 * LO2 * LO1 * CO;

    const float g1 = g_ptr[0];
    const float g2 = g_ptr[1];
    const float g3 = g_ptr[2];
    const float g12 = g1 * g2;
    const float g13 = g1 * g3;
    const float g23 = g2 * g3;
    const float g123 = g1 * g2 * g3;

    float bias0;
    float bias1;
    float bias2;
    float bias3;
    float bias12;
    float bias13;
    float bias23;
    float bias123;

    float sum0_0_b0;
    float sum0_1_b0;
    float sum0_2_b0;
    float sum0_3_b0;
    float sum0_12_b0;
    float sum0_13_b0;
    float sum0_23_b0;
    float sum0_123_b0;

    float sum1_0_b0;
    float sum1_1_b0;
    float sum1_2_b0;
    float sum1_3_b0;
    float sum1_12_b0;
    float sum1_13_b0;
    float sum1_23_b0;
    float sum1_123_b0;

    float sum2_0_b0;
    float sum2_1_b0;
    float sum2_2_b0;
    float sum2_3_b0;
    float sum2_12_b0;
    float sum2_13_b0;
    float sum2_23_b0;
    float sum2_123_b0;

    float sum3_0_b0;
    float sum3_1_b0;
    float sum3_2_b0;
    float sum3_3_b0;
    float sum3_12_b0;
    float sum3_13_b0;
    float sum3_23_b0;
    float sum3_123_b0;

    float sum12_0_b0;
    float sum12_1_b0;
    float sum12_2_b0;
    float sum12_3_b0;
    float sum12_12_b0;
    float sum12_13_b0;
    float sum12_23_b0;
    float sum12_123_b0;

    float sum13_0_b0;
    float sum13_1_b0;
    float sum13_2_b0;
    float sum13_3_b0;
    float sum13_12_b0;
    float sum13_13_b0;
    float sum13_23_b0;
    float sum13_123_b0;

    float sum23_0_b0;
    float sum23_1_b0;
    float sum23_2_b0;
    float sum23_3_b0;
    float sum23_12_b0;
    float sum23_13_b0;
    float sum23_23_b0;
    float sum23_123_b0;

    float sum123_0_b0;
    float sum123_1_b0;
    float sum123_2_b0;
    float sum123_3_b0;
    float sum123_12_b0;
    float sum123_13_b0;
    float sum123_23_b0;
    float sum123_123_b0;
    float sum0_b0;
    float sum1_b0;
    float sum2_b0;
    float sum3_b0;
    float sum12_b0;
    float sum13_b0;
    float sum23_b0;
    float sum123_b0;

    int k1_start, k1_end, k2_start, k2_end, k3_start, k3_end;
    int li1_idx, li2_idx, li3_idx;

    int a_b0_base_idx;
    int b_base_idx;
    int out_b0_base_idx;

    float a0_b0, a1_b0, a2_b0, a3_b0, a12_b0, a13_b0, a23_b0, a123_b0;
    float b0, b1, b2, b3, b12, b13, b23, b123;

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = 0;
            bias1 = 0;
            bias2 = 0;
            bias3 = 0;
            bias12 = 0;
            bias13 = 0;
            bias23 = 0;
            bias123 = 0;
            if (bias_ptr != nullptr) {
                bias0 = bias_ptr[0 * bias_stride_n + co_idx];
                bias1 = bias_ptr[1 * bias_stride_n + co_idx];
                bias2 = bias_ptr[2 * bias_stride_n + co_idx];
                bias3 = bias_ptr[3 * bias_stride_n + co_idx];
                bias12 = bias_ptr[4 * bias_stride_n + co_idx];
                bias13 = bias_ptr[5 * bias_stride_n + co_idx];
                bias23 = bias_ptr[6 * bias_stride_n + co_idx];
                bias123 = bias_ptr[7 * bias_stride_n + co_idx];
            }
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < LO3; lo3_idx++) {
                        sum0_0_b0 = 0;
                        sum0_1_b0 = 0;
                        sum0_2_b0 = 0;
                        sum0_3_b0 = 0;
                        sum0_12_b0 = 0;
                        sum0_13_b0 = 0;
                        sum0_23_b0 = 0;
                        sum0_123_b0 = 0;

                        sum1_0_b0 = 0;
                        sum1_1_b0 = 0;
                        sum1_2_b0 = 0;
                        sum1_3_b0 = 0;
                        sum1_12_b0 = 0;
                        sum1_13_b0 = 0;
                        sum1_23_b0 = 0;
                        sum1_123_b0 = 0;

                        sum2_0_b0 = 0;
                        sum2_1_b0 = 0;
                        sum2_2_b0 = 0;
                        sum2_3_b0 = 0;
                        sum2_12_b0 = 0;
                        sum2_13_b0 = 0;
                        sum2_23_b0 = 0;
                        sum2_123_b0 = 0;

                        sum3_0_b0 = 0;
                        sum3_1_b0 = 0;
                        sum3_2_b0 = 0;
                        sum3_3_b0 = 0;
                        sum3_12_b0 = 0;
                        sum3_13_b0 = 0;
                        sum3_23_b0 = 0;
                        sum3_123_b0 = 0;

                        sum12_0_b0 = 0;
                        sum12_1_b0 = 0;
                        sum12_2_b0 = 0;
                        sum12_3_b0 = 0;
                        sum12_12_b0 = 0;
                        sum12_13_b0 = 0;
                        sum12_23_b0 = 0;
                        sum12_123_b0 = 0;

                        sum13_0_b0 = 0;
                        sum13_1_b0 = 0;
                        sum13_2_b0 = 0;
                        sum13_3_b0 = 0;
                        sum13_12_b0 = 0;
                        sum13_13_b0 = 0;
                        sum13_23_b0 = 0;
                        sum13_123_b0 = 0;

                        sum23_0_b0 = 0;
                        sum23_1_b0 = 0;
                        sum23_2_b0 = 0;
                        sum23_3_b0 = 0;
                        sum23_12_b0 = 0;
                        sum23_13_b0 = 0;
                        sum23_23_b0 = 0;
                        sum23_123_b0 = 0;

                        sum123_0_b0 = 0;
                        sum123_1_b0 = 0;
                        sum123_2_b0 = 0;
                        sum123_3_b0 = 0;
                        sum123_12_b0 = 0;
                        sum123_13_b0 = 0;
                        sum123_23_b0 = 0;
                        sum123_123_b0 = 0;

                        k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k1_end = std::min(
                            K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k2_end = std::min(
                            K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        k3_end = std::min(
                            K3, (LI3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        li3_idx = lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                        a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                        li1_idx * x_stride_li1 +
                                                        li2_idx * x_stride_li2 +
                                                        li3_idx * x_stride_li3;
                                        a0_b0 = x_ptr[a_b0_base_idx + 0];
                                        a1_b0 = x_ptr[a_b0_base_idx + 1];
                                        a2_b0 = x_ptr[a_b0_base_idx + 2];
                                        a3_b0 = x_ptr[a_b0_base_idx + 3];
                                        a12_b0 = x_ptr[a_b0_base_idx + 4];
                                        a13_b0 = x_ptr[a_b0_base_idx + 5];
                                        a23_b0 = x_ptr[a_b0_base_idx + 6];
                                        a123_b0 = x_ptr[a_b0_base_idx + 7];
                                        b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                     k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                     k3_idx;
                                        b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                        b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                        b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                        b3 = w_ptr[3 * w_stride_n + b_base_idx];
                                        b12 = w_ptr[4 * w_stride_n + b_base_idx];
                                        b13 = w_ptr[5 * w_stride_n + b_base_idx];
                                        b23 = w_ptr[6 * w_stride_n + b_base_idx];
                                        b123 = w_ptr[7 * w_stride_n + b_base_idx];

                                        sum0_0_b0 += a0_b0 * b0;
                                        sum0_1_b0 += a0_b0 * b1;
                                        sum0_2_b0 += a0_b0 * b2;
                                        sum0_3_b0 += a0_b0 * b3;
                                        sum0_12_b0 += a0_b0 * b12;
                                        sum0_13_b0 += a0_b0 * b13;
                                        sum0_23_b0 += a0_b0 * b23;
                                        sum0_123_b0 += a0_b0 * b123;

                                        sum1_0_b0 += a1_b0 * b0;
                                        sum1_1_b0 += a1_b0 * b1;
                                        sum1_2_b0 += a1_b0 * b2;
                                        sum1_3_b0 += a1_b0 * b3;
                                        sum1_12_b0 += a1_b0 * b12;
                                        sum1_13_b0 += a1_b0 * b13;
                                        sum1_23_b0 += a1_b0 * b23;
                                        sum1_123_b0 += a1_b0 * b123;

                                        sum2_0_b0 += a2_b0 * b0;
                                        sum2_1_b0 += a2_b0 * b1;
                                        sum2_2_b0 += a2_b0 * b2;
                                        sum2_3_b0 += a2_b0 * b3;
                                        sum2_12_b0 += a2_b0 * b12;
                                        sum2_13_b0 += a2_b0 * b13;
                                        sum2_23_b0 += a2_b0 * b23;
                                        sum2_123_b0 += a2_b0 * b123;

                                        sum3_0_b0 += a3_b0 * b0;
                                        sum3_1_b0 += a3_b0 * b1;
                                        sum3_2_b0 += a3_b0 * b2;
                                        sum3_3_b0 += a3_b0 * b3;
                                        sum3_12_b0 += a3_b0 * b12;
                                        sum3_13_b0 += a3_b0 * b13;
                                        sum3_23_b0 += a3_b0 * b23;
                                        sum3_123_b0 += a3_b0 * b123;

                                        sum12_0_b0 += a12_b0 * b0;
                                        sum12_1_b0 += a12_b0 * b1;
                                        sum12_2_b0 += a12_b0 * b2;
                                        sum12_3_b0 += a12_b0 * b3;
                                        sum12_12_b0 += a12_b0 * b12;
                                        sum12_13_b0 += a12_b0 * b13;
                                        sum12_23_b0 += a12_b0 * b23;
                                        sum12_123_b0 += a12_b0 * b123;

                                        sum13_0_b0 += a13_b0 * b0;
                                        sum13_1_b0 += a13_b0 * b1;
                                        sum13_2_b0 += a13_b0 * b2;
                                        sum13_3_b0 += a13_b0 * b3;
                                        sum13_12_b0 += a13_b0 * b12;
                                        sum13_13_b0 += a13_b0 * b13;
                                        sum13_23_b0 += a13_b0 * b23;
                                        sum13_123_b0 += a13_b0 * b123;

                                        sum23_0_b0 += a23_b0 * b0;
                                        sum23_1_b0 += a23_b0 * b1;
                                        sum23_2_b0 += a23_b0 * b2;
                                        sum23_3_b0 += a23_b0 * b3;
                                        sum23_12_b0 += a23_b0 * b12;
                                        sum23_13_b0 += a23_b0 * b13;
                                        sum23_23_b0 += a23_b0 * b23;
                                        sum23_123_b0 += a23_b0 * b123;

                                        sum123_0_b0 += a123_b0 * b0;
                                        sum123_1_b0 += a123_b0 * b1;
                                        sum123_2_b0 += a123_b0 * b2;
                                        sum123_3_b0 += a123_b0 * b3;
                                        sum123_12_b0 += a123_b0 * b12;
                                        sum123_13_b0 += a123_b0 * b13;
                                        sum123_23_b0 += a123_b0 * b23;
                                        sum123_123_b0 += a123_b0 * b123;
                                    }
                                }
                            }
                        }
                        sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 + g3 * sum3_3_b0 -
                                  g12 * sum12_12_b0 - g13 * sum13_13_b0 - g23 * sum23_23_b0 -
                                  g123 * sum123_123_b0;

                        sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 - g3 * sum3_13_b0 +
                                  g2 * sum12_2_b0 + g3 * sum13_3_b0 - g23 * sum23_123_b0 -
                                  g23 * sum123_23_b0;

                        sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g3 * sum3_23_b0 -
                                  g1 * sum12_1_b0 + g13 * sum13_123_b0 + g3 * sum23_3_b0 +
                                  g13 * sum123_13_b0;

                        sum3_b0 = sum0_3_b0 + g1 * sum1_13_b0 + g2 * sum2_23_b0 + sum3_0_b0 -
                                  g12 * sum12_123_b0 - g1 * sum13_1_b0 - g2 * sum23_2_b0 -
                                  g12 * sum123_12_b0;

                        sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + g3 * sum3_123_b0 +
                                   sum12_0_b0 - g3 * sum13_23_b0 + g3 * sum23_13_b0 +
                                   g3 * sum123_3_b0;

                        sum13_b0 = sum0_13_b0 + sum1_3_b0 - g2 * sum2_123_b0 - sum3_1_b0 +
                                   g2 * sum12_23_b0 + sum13_0_b0 - g2 * sum23_12_b0 -
                                   g2 * sum123_2_b0;

                        sum23_b0 = sum0_23_b0 + g1 * sum1_123_b0 + sum2_3_b0 - sum3_2_b0 -
                                   g1 * sum12_13_b0 + g1 * sum13_12_b0 + sum23_0_b0 +
                                   g1 * sum123_1_b0;

                        sum123_b0 = sum0_123_b0 + sum1_23_b0 - sum2_13_b0 + sum3_12_b0 +
                                    sum12_3_b0 - sum13_2_b0 + sum23_1_b0 + sum123_0_b0;

                        out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                          lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                          lo3_idx * out_stride_lo3;
                        out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                        out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                        out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                        out_ptr[out_b0_base_idx + 3] = sum3_b0 + bias3;
                        out_ptr[out_b0_base_idx + 4] = sum12_b0 + bias12;
                        out_ptr[out_b0_base_idx + 5] = sum13_b0 + bias13;
                        out_ptr[out_b0_base_idx + 6] = sum23_b0 + bias23;
                        out_ptr[out_b0_base_idx + 7] = sum123_b0 + bias123;
                    }
                }
            }
        }
    }
}

void _clifford_conv_3d_forward_unrolling_2b_associativity(
    const int B, const int CI, const int LI1, const int LI2, const int LI3, const int N,
    const int CO, const int LO1, const int LO2, const int LO3, const int K1, const int K2,
    const int K3, const int stride1, const int stride2, const int stride3, const int padding1,
    const int padding2, const int padding3, const int dilation1, const int dilation2,
    const int dilation3, const int groups, const float *x_ptr, const float *w_ptr,
    const float *g_ptr, const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li3 = N;
    const int x_stride_li2 = N * LI3;
    const int x_stride_li1 = N * LI3 * LI2;
    const int x_stride_ci = N * LI3 * LI2 * LI1;
    const int x_stride_b = N * LI3 * LI2 * LI1 * CI;

    const int w_stride_k2 = K3;
    const int w_stride_k1 = K3 * K2;
    const int w_stride_ci = K3 * K2 * K1;
    const int w_stride_co = K3 * K2 * K1 * CI;
    const int w_stride_n = K3 * K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo3 = N;
    const int out_stride_lo2 = N * LO3;
    const int out_stride_lo1 = N * LO3 * LO2;
    const int out_stride_co = N * LO3 * LO2 * LO1;
    const int out_stride_b = N * LO3 * LO2 * LO1 * CO;

    const float g1 = g_ptr[0];
    const float g2 = g_ptr[1];
    const float g3 = g_ptr[2];
    const float g12 = g1 * g2;
    const float g13 = g1 * g3;
    const float g23 = g2 * g3;
    const float g123 = g1 * g2 * g3;

    float bias0;
    float bias1;
    float bias2;
    float bias3;
    float bias12;
    float bias13;
    float bias23;
    float bias123;

    float sum0_0_b0;
    float sum0_1_b0;
    float sum0_2_b0;
    float sum0_3_b0;
    float sum0_12_b0;
    float sum0_13_b0;
    float sum0_23_b0;
    float sum0_123_b0;
    float sum1_0_b0;
    float sum1_1_b0;
    float sum1_2_b0;
    float sum1_3_b0;
    float sum1_12_b0;
    float sum1_13_b0;
    float sum1_23_b0;
    float sum1_123_b0;
    float sum2_0_b0;
    float sum2_1_b0;
    float sum2_2_b0;
    float sum2_3_b0;
    float sum2_12_b0;
    float sum2_13_b0;
    float sum2_23_b0;
    float sum2_123_b0;
    float sum3_0_b0;
    float sum3_1_b0;
    float sum3_2_b0;
    float sum3_3_b0;
    float sum3_12_b0;
    float sum3_13_b0;
    float sum3_23_b0;
    float sum3_123_b0;
    float sum12_0_b0;
    float sum12_1_b0;
    float sum12_2_b0;
    float sum12_3_b0;
    float sum12_12_b0;
    float sum12_13_b0;
    float sum12_23_b0;
    float sum12_123_b0;
    float sum13_0_b0;
    float sum13_1_b0;
    float sum13_2_b0;
    float sum13_3_b0;
    float sum13_12_b0;
    float sum13_13_b0;
    float sum13_23_b0;
    float sum13_123_b0;
    float sum23_0_b0;
    float sum23_1_b0;
    float sum23_2_b0;
    float sum23_3_b0;
    float sum23_12_b0;
    float sum23_13_b0;
    float sum23_23_b0;
    float sum23_123_b0;
    float sum123_0_b0;
    float sum123_1_b0;
    float sum123_2_b0;
    float sum123_3_b0;
    float sum123_12_b0;
    float sum123_13_b0;
    float sum123_23_b0;
    float sum123_123_b0;
    float sum0_b0;
    float sum1_b0;
    float sum2_b0;
    float sum3_b0;
    float sum12_b0;
    float sum13_b0;
    float sum23_b0;
    float sum123_b0;

    float sum0_0_b1;
    float sum0_1_b1;
    float sum0_2_b1;
    float sum0_3_b1;
    float sum0_12_b1;
    float sum0_13_b1;
    float sum0_23_b1;
    float sum0_123_b1;
    float sum1_0_b1;
    float sum1_1_b1;
    float sum1_2_b1;
    float sum1_3_b1;
    float sum1_12_b1;
    float sum1_13_b1;
    float sum1_23_b1;
    float sum1_123_b1;
    float sum2_0_b1;
    float sum2_1_b1;
    float sum2_2_b1;
    float sum2_3_b1;
    float sum2_12_b1;
    float sum2_13_b1;
    float sum2_23_b1;
    float sum2_123_b1;
    float sum3_0_b1;
    float sum3_1_b1;
    float sum3_2_b1;
    float sum3_3_b1;
    float sum3_12_b1;
    float sum3_13_b1;
    float sum3_23_b1;
    float sum3_123_b1;
    float sum12_0_b1;
    float sum12_1_b1;
    float sum12_2_b1;
    float sum12_3_b1;
    float sum12_12_b1;
    float sum12_13_b1;
    float sum12_23_b1;
    float sum12_123_b1;
    float sum13_0_b1;
    float sum13_1_b1;
    float sum13_2_b1;
    float sum13_3_b1;
    float sum13_12_b1;
    float sum13_13_b1;
    float sum13_23_b1;
    float sum13_123_b1;
    float sum23_0_b1;
    float sum23_1_b1;
    float sum23_2_b1;
    float sum23_3_b1;
    float sum23_12_b1;
    float sum23_13_b1;
    float sum23_23_b1;
    float sum23_123_b1;
    float sum123_0_b1;
    float sum123_1_b1;
    float sum123_2_b1;
    float sum123_3_b1;
    float sum123_12_b1;
    float sum123_13_b1;
    float sum123_23_b1;
    float sum123_123_b1;
    float sum0_b1;
    float sum1_b1;
    float sum2_b1;
    float sum3_b1;
    float sum12_b1;
    float sum13_b1;
    float sum23_b1;
    float sum123_b1;

    int k1_start, k1_end, k2_start, k2_end, k3_start, k3_end;
    int li1_idx, li2_idx, li3_idx;

    int a_b0_base_idx, a_b1_base_idx;
    int b_base_idx;
    int out_b0_base_idx, out_b1_base_idx;

    float a0_b0, a1_b0, a2_b0, a3_b0, a12_b0, a13_b0, a23_b0, a123_b0;
    float a0_b1, a1_b1, a2_b1, a3_b1, a12_b1, a13_b1, a23_b1, a123_b1;
    float b0, b1, b2, b3, b12, b13, b23, b123;

    int b_idx = 0;
    for (; b_idx < B - 1; b_idx += 2) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = 0;
            bias1 = 0;
            bias2 = 0;
            bias3 = 0;
            bias12 = 0;
            bias13 = 0;
            bias23 = 0;
            bias123 = 0;
            if (bias_ptr != nullptr) {
                bias0 = bias_ptr[0 * bias_stride_n + co_idx];
                bias1 = bias_ptr[1 * bias_stride_n + co_idx];
                bias2 = bias_ptr[2 * bias_stride_n + co_idx];
                bias3 = bias_ptr[3 * bias_stride_n + co_idx];
                bias12 = bias_ptr[4 * bias_stride_n + co_idx];
                bias13 = bias_ptr[5 * bias_stride_n + co_idx];
                bias23 = bias_ptr[6 * bias_stride_n + co_idx];
                bias123 = bias_ptr[7 * bias_stride_n + co_idx];
            }
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < LO3; lo3_idx++) {
                        sum0_0_b0 = 0;
                        sum0_1_b0 = 0;
                        sum0_2_b0 = 0;
                        sum0_3_b0 = 0;
                        sum0_12_b0 = 0;
                        sum0_13_b0 = 0;
                        sum0_23_b0 = 0;
                        sum0_123_b0 = 0;
                        sum1_0_b0 = 0;
                        sum1_1_b0 = 0;
                        sum1_2_b0 = 0;
                        sum1_3_b0 = 0;
                        sum1_12_b0 = 0;
                        sum1_13_b0 = 0;
                        sum1_23_b0 = 0;
                        sum1_123_b0 = 0;
                        sum2_0_b0 = 0;
                        sum2_1_b0 = 0;
                        sum2_2_b0 = 0;
                        sum2_3_b0 = 0;
                        sum2_12_b0 = 0;
                        sum2_13_b0 = 0;
                        sum2_23_b0 = 0;
                        sum2_123_b0 = 0;
                        sum3_0_b0 = 0;
                        sum3_1_b0 = 0;
                        sum3_2_b0 = 0;
                        sum3_3_b0 = 0;
                        sum3_12_b0 = 0;
                        sum3_13_b0 = 0;
                        sum3_23_b0 = 0;
                        sum3_123_b0 = 0;
                        sum12_0_b0 = 0;
                        sum12_1_b0 = 0;
                        sum12_2_b0 = 0;
                        sum12_3_b0 = 0;
                        sum12_12_b0 = 0;
                        sum12_13_b0 = 0;
                        sum12_23_b0 = 0;
                        sum12_123_b0 = 0;
                        sum13_0_b0 = 0;
                        sum13_1_b0 = 0;
                        sum13_2_b0 = 0;
                        sum13_3_b0 = 0;
                        sum13_12_b0 = 0;
                        sum13_13_b0 = 0;
                        sum13_23_b0 = 0;
                        sum13_123_b0 = 0;
                        sum23_0_b0 = 0;
                        sum23_1_b0 = 0;
                        sum23_2_b0 = 0;
                        sum23_3_b0 = 0;
                        sum23_12_b0 = 0;
                        sum23_13_b0 = 0;
                        sum23_23_b0 = 0;
                        sum23_123_b0 = 0;
                        sum123_0_b0 = 0;
                        sum123_1_b0 = 0;
                        sum123_2_b0 = 0;
                        sum123_3_b0 = 0;
                        sum123_12_b0 = 0;
                        sum123_13_b0 = 0;
                        sum123_23_b0 = 0;
                        sum123_123_b0 = 0;

                        sum0_0_b1 = 0;
                        sum0_1_b1 = 0;
                        sum0_2_b1 = 0;
                        sum0_3_b1 = 0;
                        sum0_12_b1 = 0;
                        sum0_13_b1 = 0;
                        sum0_23_b1 = 0;
                        sum0_123_b1 = 0;
                        sum1_0_b1 = 0;
                        sum1_1_b1 = 0;
                        sum1_2_b1 = 0;
                        sum1_3_b1 = 0;
                        sum1_12_b1 = 0;
                        sum1_13_b1 = 0;
                        sum1_23_b1 = 0;
                        sum1_123_b1 = 0;
                        sum2_0_b1 = 0;
                        sum2_1_b1 = 0;
                        sum2_2_b1 = 0;
                        sum2_3_b1 = 0;
                        sum2_12_b1 = 0;
                        sum2_13_b1 = 0;
                        sum2_23_b1 = 0;
                        sum2_123_b1 = 0;
                        sum3_0_b1 = 0;
                        sum3_1_b1 = 0;
                        sum3_2_b1 = 0;
                        sum3_3_b1 = 0;
                        sum3_12_b1 = 0;
                        sum3_13_b1 = 0;
                        sum3_23_b1 = 0;
                        sum3_123_b1 = 0;
                        sum12_0_b1 = 0;
                        sum12_1_b1 = 0;
                        sum12_2_b1 = 0;
                        sum12_3_b1 = 0;
                        sum12_12_b1 = 0;
                        sum12_13_b1 = 0;
                        sum12_23_b1 = 0;
                        sum12_123_b1 = 0;
                        sum13_0_b1 = 0;
                        sum13_1_b1 = 0;
                        sum13_2_b1 = 0;
                        sum13_3_b1 = 0;
                        sum13_12_b1 = 0;
                        sum13_13_b1 = 0;
                        sum13_23_b1 = 0;
                        sum13_123_b1 = 0;
                        sum23_0_b1 = 0;
                        sum23_1_b1 = 0;
                        sum23_2_b1 = 0;
                        sum23_3_b1 = 0;
                        sum23_12_b1 = 0;
                        sum23_13_b1 = 0;
                        sum23_23_b1 = 0;
                        sum23_123_b1 = 0;
                        sum123_0_b1 = 0;
                        sum123_1_b1 = 0;
                        sum123_2_b1 = 0;
                        sum123_3_b1 = 0;
                        sum123_12_b1 = 0;
                        sum123_13_b1 = 0;
                        sum123_23_b1 = 0;
                        sum123_123_b1 = 0;

                        k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k1_end = std::min(
                            K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k2_end = std::min(
                            K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        k3_end = std::min(
                            K3, (LI3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        li3_idx = lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                        a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                        li1_idx * x_stride_li1 +
                                                        li2_idx * x_stride_li2 +
                                                        li3_idx * x_stride_li3;
                                        a0_b0 = x_ptr[a_b0_base_idx + 0];
                                        a1_b0 = x_ptr[a_b0_base_idx + 1];
                                        a2_b0 = x_ptr[a_b0_base_idx + 2];
                                        a3_b0 = x_ptr[a_b0_base_idx + 3];
                                        a12_b0 = x_ptr[a_b0_base_idx + 4];
                                        a13_b0 = x_ptr[a_b0_base_idx + 5];
                                        a23_b0 = x_ptr[a_b0_base_idx + 6];
                                        a123_b0 = x_ptr[a_b0_base_idx + 7];

                                        a_b1_base_idx = a_b0_base_idx + x_stride_b;
                                        a0_b1 = x_ptr[a_b1_base_idx + 0];
                                        a1_b1 = x_ptr[a_b1_base_idx + 1];
                                        a2_b1 = x_ptr[a_b1_base_idx + 2];
                                        a3_b1 = x_ptr[a_b1_base_idx + 3];
                                        a12_b1 = x_ptr[a_b1_base_idx + 4];
                                        a13_b1 = x_ptr[a_b1_base_idx + 5];
                                        a23_b1 = x_ptr[a_b1_base_idx + 6];
                                        a123_b1 = x_ptr[a_b1_base_idx + 7];

                                        b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                     k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                     k3_idx;
                                        b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                        b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                        b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                        b3 = w_ptr[3 * w_stride_n + b_base_idx];
                                        b12 = w_ptr[4 * w_stride_n + b_base_idx];
                                        b13 = w_ptr[5 * w_stride_n + b_base_idx];
                                        b23 = w_ptr[6 * w_stride_n + b_base_idx];
                                        b123 = w_ptr[7 * w_stride_n + b_base_idx];

                                        sum0_0_b0 += a0_b0 * b0;
                                        sum0_1_b0 += a0_b0 * b1;
                                        sum0_2_b0 += a0_b0 * b2;
                                        sum0_3_b0 += a0_b0 * b3;
                                        sum0_12_b0 += a0_b0 * b12;
                                        sum0_13_b0 += a0_b0 * b13;
                                        sum0_23_b0 += a0_b0 * b23;
                                        sum0_123_b0 += a0_b0 * b123;
                                        sum1_0_b0 += a1_b0 * b0;
                                        sum1_1_b0 += a1_b0 * b1;
                                        sum1_2_b0 += a1_b0 * b2;
                                        sum1_3_b0 += a1_b0 * b3;
                                        sum1_12_b0 += a1_b0 * b12;
                                        sum1_13_b0 += a1_b0 * b13;
                                        sum1_23_b0 += a1_b0 * b23;
                                        sum1_123_b0 += a1_b0 * b123;
                                        sum2_0_b0 += a2_b0 * b0;
                                        sum2_1_b0 += a2_b0 * b1;
                                        sum2_2_b0 += a2_b0 * b2;
                                        sum2_3_b0 += a2_b0 * b3;
                                        sum2_12_b0 += a2_b0 * b12;
                                        sum2_13_b0 += a2_b0 * b13;
                                        sum2_23_b0 += a2_b0 * b23;
                                        sum2_123_b0 += a2_b0 * b123;
                                        sum3_0_b0 += a3_b0 * b0;
                                        sum3_1_b0 += a3_b0 * b1;
                                        sum3_2_b0 += a3_b0 * b2;
                                        sum3_3_b0 += a3_b0 * b3;
                                        sum3_12_b0 += a3_b0 * b12;
                                        sum3_13_b0 += a3_b0 * b13;
                                        sum3_23_b0 += a3_b0 * b23;
                                        sum3_123_b0 += a3_b0 * b123;
                                        sum12_0_b0 += a12_b0 * b0;
                                        sum12_1_b0 += a12_b0 * b1;
                                        sum12_2_b0 += a12_b0 * b2;
                                        sum12_3_b0 += a12_b0 * b3;
                                        sum12_12_b0 += a12_b0 * b12;
                                        sum12_13_b0 += a12_b0 * b13;
                                        sum12_23_b0 += a12_b0 * b23;
                                        sum12_123_b0 += a12_b0 * b123;
                                        sum13_0_b0 += a13_b0 * b0;
                                        sum13_1_b0 += a13_b0 * b1;
                                        sum13_2_b0 += a13_b0 * b2;
                                        sum13_3_b0 += a13_b0 * b3;
                                        sum13_12_b0 += a13_b0 * b12;
                                        sum13_13_b0 += a13_b0 * b13;
                                        sum13_23_b0 += a13_b0 * b23;
                                        sum13_123_b0 += a13_b0 * b123;
                                        sum23_0_b0 += a23_b0 * b0;
                                        sum23_1_b0 += a23_b0 * b1;
                                        sum23_2_b0 += a23_b0 * b2;
                                        sum23_3_b0 += a23_b0 * b3;
                                        sum23_12_b0 += a23_b0 * b12;
                                        sum23_13_b0 += a23_b0 * b13;
                                        sum23_23_b0 += a23_b0 * b23;
                                        sum23_123_b0 += a23_b0 * b123;
                                        sum123_0_b0 += a123_b0 * b0;
                                        sum123_1_b0 += a123_b0 * b1;
                                        sum123_2_b0 += a123_b0 * b2;
                                        sum123_3_b0 += a123_b0 * b3;
                                        sum123_12_b0 += a123_b0 * b12;
                                        sum123_13_b0 += a123_b0 * b13;
                                        sum123_23_b0 += a123_b0 * b23;
                                        sum123_123_b0 += a123_b0 * b123;

                                        sum0_0_b1 += a0_b1 * b0;
                                        sum0_1_b1 += a0_b1 * b1;
                                        sum0_2_b1 += a0_b1 * b2;
                                        sum0_3_b1 += a0_b1 * b3;
                                        sum0_12_b1 += a0_b1 * b12;
                                        sum0_13_b1 += a0_b1 * b13;
                                        sum0_23_b1 += a0_b1 * b23;
                                        sum0_123_b1 += a0_b1 * b123;
                                        sum1_0_b1 += a1_b1 * b0;
                                        sum1_1_b1 += a1_b1 * b1;
                                        sum1_2_b1 += a1_b1 * b2;
                                        sum1_3_b1 += a1_b1 * b3;
                                        sum1_12_b1 += a1_b1 * b12;
                                        sum1_13_b1 += a1_b1 * b13;
                                        sum1_23_b1 += a1_b1 * b23;
                                        sum1_123_b1 += a1_b1 * b123;
                                        sum2_0_b1 += a2_b1 * b0;
                                        sum2_1_b1 += a2_b1 * b1;
                                        sum2_2_b1 += a2_b1 * b2;
                                        sum2_3_b1 += a2_b1 * b3;
                                        sum2_12_b1 += a2_b1 * b12;
                                        sum2_13_b1 += a2_b1 * b13;
                                        sum2_23_b1 += a2_b1 * b23;
                                        sum2_123_b1 += a2_b1 * b123;
                                        sum3_0_b1 += a3_b1 * b0;
                                        sum3_1_b1 += a3_b1 * b1;
                                        sum3_2_b1 += a3_b1 * b2;
                                        sum3_3_b1 += a3_b1 * b3;
                                        sum3_12_b1 += a3_b1 * b12;
                                        sum3_13_b1 += a3_b1 * b13;
                                        sum3_23_b1 += a3_b1 * b23;
                                        sum3_123_b1 += a3_b1 * b123;
                                        sum12_0_b1 += a12_b1 * b0;
                                        sum12_1_b1 += a12_b1 * b1;
                                        sum12_2_b1 += a12_b1 * b2;
                                        sum12_3_b1 += a12_b1 * b3;
                                        sum12_12_b1 += a12_b1 * b12;
                                        sum12_13_b1 += a12_b1 * b13;
                                        sum12_23_b1 += a12_b1 * b23;
                                        sum12_123_b1 += a12_b1 * b123;
                                        sum13_0_b1 += a13_b1 * b0;
                                        sum13_1_b1 += a13_b1 * b1;
                                        sum13_2_b1 += a13_b1 * b2;
                                        sum13_3_b1 += a13_b1 * b3;
                                        sum13_12_b1 += a13_b1 * b12;
                                        sum13_13_b1 += a13_b1 * b13;
                                        sum13_23_b1 += a13_b1 * b23;
                                        sum13_123_b1 += a13_b1 * b123;
                                        sum23_0_b1 += a23_b1 * b0;
                                        sum23_1_b1 += a23_b1 * b1;
                                        sum23_2_b1 += a23_b1 * b2;
                                        sum23_3_b1 += a23_b1 * b3;
                                        sum23_12_b1 += a23_b1 * b12;
                                        sum23_13_b1 += a23_b1 * b13;
                                        sum23_23_b1 += a23_b1 * b23;
                                        sum23_123_b1 += a23_b1 * b123;
                                        sum123_0_b1 += a123_b1 * b0;
                                        sum123_1_b1 += a123_b1 * b1;
                                        sum123_2_b1 += a123_b1 * b2;
                                        sum123_3_b1 += a123_b1 * b3;
                                        sum123_12_b1 += a123_b1 * b12;
                                        sum123_13_b1 += a123_b1 * b13;
                                        sum123_23_b1 += a123_b1 * b23;
                                        sum123_123_b1 += a123_b1 * b123;
                                    }
                                }
                            }
                        }
                        sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 + g3 * sum3_3_b0 -
                                  g12 * sum12_12_b0 - g13 * sum13_13_b0 - g23 * sum23_23_b0 -
                                  g123 * sum123_123_b0;
                        sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 - g3 * sum3_13_b0 +
                                  g2 * sum12_2_b0 + g3 * sum13_3_b0 - g23 * sum23_123_b0 -
                                  g23 * sum123_23_b0;
                        sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g3 * sum3_23_b0 -
                                  g1 * sum12_1_b0 + g13 * sum13_123_b0 + g3 * sum23_3_b0 +
                                  g13 * sum123_13_b0;
                        sum3_b0 = sum0_3_b0 + g1 * sum1_13_b0 + g2 * sum2_23_b0 + sum3_0_b0 -
                                  g12 * sum12_123_b0 - g1 * sum13_1_b0 - g2 * sum23_2_b0 -
                                  g12 * sum123_12_b0;
                        sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + g3 * sum3_123_b0 +
                                   sum12_0_b0 - g3 * sum13_23_b0 + g3 * sum23_13_b0 +
                                   g3 * sum123_3_b0;
                        sum13_b0 = sum0_13_b0 + sum1_3_b0 - g2 * sum2_123_b0 - sum3_1_b0 +
                                   g2 * sum12_23_b0 + sum13_0_b0 - g2 * sum23_12_b0 -
                                   g2 * sum123_2_b0;
                        sum23_b0 = sum0_23_b0 + g1 * sum1_123_b0 + sum2_3_b0 - sum3_2_b0 -
                                   g1 * sum12_13_b0 + g1 * sum13_12_b0 + sum23_0_b0 +
                                   g1 * sum123_1_b0;
                        sum123_b0 = sum0_123_b0 + sum1_23_b0 - sum2_13_b0 + sum3_12_b0 +
                                    sum12_3_b0 - sum13_2_b0 + sum23_1_b0 + sum123_0_b0;

                        sum0_b1 = sum0_0_b1 + g1 * sum1_1_b1 + g2 * sum2_2_b1 + g3 * sum3_3_b1 -
                                  g12 * sum12_12_b1 - g13 * sum13_13_b1 - g23 * sum23_23_b1 -
                                  g123 * sum123_123_b1;
                        sum1_b1 = sum0_1_b1 + sum1_0_b1 - g2 * sum2_12_b1 - g3 * sum3_13_b1 +
                                  g2 * sum12_2_b1 + g3 * sum13_3_b1 - g23 * sum23_123_b1 -
                                  g23 * sum123_23_b1;
                        sum2_b1 = sum0_2_b1 + g1 * sum1_12_b1 + sum2_0_b1 - g3 * sum3_23_b1 -
                                  g1 * sum12_1_b1 + g13 * sum13_123_b1 + g3 * sum23_3_b1 +
                                  g13 * sum123_13_b1;
                        sum3_b1 = sum0_3_b1 + g1 * sum1_13_b1 + g2 * sum2_23_b1 + sum3_0_b1 -
                                  g12 * sum12_123_b1 - g1 * sum13_1_b1 - g2 * sum23_2_b1 -
                                  g12 * sum123_12_b1;
                        sum12_b1 = sum0_12_b1 + sum1_2_b1 - sum2_1_b1 + g3 * sum3_123_b1 +
                                   sum12_0_b1 - g3 * sum13_23_b1 + g3 * sum23_13_b1 +
                                   g3 * sum123_3_b1;
                        sum13_b1 = sum0_13_b1 + sum1_3_b1 - g2 * sum2_123_b1 - sum3_1_b1 +
                                   g2 * sum12_23_b1 + sum13_0_b1 - g2 * sum23_12_b1 -
                                   g2 * sum123_2_b1;
                        sum23_b1 = sum0_23_b1 + g1 * sum1_123_b1 + sum2_3_b1 - sum3_2_b1 -
                                   g1 * sum12_13_b1 + g1 * sum13_12_b1 + sum23_0_b1 +
                                   g1 * sum123_1_b1;
                        sum123_b1 = sum0_123_b1 + sum1_23_b1 - sum2_13_b1 + sum3_12_b1 +
                                    sum12_3_b1 - sum13_2_b1 + sum23_1_b1 + sum123_0_b1;

                        out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                          lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                          lo3_idx * out_stride_lo3;
                        out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                        out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                        out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                        out_ptr[out_b0_base_idx + 3] = sum3_b0 + bias3;
                        out_ptr[out_b0_base_idx + 4] = sum12_b0 + bias12;
                        out_ptr[out_b0_base_idx + 5] = sum13_b0 + bias13;
                        out_ptr[out_b0_base_idx + 6] = sum23_b0 + bias23;
                        out_ptr[out_b0_base_idx + 7] = sum123_b0 + bias123;

                        out_b1_base_idx = out_b0_base_idx + out_stride_b;
                        out_ptr[out_b1_base_idx + 0] = sum0_b1 + bias0;
                        out_ptr[out_b1_base_idx + 1] = sum1_b1 + bias1;
                        out_ptr[out_b1_base_idx + 2] = sum2_b1 + bias2;
                        out_ptr[out_b1_base_idx + 3] = sum3_b1 + bias3;
                        out_ptr[out_b1_base_idx + 4] = sum12_b1 + bias12;
                        out_ptr[out_b1_base_idx + 5] = sum13_b1 + bias13;
                        out_ptr[out_b1_base_idx + 6] = sum23_b1 + bias23;
                        out_ptr[out_b1_base_idx + 7] = sum123_b1 + bias123;
                    }
                }
            }
        }
    }
    // Handle remaining batches
    for (; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = 0;
            bias1 = 0;
            bias2 = 0;
            bias3 = 0;
            bias12 = 0;
            bias13 = 0;
            bias23 = 0;
            bias123 = 0;
            if (bias_ptr != nullptr) {
                bias0 = bias_ptr[0 * bias_stride_n + co_idx];
                bias1 = bias_ptr[1 * bias_stride_n + co_idx];
                bias2 = bias_ptr[2 * bias_stride_n + co_idx];
                bias3 = bias_ptr[3 * bias_stride_n + co_idx];
                bias12 = bias_ptr[4 * bias_stride_n + co_idx];
                bias13 = bias_ptr[5 * bias_stride_n + co_idx];
                bias23 = bias_ptr[6 * bias_stride_n + co_idx];
                bias123 = bias_ptr[7 * bias_stride_n + co_idx];
            }
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < LO3; lo3_idx++) {
                        sum0_0_b0 = 0;
                        sum0_1_b0 = 0;
                        sum0_2_b0 = 0;
                        sum0_3_b0 = 0;
                        sum0_12_b0 = 0;
                        sum0_13_b0 = 0;
                        sum0_23_b0 = 0;
                        sum0_123_b0 = 0;
                        sum1_0_b0 = 0;
                        sum1_1_b0 = 0;
                        sum1_2_b0 = 0;
                        sum1_3_b0 = 0;
                        sum1_12_b0 = 0;
                        sum1_13_b0 = 0;
                        sum1_23_b0 = 0;
                        sum1_123_b0 = 0;
                        sum2_0_b0 = 0;
                        sum2_1_b0 = 0;
                        sum2_2_b0 = 0;
                        sum2_3_b0 = 0;
                        sum2_12_b0 = 0;
                        sum2_13_b0 = 0;
                        sum2_23_b0 = 0;
                        sum2_123_b0 = 0;
                        sum3_0_b0 = 0;
                        sum3_1_b0 = 0;
                        sum3_2_b0 = 0;
                        sum3_3_b0 = 0;
                        sum3_12_b0 = 0;
                        sum3_13_b0 = 0;
                        sum3_23_b0 = 0;
                        sum3_123_b0 = 0;
                        sum12_0_b0 = 0;
                        sum12_1_b0 = 0;
                        sum12_2_b0 = 0;
                        sum12_3_b0 = 0;
                        sum12_12_b0 = 0;
                        sum12_13_b0 = 0;
                        sum12_23_b0 = 0;
                        sum12_123_b0 = 0;
                        sum13_0_b0 = 0;
                        sum13_1_b0 = 0;
                        sum13_2_b0 = 0;
                        sum13_3_b0 = 0;
                        sum13_12_b0 = 0;
                        sum13_13_b0 = 0;
                        sum13_23_b0 = 0;
                        sum13_123_b0 = 0;
                        sum23_0_b0 = 0;
                        sum23_1_b0 = 0;
                        sum23_2_b0 = 0;
                        sum23_3_b0 = 0;
                        sum23_12_b0 = 0;
                        sum23_13_b0 = 0;
                        sum23_23_b0 = 0;
                        sum23_123_b0 = 0;
                        sum123_0_b0 = 0;
                        sum123_1_b0 = 0;
                        sum123_2_b0 = 0;
                        sum123_3_b0 = 0;
                        sum123_12_b0 = 0;
                        sum123_13_b0 = 0;
                        sum123_23_b0 = 0;
                        sum123_123_b0 = 0;

                        k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k1_end = std::min(
                            K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k2_end = std::min(
                            K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        k3_end = std::min(
                            K3, (LI3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        li3_idx = lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                        a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                        li1_idx * x_stride_li1 +
                                                        li2_idx * x_stride_li2 +
                                                        li3_idx * x_stride_li3;
                                        a0_b0 = x_ptr[a_b0_base_idx + 0];
                                        a1_b0 = x_ptr[a_b0_base_idx + 1];
                                        a2_b0 = x_ptr[a_b0_base_idx + 2];
                                        a3_b0 = x_ptr[a_b0_base_idx + 3];
                                        a12_b0 = x_ptr[a_b0_base_idx + 4];
                                        a13_b0 = x_ptr[a_b0_base_idx + 5];
                                        a23_b0 = x_ptr[a_b0_base_idx + 6];
                                        a123_b0 = x_ptr[a_b0_base_idx + 7];
                                        b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                     k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                     k3_idx;
                                        b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                        b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                        b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                        b3 = w_ptr[3 * w_stride_n + b_base_idx];
                                        b12 = w_ptr[4 * w_stride_n + b_base_idx];
                                        b13 = w_ptr[5 * w_stride_n + b_base_idx];
                                        b23 = w_ptr[6 * w_stride_n + b_base_idx];
                                        b123 = w_ptr[7 * w_stride_n + b_base_idx];

                                        sum0_0_b0 += a0_b0 * b0;
                                        sum0_1_b0 += a0_b0 * b1;
                                        sum0_2_b0 += a0_b0 * b2;
                                        sum0_3_b0 += a0_b0 * b3;
                                        sum0_12_b0 += a0_b0 * b12;
                                        sum0_13_b0 += a0_b0 * b13;
                                        sum0_23_b0 += a0_b0 * b23;
                                        sum0_123_b0 += a0_b0 * b123;

                                        sum1_0_b0 += a1_b0 * b0;
                                        sum1_1_b0 += a1_b0 * b1;
                                        sum1_2_b0 += a1_b0 * b2;
                                        sum1_3_b0 += a1_b0 * b3;
                                        sum1_12_b0 += a1_b0 * b12;
                                        sum1_13_b0 += a1_b0 * b13;
                                        sum1_23_b0 += a1_b0 * b23;
                                        sum1_123_b0 += a1_b0 * b123;

                                        sum2_0_b0 += a2_b0 * b0;
                                        sum2_1_b0 += a2_b0 * b1;
                                        sum2_2_b0 += a2_b0 * b2;
                                        sum2_3_b0 += a2_b0 * b3;
                                        sum2_12_b0 += a2_b0 * b12;
                                        sum2_13_b0 += a2_b0 * b13;
                                        sum2_23_b0 += a2_b0 * b23;
                                        sum2_123_b0 += a2_b0 * b123;

                                        sum3_0_b0 += a3_b0 * b0;
                                        sum3_1_b0 += a3_b0 * b1;
                                        sum3_2_b0 += a3_b0 * b2;
                                        sum3_3_b0 += a3_b0 * b3;
                                        sum3_12_b0 += a3_b0 * b12;
                                        sum3_13_b0 += a3_b0 * b13;
                                        sum3_23_b0 += a3_b0 * b23;
                                        sum3_123_b0 += a3_b0 * b123;

                                        sum12_0_b0 += a12_b0 * b0;
                                        sum12_1_b0 += a12_b0 * b1;
                                        sum12_2_b0 += a12_b0 * b2;
                                        sum12_3_b0 += a12_b0 * b3;
                                        sum12_12_b0 += a12_b0 * b12;
                                        sum12_13_b0 += a12_b0 * b13;
                                        sum12_23_b0 += a12_b0 * b23;
                                        sum12_123_b0 += a12_b0 * b123;

                                        sum13_0_b0 += a13_b0 * b0;
                                        sum13_1_b0 += a13_b0 * b1;
                                        sum13_2_b0 += a13_b0 * b2;
                                        sum13_3_b0 += a13_b0 * b3;
                                        sum13_12_b0 += a13_b0 * b12;
                                        sum13_13_b0 += a13_b0 * b13;
                                        sum13_23_b0 += a13_b0 * b23;
                                        sum13_123_b0 += a13_b0 * b123;

                                        sum23_0_b0 += a23_b0 * b0;
                                        sum23_1_b0 += a23_b0 * b1;
                                        sum23_2_b0 += a23_b0 * b2;
                                        sum23_3_b0 += a23_b0 * b3;
                                        sum23_12_b0 += a23_b0 * b12;
                                        sum23_13_b0 += a23_b0 * b13;
                                        sum23_23_b0 += a23_b0 * b23;
                                        sum23_123_b0 += a23_b0 * b123;

                                        sum123_0_b0 += a123_b0 * b0;
                                        sum123_1_b0 += a123_b0 * b1;
                                        sum123_2_b0 += a123_b0 * b2;
                                        sum123_3_b0 += a123_b0 * b3;
                                        sum123_12_b0 += a123_b0 * b12;
                                        sum123_13_b0 += a123_b0 * b13;
                                        sum123_23_b0 += a123_b0 * b23;
                                        sum123_123_b0 += a123_b0 * b123;
                                    }
                                }
                            }
                        }
                        sum0_b0 = sum0_0_b0 + g1 * sum1_1_b0 + g2 * sum2_2_b0 + g3 * sum3_3_b0 -
                                  g12 * sum12_12_b0 - g13 * sum13_13_b0 - g23 * sum23_23_b0 -
                                  g123 * sum123_123_b0;

                        sum1_b0 = sum0_1_b0 + sum1_0_b0 - g2 * sum2_12_b0 - g3 * sum3_13_b0 +
                                  g2 * sum12_2_b0 + g3 * sum13_3_b0 - g23 * sum23_123_b0 -
                                  g23 * sum123_23_b0;

                        sum2_b0 = sum0_2_b0 + g1 * sum1_12_b0 + sum2_0_b0 - g3 * sum3_23_b0 -
                                  g1 * sum12_1_b0 + g13 * sum13_123_b0 + g3 * sum23_3_b0 +
                                  g13 * sum123_13_b0;

                        sum3_b0 = sum0_3_b0 + g1 * sum1_13_b0 + g2 * sum2_23_b0 + sum3_0_b0 -
                                  g12 * sum12_123_b0 - g1 * sum13_1_b0 - g2 * sum23_2_b0 -
                                  g12 * sum123_12_b0;

                        sum12_b0 = sum0_12_b0 + sum1_2_b0 - sum2_1_b0 + g3 * sum3_123_b0 +
                                   sum12_0_b0 - g3 * sum13_23_b0 + g3 * sum23_13_b0 +
                                   g3 * sum123_3_b0;

                        sum13_b0 = sum0_13_b0 + sum1_3_b0 - g2 * sum2_123_b0 - sum3_1_b0 +
                                   g2 * sum12_23_b0 + sum13_0_b0 - g2 * sum23_12_b0 -
                                   g2 * sum123_2_b0;

                        sum23_b0 = sum0_23_b0 + g1 * sum1_123_b0 + sum2_3_b0 - sum3_2_b0 -
                                   g1 * sum12_13_b0 + g1 * sum13_12_b0 + sum23_0_b0 +
                                   g1 * sum123_1_b0;

                        sum123_b0 = sum0_123_b0 + sum1_23_b0 - sum2_13_b0 + sum3_12_b0 +
                                    sum12_3_b0 - sum13_2_b0 + sum23_1_b0 + sum123_0_b0;

                        out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                          lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                          lo3_idx * out_stride_lo3;
                        out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                        out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
                        out_ptr[out_b0_base_idx + 2] = sum2_b0 + bias2;
                        out_ptr[out_b0_base_idx + 3] = sum3_b0 + bias3;
                        out_ptr[out_b0_base_idx + 4] = sum12_b0 + bias12;
                        out_ptr[out_b0_base_idx + 5] = sum13_b0 + bias13;
                        out_ptr[out_b0_base_idx + 6] = sum23_b0 + bias23;
                        out_ptr[out_b0_base_idx + 7] = sum123_b0 + bias123;
                    }
                }
            }
        }
    }
}

void _clifford_conv_3d_forward_vector(const int b, const int ci, const int li1, const int li2,
                                      const int li3, const int n, const int co, const int lo1,
                                      const int lo2, const int lo3, const int k1, const int k2,
                                      const int k3, const int stride1, const int stride2,
                                      const int stride3, const int padding1, const int padding2,
                                      const int padding3, const int dilation1, const int dilation2,
                                      const int dilation3, const int groups, const float *x_ptr,
                                      const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                                      float *kernel_ptr, float *out_ptr) {
#ifndef __x86_64__

    return _clifford_conv_3d_forward_unrolling_2b_associativity(
        b, ci, li1, li2, li3, n, co, lo1, lo2, lo3, k1, k2, k3, stride1, stride2, stride3, padding1,
        padding2, padding3, dilation1, dilation2, dilation3, groups, x_ptr, w_ptr, g_ptr, bias_ptr,
        kernel_ptr, out_ptr);
#else
    const int x_stride_li3 = n;
    const int x_stride_li2 = n * li3;
    const int x_stride_li1 = n * li3 * li2;
    const int x_stride_ci = n * li3 * li2 * li1;
    const int x_stride_b = n * li3 * li2 * li1 * ci;

    const int w_stride_k2 = k3;
    const int w_stride_k1 = k3 * k2;
    const int w_stride_ci = k3 * k2 * k1;
    const int w_stride_co = k3 * k2 * k1 * ci;
    const int w_stride_n = k3 * k2 * k1 * ci * co;

    const int bias_stride_n = co;

    const int out_stride_lo3 = n;
    const int out_stride_lo2 = n * lo3;
    const int out_stride_lo1 = n * lo3 * lo2;
    const int out_stride_co = n * lo3 * lo2 * lo1;
    const int out_stride_b = n * lo3 * lo2 * lo1 * co;

    const float g1 = g_ptr[0];
    const float g2 = g_ptr[1];
    const float g3 = g_ptr[2];
    const float g12 = g1 * g2;
    const float g13 = g1 * g3;
    const float g23 = g2 * g3;
    const float g123 = g1 * g2 * g3;
    __m256 m_1 = _mm256_setr_ps(g1, 1, g1, g1, 1, 1, g1, 1);
    __m256 m_2 = _mm256_setr_ps(g2, -g2, 1, g2, -1, -g2, 1, -1);
    __m256 m_3 = _mm256_setr_ps(g3, -g3, -g3, 1, g3, -1, -1, 1);
    __m256 m_4 = _mm256_setr_ps(-g12, g2, -g1, -g12, 1, g2, -g1, 1);
    __m256 m_5 = _mm256_setr_ps(-g13, g3, g13, -g1, -g3, 1, g1, -1);
    __m256 m_6 = _mm256_setr_ps(-g23, -g23, g3, -g2, g3, -g2, 1, 1);
    __m256 m_7 = _mm256_setr_ps(-g123, -g23, g13, -g12, g3, -g2, g1, 1);

    // const __m256i perm_indices_b0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i perm_indices_b1 = _mm256_setr_epi32(1, 0, 4, 5, 2, 3, 7, 6);
    const __m256i perm_indices_b2 = _mm256_setr_epi32(2, 4, 0, 6, 1, 7, 3, 5);
    const __m256i perm_indices_b3 = _mm256_setr_epi32(3, 5, 6, 0, 7, 1, 2, 4);
    const __m256i perm_indices_b4 = _mm256_setr_epi32(4, 2, 1, 7, 0, 6, 5, 3);
    const __m256i perm_indices_b5 = _mm256_setr_epi32(5, 3, 7, 1, 6, 0, 4, 2);
    const __m256i perm_indices_b6 = _mm256_setr_epi32(6, 7, 3, 2, 5, 4, 0, 1);
    const __m256i perm_indices_b7 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    int k1_start, k1_end, k2_start, k2_end, k3_start, k3_end;
    int li1_idx, li2_idx, li3_idx;

    int a_b0_base_idx, a_b1_base_idx;
    int b_base_idx;
    int out_b0_base_idx, out_b1_base_idx;

    int b_idx = 0;
    for (; b_idx < b; b_idx++) {
        for (int co_idx = 0; co_idx < co; co_idx++) {
            __m256 init_sum0 = _mm256_setzero_ps();
            if (bias_ptr != nullptr) {
                __m256i element_offsets =
                    _mm256_mullo_epi32(indices, _mm256_set1_epi32(bias_stride_n));
                init_sum0 = _mm256_i32gather_ps(bias_ptr + co_idx, element_offsets, 4);
            }
            for (int lo1_idx = 0; lo1_idx < lo1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < lo2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < lo3; lo3_idx++) {
                        __m256 sum_0 = init_sum0;
                        __m256 sum_1 = _mm256_setzero_ps();
                        __m256 sum_2 = _mm256_setzero_ps();
                        __m256 sum_3 = _mm256_setzero_ps();
                        __m256 sum_4 = _mm256_setzero_ps();
                        __m256 sum_5 = _mm256_setzero_ps();
                        __m256 sum_6 = _mm256_setzero_ps();
                        __m256 sum_7 = _mm256_setzero_ps();
                        k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k1_end = std::min(
                            k1, (li1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k2_end = std::min(
                            k2, (li2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        k3_end = std::min(
                            k3, (li3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < ci; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        li3_idx = lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                        a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                        li1_idx * x_stride_li1 +
                                                        li2_idx * x_stride_li2 +
                                                        li3_idx * x_stride_li3;
                                        __m256 loaded_values =
                                            _mm256_load_ps(x_ptr + a_b0_base_idx);
                                        alignas(32) float
                                            a_arr[8];  // Ensure 32-byte alignment for __m256
                                        _mm256_store_ps(a_arr, loaded_values);

                                        b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                     k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                     k3_idx;

                                        __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                                        __m256i element_offsets = _mm256_mullo_epi32(
                                            indices, _mm256_set1_epi32(w_stride_n));
                                        __m256 b = _mm256_i32gather_ps(w_ptr + b_base_idx,
                                                                       element_offsets, 4);

                                        __m256 loaded_values_b = _mm256_i32gather_ps(
                                            w_ptr + b_base_idx, element_offsets, 4);
                                        alignas(32) float
                                            b_arr[8];  // Ensure 32-byte alignment for __m256
                                        _mm256_store_ps(b_arr, loaded_values_b);

                                        __m256 a_0 = _mm256_set1_ps(a_arr[0]);
                                        __m256 a_1 = _mm256_set1_ps(a_arr[1]);
                                        __m256 a_2 = _mm256_set1_ps(a_arr[2]);
                                        __m256 a_3 = _mm256_set1_ps(a_arr[3]);
                                        __m256 a_4 = _mm256_set1_ps(a_arr[4]);
                                        __m256 a_5 = _mm256_set1_ps(a_arr[5]);
                                        __m256 a_6 = _mm256_set1_ps(a_arr[6]);
                                        __m256 a_7 = _mm256_set1_ps(a_arr[7]);

                                        sum_0 = _mm256_fmadd_ps(b, a_0, sum_0);
                                        sum_1 = _mm256_fmadd_ps(b, a_1, sum_1);
                                        sum_2 = _mm256_fmadd_ps(b, a_2, sum_2);
                                        sum_3 = _mm256_fmadd_ps(b, a_3, sum_3);
                                        sum_4 = _mm256_fmadd_ps(b, a_4, sum_4);
                                        sum_5 = _mm256_fmadd_ps(b, a_5, sum_5);
                                        sum_6 = _mm256_fmadd_ps(b, a_6, sum_6);
                                        sum_7 = _mm256_fmadd_ps(b, a_7, sum_7);
                                    }
                                }
                            }
                        }

                        sum_1 = _mm256_permutevar8x32_ps(sum_1, perm_indices_b1);
                        sum_2 = _mm256_permutevar8x32_ps(sum_2, perm_indices_b2);
                        sum_3 = _mm256_permutevar8x32_ps(sum_3, perm_indices_b3);
                        sum_4 = _mm256_permutevar8x32_ps(sum_4, perm_indices_b4);
                        sum_5 = _mm256_permutevar8x32_ps(sum_5, perm_indices_b5);
                        sum_6 = _mm256_permutevar8x32_ps(sum_6, perm_indices_b6);
                        sum_7 = _mm256_permutevar8x32_ps(sum_7, perm_indices_b7);

                        sum_3 = _mm256_mul_ps(sum_3, m_3);
                        sum_5 = _mm256_mul_ps(sum_5, m_5);
                        sum_7 = _mm256_mul_ps(sum_7, m_7);

                        sum_0 = _mm256_fmadd_ps(m_1, sum_1, sum_0);
                        sum_2 = _mm256_fmadd_ps(m_2, sum_2, sum_3);
                        sum_4 = _mm256_fmadd_ps(m_4, sum_4, sum_5);
                        sum_6 = _mm256_fmadd_ps(m_6, sum_6, sum_7);

                        sum_0 = _mm256_add_ps(sum_0, sum_2);
                        sum_4 = _mm256_add_ps(sum_4, sum_6);
                        sum_0 = _mm256_add_ps(sum_0, sum_4);

                        out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                          lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                          lo3_idx * out_stride_lo3;

                        _mm256_store_ps(&out_ptr[out_b0_base_idx], sum_0);
                    }
                }
            }
        }
    }
#endif
}

void _clifford_conv_3d_forward_first_optimization(
    const int B, const int CI, const int LI1, const int LI2, const int LI3, const int N,
    const int CO, const int LO1, const int LO2, const int LO3, const int K1, const int K2,
    const int K3, const int stride1, const int stride2, const int stride3, const int padding1,
    const int padding2, const int padding3, const int dilation1, const int dilation2,
    const int dilation3, const int groups, const float *x_ptr, const float *w_ptr,
    const float *g_ptr, const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    const int x_stride_li3 = N;
    const int x_stride_li2 = N * LI3;
    const int x_stride_li1 = N * LI3 * LI2;
    const int x_stride_ci = N * LI3 * LI2 * LI1;
    const int x_stride_b = N * LI3 * LI2 * LI1 * CI;

    const int w_stride_k2 = K3;
    const int w_stride_k1 = K3 * K2;
    const int w_stride_ci = K3 * K2 * K1;
    const int w_stride_co = K3 * K2 * K1 * CI;
    const int w_stride_n = K3 * K2 * K1 * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo3 = N;
    const int out_stride_lo2 = N * LO3;
    const int out_stride_lo1 = N * LO3 * LO2;
    const int out_stride_co = N * LO3 * LO2 * LO1;
    const int out_stride_b = N * LO3 * LO2 * LO1 * CO;

    float g1 = g_ptr[0];
    float g2 = g_ptr[1];
    float g3 = g_ptr[2];

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = 0;
            float bias1 = 0;
            float bias2 = 0;
            float bias3 = 0;
            float bias12 = 0;
            float bias13 = 0;
            float bias23 = 0;
            float bias123 = 0;
            if (bias_ptr != nullptr) {
                bias0 = bias_ptr[0 * bias_stride_n + co_idx];
                bias1 = bias_ptr[1 * bias_stride_n + co_idx];
                bias2 = bias_ptr[2 * bias_stride_n + co_idx];
                bias3 = bias_ptr[3 * bias_stride_n + co_idx];
                bias12 = bias_ptr[4 * bias_stride_n + co_idx];
                bias13 = bias_ptr[5 * bias_stride_n + co_idx];
                bias23 = bias_ptr[6 * bias_stride_n + co_idx];
                bias123 = bias_ptr[7 * bias_stride_n + co_idx];
            }
            for (int lo1_idx = 0; lo1_idx < LO1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < LO2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < LO3; lo3_idx++) {
                        float sum0 = 0;
                        float sum1 = 0;
                        float sum2 = 0;
                        float sum3 = 0;
                        float sum12 = 0;
                        float sum13 = 0;
                        float sum23 = 0;
                        float sum123 = 0;
                        int k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        int k1_end = std::min(
                            K1, (LI1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        int k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        int k2_end = std::min(
                            K2, (LI2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        int k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        int k3_end = std::min(
                            K3, (LI3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                int li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    int li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        int li3_idx =
                                            lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                        float a0, a1, a2, a3, a12, a13, a23, a123;
                                        float b0, b1, b2, b3, b12, b13, b23, b123;
                                        int a_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                         li1_idx * x_stride_li1 +
                                                         li2_idx * x_stride_li2 +
                                                         li3_idx * x_stride_li3;
                                        a0 = x_ptr[a_base_idx + 0];
                                        a1 = x_ptr[a_base_idx + 1];
                                        a2 = x_ptr[a_base_idx + 2];
                                        a3 = x_ptr[a_base_idx + 3];
                                        a12 = x_ptr[a_base_idx + 4];
                                        a13 = x_ptr[a_base_idx + 5];
                                        a23 = x_ptr[a_base_idx + 6];
                                        a123 = x_ptr[a_base_idx + 7];
                                        int b_base_idx =
                                            co_idx * w_stride_co + ci_idx * w_stride_ci +
                                            k1_idx * w_stride_k1 + k2_idx * w_stride_k2 + k3_idx;
                                        b0 = w_ptr[0 * w_stride_n + b_base_idx];
                                        b1 = w_ptr[1 * w_stride_n + b_base_idx];
                                        b2 = w_ptr[2 * w_stride_n + b_base_idx];
                                        b3 = w_ptr[3 * w_stride_n + b_base_idx];
                                        b12 = w_ptr[4 * w_stride_n + b_base_idx];
                                        b13 = w_ptr[5 * w_stride_n + b_base_idx];
                                        b23 = w_ptr[6 * w_stride_n + b_base_idx];
                                        b123 = w_ptr[7 * w_stride_n + b_base_idx];

                                        sum0 += a0 * b0 + g1 * a1 * b1 + g2 * a2 * b2 +
                                                g3 * a3 * b3 - g1 * g2 * a12 * b12 -
                                                g1 * g3 * a13 * b13 - g2 * g3 * a23 * b23 -
                                                g1 * g2 * g3 * a123 * b123;
                                        sum1 += a0 * b1 + a1 * b0 - g2 * a2 * b12 - g3 * a3 * b13 +
                                                g2 * a12 * b2 + g3 * a13 * b3 -
                                                g2 * g3 * a23 * b123 - g2 * g3 * a123 * b23;
                                        sum2 += a0 * b2 + g1 * a1 * b12 + a2 * b0 - g3 * a3 * b23 -
                                                g1 * a12 * b1 + g1 * g3 * a13 * b123 +
                                                g3 * a23 * b3 + g1 * g3 * a123 * b13;
                                        sum3 += a0 * b3 + g1 * a1 * b13 + g2 * a2 * b23 + a3 * b0 -
                                                g1 * g2 * a12 * b123 - g1 * a13 * b1 -
                                                g2 * a23 * b2 - g1 * g2 * a123 * b12;
                                        sum12 += a0 * b12 + a1 * b2 - a2 * b1 + g3 * a3 * b123 +
                                                 a12 * b0 - g3 * a13 * b23 + g3 * a23 * b13 +
                                                 g3 * a123 * b3;
                                        sum13 += a0 * b13 + a1 * b3 - g2 * a2 * b123 - a3 * b1 +
                                                 g2 * a12 * b23 + a13 * b0 - g2 * a23 * b12 -
                                                 g2 * a123 * b2;
                                        sum23 += a0 * b23 + g1 * a1 * b123 + a2 * b3 - a3 * b2 -
                                                 g1 * a12 * b13 + g1 * a13 * b12 + a23 * b0 +
                                                 g1 * a123 * b1;
                                        sum123 += a0 * b123 + a1 * b23 - a2 * b13 + a3 * b12 +
                                                  a12 * b3 - a13 * b2 + a23 * b1 + a123 * b0;
                                    }
                                }
                            }
                        }
                        int out_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                           lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                           lo3_idx * out_stride_lo3;
                        out_ptr[out_base_idx + 0] = sum0 + bias0;
                        out_ptr[out_base_idx + 1] = sum1 + bias1;
                        out_ptr[out_base_idx + 2] = sum2 + bias2;
                        out_ptr[out_base_idx + 3] = sum3 + bias3;
                        out_ptr[out_base_idx + 4] = sum12 + bias12;
                        out_ptr[out_base_idx + 5] = sum13 + bias13;
                        out_ptr[out_base_idx + 6] = sum23 + bias23;
                        out_ptr[out_base_idx + 7] = sum123 + bias123;
                    }
                }
            }
        }
    }
}

void _clifford_conv_3d_forward_vector_b2(const int b, const int ci, const int li1, const int li2,
                                         const int li3, const int n, const int co, const int lo1,
                                         const int lo2, const int lo3, const int k1, const int k2,
                                         const int k3, const int stride1, const int stride2,
                                         const int stride3, const int padding1, const int padding2,
                                         const int padding3, const int dilation1,
                                         const int dilation2, const int dilation3, const int groups,
                                         const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                         const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
#ifndef __x86_64__
    return _clifford_conv_3d_forward_unrolling_2b_associativity(
        b, ci, li1, li2, li3, n, co, lo1, lo2, lo3, k1, k2, k3, stride1, stride2, stride3, padding1,
        padding2, padding3, dilation1, dilation2, dilation3, groups, x_ptr, w_ptr, g_ptr, bias_ptr,
        kernel_ptr, out_ptr);
#else
    const int x_stride_li3 = n;
    const int x_stride_li2 = n * li3;
    const int x_stride_li1 = n * li3 * li2;
    const int x_stride_ci = n * li3 * li2 * li1;
    const int x_stride_b = n * li3 * li2 * li1 * ci;

    const int w_stride_k2 = k3;
    const int w_stride_k1 = k3 * k2;
    const int w_stride_ci = k3 * k2 * k1;
    const int w_stride_co = k3 * k2 * k1 * ci;
    const int w_stride_n = k3 * k2 * k1 * ci * co;

    const int bias_stride_n = co;

    const int out_stride_lo3 = n;
    const int out_stride_lo2 = n * lo3;
    const int out_stride_lo1 = n * lo3 * lo2;
    const int out_stride_co = n * lo3 * lo2 * lo1;
    const int out_stride_b = n * lo3 * lo2 * lo1 * co;

    const float g1 = g_ptr[0];
    const float g2 = g_ptr[1];
    const float g3 = g_ptr[2];
    const float g12 = g1 * g2;
    const float g13 = g1 * g3;
    const float g23 = g2 * g3;
    const float g123 = g1 * g2 * g3;
    __m256 m_1 = _mm256_setr_ps(g1, 1, g1, g1, 1, 1, g1, 1);
    __m256 m_2 = _mm256_setr_ps(g2, -g2, 1, g2, -1, -g2, 1, -1);
    __m256 m_3 = _mm256_setr_ps(g3, -g3, -g3, 1, g3, -1, -1, 1);
    __m256 m_4 = _mm256_setr_ps(-g12, g2, -g1, -g12, 1, g2, -g1, 1);
    __m256 m_5 = _mm256_setr_ps(-g13, g3, g13, -g1, -g3, 1, g1, -1);
    __m256 m_6 = _mm256_setr_ps(-g23, -g23, g3, -g2, g3, -g2, 1, 1);
    __m256 m_7 = _mm256_setr_ps(-g123, -g23, g13, -g12, g3, -g2, g1, 1);

    const __m256i perm_indices_b0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i perm_indices_b1 = _mm256_setr_epi32(1, 0, 4, 5, 2, 3, 7, 6);
    const __m256i perm_indices_b2 = _mm256_setr_epi32(2, 4, 0, 6, 1, 7, 3, 5);
    const __m256i perm_indices_b3 = _mm256_setr_epi32(3, 5, 6, 0, 7, 1, 2, 4);
    const __m256i perm_indices_b4 = _mm256_setr_epi32(4, 2, 1, 7, 0, 6, 5, 3);
    const __m256i perm_indices_b5 = _mm256_setr_epi32(5, 3, 7, 1, 6, 0, 4, 2);
    const __m256i perm_indices_b6 = _mm256_setr_epi32(6, 7, 3, 2, 5, 4, 0, 1);
    const __m256i perm_indices_b7 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    int k1_start, k1_end, k2_start, k2_end, k3_start, k3_end;
    int li1_idx, li2_idx, li3_idx;
    int b_base_idx;
    int b_idx = 0;

    int a_b0_base_idx;
    int out_b0_base_idx;

    int a_b1_base_idx;
    int out_b1_base_idx;

    for (; b_idx + 1 < b; b_idx += 2) {
        for (int co_idx = 0; co_idx < co; co_idx++) {
            __m256 init_sum0 = _mm256_setzero_ps();
            if (bias_ptr != nullptr) {
                __m256i element_offsets =
                    _mm256_mullo_epi32(indices, _mm256_set1_epi32(bias_stride_n));
                init_sum0 = _mm256_i32gather_ps(bias_ptr + co_idx, element_offsets, 4);
            }
            for (int lo1_idx = 0; lo1_idx < lo1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < lo2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < lo3; lo3_idx++) {
                        __m256 sum_b0_0 = init_sum0;
                        __m256 sum_b0_1 = _mm256_setzero_ps();
                        __m256 sum_b0_2 = _mm256_setzero_ps();
                        __m256 sum_b0_3 = _mm256_setzero_ps();
                        __m256 sum_b0_4 = _mm256_setzero_ps();
                        __m256 sum_b0_5 = _mm256_setzero_ps();
                        __m256 sum_b0_6 = _mm256_setzero_ps();
                        __m256 sum_b0_7 = _mm256_setzero_ps();
                        __m256 sum_b1_0 = init_sum0;
                        __m256 sum_b1_1 = _mm256_setzero_ps();
                        __m256 sum_b1_2 = _mm256_setzero_ps();
                        __m256 sum_b1_3 = _mm256_setzero_ps();
                        __m256 sum_b1_4 = _mm256_setzero_ps();
                        __m256 sum_b1_5 = _mm256_setzero_ps();
                        __m256 sum_b1_6 = _mm256_setzero_ps();
                        __m256 sum_b1_7 = _mm256_setzero_ps();

                        k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k1_end = std::min(
                            k1, (li1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k2_end = std::min(
                            k2, (li2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        k3_end = std::min(
                            k3, (li3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < ci; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        a_b0_base_idx =
                                            (b_idx + 0) * x_stride_b + ci_idx * x_stride_ci +
                                            li1_idx * x_stride_li1 + li2_idx * x_stride_li2 +
                                            li3_idx * x_stride_li3;
                                        __m256 loaded_values_b0 =
                                            _mm256_load_ps(x_ptr + a_b0_base_idx);

                                        alignas(32) float
                                            a_arr_b0[8];  // Ensure 32-byte alignment for __m256
                                        _mm256_store_ps(a_arr_b0, loaded_values_b0);

                                        a_b1_base_idx =
                                            (b_idx + 1) * x_stride_b + ci_idx * x_stride_ci +
                                            li1_idx * x_stride_li1 + li2_idx * x_stride_li2 +
                                            li3_idx * x_stride_li3;
                                        __m256 loaded_values_b1 =
                                            _mm256_load_ps(x_ptr + a_b1_base_idx);

                                        alignas(32) float
                                            a_arr_b1[8];  // Ensure 32-byte alignment for __m256
                                        _mm256_store_ps(a_arr_b1, loaded_values_b1);

                                        b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                     k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                     k3_idx;

                                        __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                                        __m256i element_offsets = _mm256_mullo_epi32(
                                            indices, _mm256_set1_epi32(w_stride_n));
                                        __m256 b_val = _mm256_i32gather_ps(w_ptr + b_base_idx,
                                                                           element_offsets, 4);

                                        alignas(32) float
                                            b_arr[8];  // Ensure 32-byte alignment for __m256
                                        _mm256_store_ps(b_arr, b_val);

                                        __m256 a_b0_0 = _mm256_set1_ps(a_arr_b0[0 + 0]);
                                        __m256 a_b0_1 = _mm256_set1_ps(a_arr_b0[0 + 1]);
                                        __m256 a_b0_2 = _mm256_set1_ps(a_arr_b0[0 + 2]);
                                        __m256 a_b0_3 = _mm256_set1_ps(a_arr_b0[0 + 3]);
                                        __m256 a_b0_4 = _mm256_set1_ps(a_arr_b0[0 + 4]);
                                        __m256 a_b0_5 = _mm256_set1_ps(a_arr_b0[0 + 5]);
                                        __m256 a_b0_6 = _mm256_set1_ps(a_arr_b0[0 + 6]);
                                        __m256 a_b0_7 = _mm256_set1_ps(a_arr_b0[0 + 7]);

                                        sum_b0_0 = _mm256_fmadd_ps(b_val, a_b0_0, sum_b0_0);
                                        sum_b0_1 = _mm256_fmadd_ps(b_val, a_b0_1, sum_b0_1);
                                        sum_b0_2 = _mm256_fmadd_ps(b_val, a_b0_2, sum_b0_2);
                                        sum_b0_3 = _mm256_fmadd_ps(b_val, a_b0_3, sum_b0_3);
                                        sum_b0_4 = _mm256_fmadd_ps(b_val, a_b0_4, sum_b0_4);
                                        sum_b0_5 = _mm256_fmadd_ps(b_val, a_b0_5, sum_b0_5);
                                        sum_b0_6 = _mm256_fmadd_ps(b_val, a_b0_6, sum_b0_6);
                                        sum_b0_7 = _mm256_fmadd_ps(b_val, a_b0_7, sum_b0_7);

                                        __m256 a_b1_0 = _mm256_set1_ps(a_arr_b1[0 + 0]);
                                        __m256 a_b1_1 = _mm256_set1_ps(a_arr_b1[0 + 1]);
                                        __m256 a_b1_2 = _mm256_set1_ps(a_arr_b1[0 + 2]);
                                        __m256 a_b1_3 = _mm256_set1_ps(a_arr_b1[0 + 3]);
                                        __m256 a_b1_4 = _mm256_set1_ps(a_arr_b1[0 + 4]);
                                        __m256 a_b1_5 = _mm256_set1_ps(a_arr_b1[0 + 5]);
                                        __m256 a_b1_6 = _mm256_set1_ps(a_arr_b1[0 + 6]);
                                        __m256 a_b1_7 = _mm256_set1_ps(a_arr_b1[0 + 7]);

                                        sum_b1_0 = _mm256_fmadd_ps(b_val, a_b1_0, sum_b1_0);
                                        sum_b1_1 = _mm256_fmadd_ps(b_val, a_b1_1, sum_b1_1);
                                        sum_b1_2 = _mm256_fmadd_ps(b_val, a_b1_2, sum_b1_2);
                                        sum_b1_3 = _mm256_fmadd_ps(b_val, a_b1_3, sum_b1_3);
                                        sum_b1_4 = _mm256_fmadd_ps(b_val, a_b1_4, sum_b1_4);
                                        sum_b1_5 = _mm256_fmadd_ps(b_val, a_b1_5, sum_b1_5);
                                        sum_b1_6 = _mm256_fmadd_ps(b_val, a_b1_6, sum_b1_6);
                                        sum_b1_7 = _mm256_fmadd_ps(b_val, a_b1_7, sum_b1_7);
                                    }
                                }
                            }
                        }

                        sum_b0_0 = _mm256_permutevar8x32_ps(sum_b0_0, perm_indices_b0);
                        sum_b0_1 = _mm256_permutevar8x32_ps(sum_b0_1, perm_indices_b1);
                        sum_b0_2 = _mm256_permutevar8x32_ps(sum_b0_2, perm_indices_b2);
                        sum_b0_3 = _mm256_permutevar8x32_ps(sum_b0_3, perm_indices_b3);
                        sum_b0_4 = _mm256_permutevar8x32_ps(sum_b0_4, perm_indices_b4);
                        sum_b0_5 = _mm256_permutevar8x32_ps(sum_b0_5, perm_indices_b5);
                        sum_b0_6 = _mm256_permutevar8x32_ps(sum_b0_6, perm_indices_b6);
                        sum_b0_7 = _mm256_permutevar8x32_ps(sum_b0_7, perm_indices_b7);
                        sum_b1_0 = _mm256_permutevar8x32_ps(sum_b1_0, perm_indices_b0);
                        sum_b1_1 = _mm256_permutevar8x32_ps(sum_b1_1, perm_indices_b1);
                        sum_b1_2 = _mm256_permutevar8x32_ps(sum_b1_2, perm_indices_b2);
                        sum_b1_3 = _mm256_permutevar8x32_ps(sum_b1_3, perm_indices_b3);
                        sum_b1_4 = _mm256_permutevar8x32_ps(sum_b1_4, perm_indices_b4);
                        sum_b1_5 = _mm256_permutevar8x32_ps(sum_b1_5, perm_indices_b5);
                        sum_b1_6 = _mm256_permutevar8x32_ps(sum_b1_6, perm_indices_b6);
                        sum_b1_7 = _mm256_permutevar8x32_ps(sum_b1_7, perm_indices_b7);

                        sum_b0_3 = _mm256_mul_ps(sum_b0_3, m_3);
                        sum_b0_5 = _mm256_mul_ps(sum_b0_5, m_5);
                        sum_b0_7 = _mm256_mul_ps(sum_b0_7, m_7);
                        sum_b1_3 = _mm256_mul_ps(sum_b1_3, m_3);
                        sum_b1_5 = _mm256_mul_ps(sum_b1_5, m_5);
                        sum_b1_7 = _mm256_mul_ps(sum_b1_7, m_7);

                        sum_b0_0 = _mm256_fmadd_ps(m_1, sum_b0_1, sum_b0_0);
                        sum_b0_2 = _mm256_fmadd_ps(m_2, sum_b0_2, sum_b0_3);
                        sum_b0_4 = _mm256_fmadd_ps(m_4, sum_b0_4, sum_b0_5);
                        sum_b0_6 = _mm256_fmadd_ps(m_6, sum_b0_6, sum_b0_7);
                        sum_b1_0 = _mm256_fmadd_ps(m_1, sum_b1_1, sum_b1_0);
                        sum_b1_2 = _mm256_fmadd_ps(m_2, sum_b1_2, sum_b1_3);
                        sum_b1_4 = _mm256_fmadd_ps(m_4, sum_b1_4, sum_b1_5);
                        sum_b1_6 = _mm256_fmadd_ps(m_6, sum_b1_6, sum_b1_7);
                        sum_b0_0 = _mm256_add_ps(sum_b0_0, sum_b0_2);
                        sum_b0_4 = _mm256_add_ps(sum_b0_4, sum_b0_6);
                        sum_b0_0 = _mm256_add_ps(sum_b0_0, sum_b0_4);
                        sum_b1_0 = _mm256_add_ps(sum_b1_0, sum_b1_2);
                        sum_b1_4 = _mm256_add_ps(sum_b1_4, sum_b1_6);
                        sum_b1_0 = _mm256_add_ps(sum_b1_0, sum_b1_4);
                        int out_b0_base_idx = (b_idx + 0) * out_stride_b + co_idx * out_stride_co +
                                              lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                              lo3_idx * out_stride_lo3;
                        _mm256_store_ps(&out_ptr[out_b0_base_idx], sum_b0_0);
                        int out_b1_base_idx = (b_idx + 1) * out_stride_b + co_idx * out_stride_co +
                                              lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                              lo3_idx * out_stride_lo3;
                        _mm256_store_ps(&out_ptr[out_b1_base_idx], sum_b1_0);
                    }
                }
            }
        }
    }

    for (; b_idx < b; b_idx++) {
        for (int co_idx = 0; co_idx < co; co_idx++) {
            __m256 init_sum0 = _mm256_setzero_ps();
            if (bias_ptr != nullptr) {
                __m256i element_offsets =
                    _mm256_mullo_epi32(indices, _mm256_set1_epi32(bias_stride_n));
                init_sum0 = _mm256_i32gather_ps(bias_ptr + co_idx, element_offsets, 4);
            }
            for (int lo1_idx = 0; lo1_idx < lo1; lo1_idx++) {
                for (int lo2_idx = 0; lo2_idx < lo2; lo2_idx++) {
                    for (int lo3_idx = 0; lo3_idx < lo3; lo3_idx++) {
                        __m256 sum_0 = init_sum0;
                        __m256 sum_1 = _mm256_setzero_ps();
                        __m256 sum_2 = _mm256_setzero_ps();
                        __m256 sum_3 = _mm256_setzero_ps();
                        __m256 sum_4 = _mm256_setzero_ps();
                        __m256 sum_5 = _mm256_setzero_ps();
                        __m256 sum_6 = _mm256_setzero_ps();
                        __m256 sum_7 = _mm256_setzero_ps();
                        k1_start =
                            std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k1_end = std::min(
                            k1, (li1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                        k2_start =
                            std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k2_end = std::min(
                            k2, (li2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                        k3_start =
                            std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        k3_end = std::min(
                            k3, (li3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                        for (int ci_idx = 0; ci_idx < ci; ci_idx++) {
                            for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                    li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                    for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                        li3_idx = lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                        a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                        li1_idx * x_stride_li1 +
                                                        li2_idx * x_stride_li2 +
                                                        li3_idx * x_stride_li3;
                                        __m256 loaded_values =
                                            _mm256_load_ps(x_ptr + a_b0_base_idx);
                                        alignas(32) float
                                            a_arr[8];  // Ensure 32-byte alignment for __m256
                                        _mm256_store_ps(a_arr, loaded_values);

                                        b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                     k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                     k3_idx;

                                        __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                                        __m256i element_offsets = _mm256_mullo_epi32(
                                            indices, _mm256_set1_epi32(w_stride_n));
                                        __m256 b = _mm256_i32gather_ps(w_ptr + b_base_idx,
                                                                       element_offsets, 4);

                                        __m256 loaded_values_b = _mm256_i32gather_ps(
                                            w_ptr + b_base_idx, element_offsets, 4);
                                        alignas(32) float
                                            b_arr[8];  // Ensure 32-byte alignment for __m256
                                        _mm256_store_ps(b_arr, loaded_values_b);

                                        __m256 a_0 = _mm256_set1_ps(a_arr[0]);
                                        __m256 a_1 = _mm256_set1_ps(a_arr[1]);
                                        __m256 a_2 = _mm256_set1_ps(a_arr[2]);
                                        __m256 a_3 = _mm256_set1_ps(a_arr[3]);
                                        __m256 a_4 = _mm256_set1_ps(a_arr[4]);
                                        __m256 a_5 = _mm256_set1_ps(a_arr[5]);
                                        __m256 a_6 = _mm256_set1_ps(a_arr[6]);
                                        __m256 a_7 = _mm256_set1_ps(a_arr[7]);

                                        sum_0 = _mm256_fmadd_ps(b, a_0, sum_0);
                                        sum_1 = _mm256_fmadd_ps(b, a_1, sum_1);
                                        sum_2 = _mm256_fmadd_ps(b, a_2, sum_2);
                                        sum_3 = _mm256_fmadd_ps(b, a_3, sum_3);
                                        sum_4 = _mm256_fmadd_ps(b, a_4, sum_4);
                                        sum_5 = _mm256_fmadd_ps(b, a_5, sum_5);
                                        sum_6 = _mm256_fmadd_ps(b, a_6, sum_6);
                                        sum_7 = _mm256_fmadd_ps(b, a_7, sum_7);
                                    }
                                }
                            }
                        }

                        sum_0 = _mm256_permutevar8x32_ps(sum_0, perm_indices_b0);
                        sum_1 = _mm256_permutevar8x32_ps(sum_1, perm_indices_b1);
                        sum_2 = _mm256_permutevar8x32_ps(sum_2, perm_indices_b2);
                        sum_3 = _mm256_permutevar8x32_ps(sum_3, perm_indices_b3);
                        sum_4 = _mm256_permutevar8x32_ps(sum_4, perm_indices_b4);
                        sum_5 = _mm256_permutevar8x32_ps(sum_5, perm_indices_b5);
                        sum_6 = _mm256_permutevar8x32_ps(sum_6, perm_indices_b6);
                        sum_7 = _mm256_permutevar8x32_ps(sum_7, perm_indices_b7);

                        sum_3 = _mm256_mul_ps(sum_3, m_3);
                        sum_5 = _mm256_mul_ps(sum_5, m_5);
                        sum_7 = _mm256_mul_ps(sum_7, m_7);

                        sum_0 = _mm256_fmadd_ps(m_1, sum_1, sum_0);
                        sum_2 = _mm256_fmadd_ps(m_2, sum_2, sum_3);
                        sum_4 = _mm256_fmadd_ps(m_4, sum_4, sum_5);
                        sum_6 = _mm256_fmadd_ps(m_6, sum_6, sum_7);

                        sum_0 = _mm256_add_ps(sum_0, sum_2);
                        sum_4 = _mm256_add_ps(sum_4, sum_6);
                        sum_0 = _mm256_add_ps(sum_0, sum_4);

                        out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                          lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                          lo3_idx * out_stride_lo3;

                        _mm256_store_ps(&out_ptr[out_b0_base_idx], sum_0);
                    }
                }
            }
        }
    }

#endif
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
    _clifford_conv_3d_forward_vector(B, CI, LI1, LI2, LI3, N, CO, LO1, LO2, LO3, K1, K2, K3,
                                     stride1, stride2, stride3, padding1, padding2, padding3,
                                     dilation1, dilation2, dilation3, groups, x_ptr, w_ptr, g_ptr,
                                     bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_conv_3d_forward> map_clifford_conv_3d_forward = {
    {"baseline", _clifford_conv_3d_forward_baseline},
    // {"first_optimization", _clifford_conv_3d_forward_first_optimization},
    // {"unrolled_kernel", _clifford_conv_3d_forward_unroll_kernel},
    // {"unrolled_kernel_optimized", _clifford_conv_3d_forward_unroll_kernel_optimized},
    // {"unrolling_2b_associativity", _clifford_conv_3d_forward_unrolling_2b_associativity},
    {"unrolling_vector", _clifford_conv_3d_forward_vector},
    {"unrolling_vector b2", _clifford_conv_3d_forward_vector_b2},
    // {"unrolling_vector b4", _clifford_conv_3d_forward_vector_b4},
    // {"unrolling_vector b8", _clifford_conv_3d_forward_vector_b8},
    // {"unrolling_vector b16", _clifford_conv_3d_forward_vector_b16},
};
