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

void _clifford_conv_1d_forward_first_optimization(const int B, const int CI, const int LI,
                                                  const int N, const int CO, const int LO,
                                                  const int K, const int stride, const int padding,
                                                  const int dilation, const int groups,
                                                  const float *x_ptr, const float *w_ptr,
                                                  const float *g_ptr, const float *bias_ptr,
                                                  float *kernel_ptr, float *out_ptr) {
    const int x_stride_li = N;
    const int x_stride_ci = N * LI;
    const int x_stride_b = N * LI * CI;

    const int w_stride_ci = K;
    const int w_stride_co = K * CI;
    const int w_stride_n = K * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo = N;
    const int out_stride_co = N * LO;
    const int out_stride_b = N * LO * CO;

    float g1 = g_ptr[0];

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                float sum0 = 0;
                float sum1 = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0 = w_ptr[0 * w_stride_n + b_base_idx];
                        b1 = w_ptr[1 * w_stride_n + b_base_idx];
                        sum0 += a0 * b0 + g1 * a1 * b1;
                        sum1 += a0 * b1 + a1 * b0;
                    }
                }
                int out_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx + 0] = sum0 + bias0;
                out_ptr[out_base_idx + 1] = sum1 + bias1;
            }
        }
    }
}

void _clifford_conv_1d_forward_unrolling_2b(const int B, const int CI, const int LI, const int N,
                                            const int CO, const int LO, const int K,
                                            const int stride, const int padding, const int dilation,
                                            const int groups, const float *x_ptr,
                                            const float *w_ptr, const float *g_ptr,
                                            const float *bias_ptr, float *kernel_ptr,
                                            float *out_ptr) {
    const int x_stride_li = N;
    const int x_stride_ci = N * LI;
    const int x_stride_b = N * LI * CI;

    const int w_stride_ci = K;
    const int w_stride_co = K * CI;
    const int w_stride_n = K * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo = N;
    const int out_stride_co = N * LO;
    const int out_stride_b = N * LO * CO;

    float g1 = g_ptr[0];

    int b_idx, co_idx, ci_idx, lo_idx, k_idx, li_idx;
    int a_b0_ci0_base_idx, a_b0_ci1_base_idx, a_b1_ci0_base_idx, a_b1_ci1_base_idx;
    int b_ci0_base_idx, b_ci1_base_idx;
    int out_b0_base_idx, out_b1_base_idx;
    float bias0;
    float bias1;
    int k_start;
    int k_end;
    float sum0_b0;
    float sum0_b1;
    float sum1_b0;
    float sum1_b1;
    float sum0_b0_ci0;
    float sum0_b0_ci1;
    float sum0_b1_ci0;
    float sum0_b1_ci1;
    float sum1_b0_ci0;
    float sum1_b0_ci1;
    float sum1_b1_ci0;
    float sum1_b1_ci1;
    float a0_b0_ci0, a0_b0_ci1, a0_b1_ci0, a0_b1_ci1;
    float a1_b0_ci0, a1_b0_ci1, a1_b1_ci0, a1_b1_ci1;
    float b0_ci0, b0_ci1;
    float b1_ci0, b1_ci1;

    b_idx = 0;
    for (; b_idx < B - 1; b_idx += 2) {
        for (co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (lo_idx = 0; lo_idx < LO; lo_idx++) {
                k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                sum0_b0 = 0;
                sum1_b0 = 0;
                sum0_b1 = 0;
                sum1_b1 = 0;
                ci_idx = 0;
                for (ci_idx = 0; ci_idx < CI; ci_idx++) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    sum0_b1_ci0 = 0;
                    sum1_b1_ci0 = 0;
                    for (k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        a_b1_ci0_base_idx = a_b0_ci0_base_idx + x_stride_b;
                        a0_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 0];
                        a1_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                        sum0_b1_ci0 += a0_b1_ci0 * b0_ci0 + g1 * a1_b1_ci0 * b1_ci0;
                        sum1_b1_ci0 += a0_b1_ci0 * b1_ci0 + a1_b1_ci0 * b0_ci0;
                    }
                    sum0_b0 += sum0_b0_ci0;
                    sum1_b0 += sum1_b0_ci0;
                    sum0_b1 += sum0_b1_ci0;
                    sum1_b1 += sum1_b1_ci0;
                }

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;

                out_b1_base_idx = out_b0_base_idx + out_stride_b;
                out_ptr[out_b1_base_idx + 0] = sum0_b1 + bias0;
                out_ptr[out_b1_base_idx + 1] = sum1_b1 + bias1;
            }
        }
    }
    // Handle remaining batches
    for (; b_idx < B; b_idx++) {
        for (co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (lo_idx = 0; lo_idx < LO; lo_idx++) {
                k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                sum0_b0 = 0;
                sum1_b0 = 0;
                ci_idx = 0;
                for (ci_idx = 0; ci_idx < CI; ci_idx++) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                    }
                    sum0_b0 += sum0_b0_ci0;
                    sum1_b0 += sum1_b0_ci0;
                }

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
            }
        }
    }
}

void _clifford_conv_1d_forward_unrolling_2ci(const int B, const int CI, const int LI, const int N,
                                             const int CO, const int LO, const int K,
                                             const int stride, const int padding,
                                             const int dilation, const int groups,
                                             const float *x_ptr, const float *w_ptr,
                                             const float *g_ptr, const float *bias_ptr,
                                             float *kernel_ptr, float *out_ptr) {
    const int x_stride_li = N;
    const int x_stride_ci = N * LI;
    const int x_stride_b = N * LI * CI;

    const int w_stride_ci = K;
    const int w_stride_co = K * CI;
    const int w_stride_n = K * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo = N;
    const int out_stride_co = N * LO;
    const int out_stride_b = N * LO * CO;

    float g1 = g_ptr[0];

    int b_idx, co_idx, ci_idx, lo_idx, k_idx, li_idx;
    int a_b0_ci0_base_idx, a_b0_ci1_base_idx, a_b1_ci0_base_idx, a_b1_ci1_base_idx;
    int b_ci0_base_idx, b_ci1_base_idx;
    int out_b0_base_idx, out_b1_base_idx;
    float bias0;
    float bias1;
    int k_start;
    int k_end;
    float sum0_b0;
    float sum0_b1;
    float sum1_b0;
    float sum1_b1;
    float sum0_b0_ci0;
    float sum0_b0_ci1;
    float sum0_b1_ci0;
    float sum0_b1_ci1;
    float sum1_b0_ci0;
    float sum1_b0_ci1;
    float sum1_b1_ci0;
    float sum1_b1_ci1;
    float a0_b0_ci0, a0_b0_ci1, a0_b1_ci0, a0_b1_ci1;
    float a1_b0_ci0, a1_b0_ci1, a1_b1_ci0, a1_b1_ci1;
    float b0_ci0, b0_ci1;
    float b1_ci0, b1_ci1;

    b_idx = 0;
    for (b_idx = 0; b_idx < B; b_idx++) {
        for (co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (lo_idx = 0; lo_idx < LO; lo_idx++) {
                k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                sum0_b0 = 0;
                sum1_b0 = 0;
                ci_idx = 0;
                for (; ci_idx < CI - 1; ci_idx += 2) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    sum0_b0_ci1 = 0;
                    sum1_b0_ci1 = 0;
                    for (k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        a_b0_ci1_base_idx = a_b0_ci0_base_idx + x_stride_ci;
                        a0_b0_ci1 = x_ptr[a_b0_ci1_base_idx + 0];
                        a1_b0_ci1 = x_ptr[a_b0_ci1_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        b_ci1_base_idx = b_ci0_base_idx + w_stride_ci;
                        b0_ci1 = w_ptr[0 * w_stride_n + b_ci1_base_idx];
                        b1_ci1 = w_ptr[1 * w_stride_n + b_ci1_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                        sum0_b0_ci1 += a0_b0_ci1 * b0_ci1 + g1 * a1_b0_ci1 * b1_ci1;
                        sum1_b0_ci1 += a0_b0_ci1 * b1_ci1 + a1_b0_ci1 * b0_ci1;
                    }
                    sum0_b0 += sum0_b0_ci0 + sum0_b0_ci1;
                    sum1_b0 += sum1_b0_ci0 + sum1_b0_ci1;
                }
                // Handle remaining input channels
                for (; ci_idx < CI; ci_idx++) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                    }
                    sum0_b0 += sum0_b0_ci0;
                    sum1_b0 += sum1_b0_ci0;
                }

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
            }
        }
    }
}

void _clifford_conv_1d_forward_unrolling_2b_2ci(const int B, const int CI, const int LI,
                                                const int N, const int CO, const int LO,
                                                const int K, const int stride, const int padding,
                                                const int dilation, const int groups,
                                                const float *x_ptr, const float *w_ptr,
                                                const float *g_ptr, const float *bias_ptr,
                                                float *kernel_ptr, float *out_ptr) {
    const int x_stride_li = N;
    const int x_stride_ci = N * LI;
    const int x_stride_b = N * LI * CI;

    const int w_stride_ci = K;
    const int w_stride_co = K * CI;
    const int w_stride_n = K * CI * CO;

    const int bias_stride_n = CO;

    const int out_stride_lo = N;
    const int out_stride_co = N * LO;
    const int out_stride_b = N * LO * CO;

    float g1 = g_ptr[0];

    int b_idx, co_idx, ci_idx, lo_idx, k_idx, li_idx;
    int a_b0_ci0_base_idx, a_b0_ci1_base_idx, a_b1_ci0_base_idx, a_b1_ci1_base_idx;
    int b_ci0_base_idx, b_ci1_base_idx;
    int out_b0_base_idx, out_b1_base_idx;
    float bias0;
    float bias1;
    int k_start;
    int k_end;
    float sum0_b0;
    float sum0_b1;
    float sum1_b0;
    float sum1_b1;
    float sum0_b0_ci0;
    float sum0_b0_ci1;
    float sum0_b1_ci0;
    float sum0_b1_ci1;
    float sum1_b0_ci0;
    float sum1_b0_ci1;
    float sum1_b1_ci0;
    float sum1_b1_ci1;
    float a0_b0_ci0, a0_b0_ci1, a0_b1_ci0, a0_b1_ci1;
    float a1_b0_ci0, a1_b0_ci1, a1_b1_ci0, a1_b1_ci1;
    float b0_ci0, b0_ci1;
    float b1_ci0, b1_ci1;

    b_idx = 0;
    for (; b_idx < B - 1; b_idx += 2) {
        for (co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (lo_idx = 0; lo_idx < LO; lo_idx++) {
                k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                sum0_b0 = 0;
                sum1_b0 = 0;
                sum0_b1 = 0;
                sum1_b1 = 0;
                ci_idx = 0;
                for (; ci_idx < CI - 1; ci_idx += 2) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    sum0_b0_ci1 = 0;
                    sum1_b0_ci1 = 0;
                    sum0_b1_ci0 = 0;
                    sum1_b1_ci0 = 0;
                    sum0_b1_ci1 = 0;
                    sum1_b1_ci1 = 0;
                    for (k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        a_b0_ci1_base_idx = a_b0_ci0_base_idx + x_stride_ci;
                        a0_b0_ci1 = x_ptr[a_b0_ci1_base_idx + 0];
                        a1_b0_ci1 = x_ptr[a_b0_ci1_base_idx + 1];

                        a_b1_ci0_base_idx = a_b0_ci0_base_idx + x_stride_b;
                        a0_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 0];
                        a1_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 1];

                        a_b1_ci1_base_idx = a_b1_ci0_base_idx + x_stride_ci;
                        a0_b1_ci1 = x_ptr[a_b1_ci1_base_idx + 0];
                        a1_b1_ci1 = x_ptr[a_b1_ci1_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        b_ci1_base_idx = b_ci0_base_idx + w_stride_ci;
                        b0_ci1 = w_ptr[0 * w_stride_n + b_ci1_base_idx];
                        b1_ci1 = w_ptr[1 * w_stride_n + b_ci1_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                        sum0_b0_ci1 += a0_b0_ci1 * b0_ci1 + g1 * a1_b0_ci1 * b1_ci1;
                        sum1_b0_ci1 += a0_b0_ci1 * b1_ci1 + a1_b0_ci1 * b0_ci1;
                        sum0_b1_ci0 += a0_b1_ci0 * b0_ci0 + g1 * a1_b1_ci0 * b1_ci0;
                        sum1_b1_ci0 += a0_b1_ci0 * b1_ci0 + a1_b1_ci0 * b0_ci0;
                        sum0_b1_ci1 += a0_b1_ci1 * b0_ci1 + g1 * a1_b1_ci1 * b1_ci1;
                        sum1_b1_ci1 += a0_b1_ci1 * b1_ci1 + a1_b1_ci1 * b0_ci1;
                    }
                    sum0_b0 += sum0_b0_ci0 + sum0_b0_ci1;
                    sum1_b0 += sum1_b0_ci0 + sum1_b0_ci1;
                    sum0_b1 += sum0_b1_ci0 + sum0_b1_ci1;
                    sum1_b1 += sum1_b1_ci0 + sum1_b1_ci1;
                }
                // Handle remaining input channels
                for (; ci_idx < CI; ci_idx++) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    sum0_b1_ci0 = 0;
                    sum1_b1_ci0 = 0;
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        a_b1_ci0_base_idx = a_b0_ci0_base_idx + x_stride_b;
                        a0_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 0];
                        a1_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                        sum0_b1_ci0 += a0_b1_ci0 * b0_ci0 + g1 * a1_b1_ci0 * b1_ci0;
                        sum1_b1_ci0 += a0_b1_ci0 * b1_ci0 + a1_b1_ci0 * b0_ci0;
                    }
                    sum0_b0 += sum0_b0_ci0;
                    sum1_b0 += sum1_b0_ci0;
                    sum0_b1 += sum0_b1_ci0;
                    sum1_b1 += sum1_b1_ci0;
                }

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;

                out_b1_base_idx = out_b0_base_idx + out_stride_b;
                out_ptr[out_b1_base_idx + 0] = sum0_b1 + bias0;
                out_ptr[out_b1_base_idx + 1] = sum1_b1 + bias1;
            }
        }
    }
    // Handle remaining batches
    for (; b_idx < B; b_idx++) {
        for (co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (lo_idx = 0; lo_idx < LO; lo_idx++) {
                k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                sum0_b0 = 0;
                sum1_b0 = 0;
                ci_idx = 0;
                for (; ci_idx < CI - 1; ci_idx += 2) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    sum0_b0_ci1 = 0;
                    sum1_b0_ci1 = 0;
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        a_b0_ci1_base_idx = a_b0_ci0_base_idx + x_stride_ci;
                        a0_b0_ci1 = x_ptr[a_b0_ci1_base_idx + 0];
                        a1_b0_ci1 = x_ptr[a_b0_ci1_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        b_ci1_base_idx = b_ci0_base_idx + w_stride_ci;
                        b0_ci1 = w_ptr[0 * w_stride_n + b_ci1_base_idx];
                        b1_ci1 = w_ptr[1 * w_stride_n + b_ci1_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                        sum0_b0_ci1 += a0_b0_ci1 * b0_ci1 + g1 * a1_b0_ci1 * b1_ci1;
                        sum1_b0_ci1 += a0_b0_ci1 * b1_ci1 + a1_b0_ci1 * b0_ci1;
                    }
                    sum0_b0 += sum0_b0_ci0 + sum0_b0_ci1;
                    sum1_b0 += sum1_b0_ci0 + sum1_b0_ci1;
                }
                // Handle remaining input channels
                for (; ci_idx < CI; ci_idx++) {
                    sum0_b0_ci0 = 0;
                    sum1_b0_ci0 = 0;
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum0_b0_ci0 += a0_b0_ci0 * b0_ci0 + g1 * a1_b0_ci0 * b1_ci0;
                        sum1_b0_ci0 += a0_b0_ci0 * b1_ci0 + a1_b0_ci0 * b0_ci0;
                    }
                    sum0_b0 += sum0_b0_ci0;
                    sum1_b0 += sum1_b0_ci0;
                }

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
            }
        }
    }
}

void _clifford_conv_1d_forward(const int B, const int CI, const int LI, const int N, const int CO,
                               const int LO, const int K, const int stride, const int padding,
                               const int dilation, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr) {
    _clifford_conv_1d_forward_unrolling_2b(B, CI, LI, N, CO, LO, K, stride, padding, dilation,
                                           groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr,
                                           out_ptr);
}

std::map<std::string, f_signature_clifford_conv_1d_forward> map_clifford_conv_1d_forward = {
    {"baseline", _clifford_conv_1d_forward_baseline},
    {"first_optimization", _clifford_conv_1d_forward_first_optimization},
    {"unrolling_2b", _clifford_conv_1d_forward_unrolling_2b},
    {"unrolling_2ci", _clifford_conv_1d_forward_unrolling_2ci},
    {"unrolling_2b_2ci", _clifford_conv_1d_forward_unrolling_2b_2ci},
};
