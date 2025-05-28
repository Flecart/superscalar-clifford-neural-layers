#include <iostream>

#include "cliffordconv.h"
#include "cliffordkernels.h"

#ifdef __x86_64__
#include "immintrin.h"
#endif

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

void _clifford_conv_1d_forward_other_optimization(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *_, float *out_ptr) {
    const float g1 = g_ptr[0];

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * CO + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * CO + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                float sum0 = 0;
                float sum1 = 0;
                float sum2 = 0;
                float sum3 = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;
                        sum0 += a0 * b0;
                        sum1 += a1 * b1;
                        sum2 += a0 * b1;
                        sum3 += a1 * b0;
                    }
                }
                sum0 += sum1 * g1;
                sum2 += sum3;
                int out_base_idx = b_idx * CO * LO * N + co_idx * LO * N + lo_idx * N;
                out_ptr[out_base_idx + 0] = sum0 + bias0;
                out_ptr[out_base_idx + 1] = sum2 + bias1;
            }
        }
    }
}

void _clifford_conv_1d_forward_other_vectorized(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *_, float *out_ptr) {
#ifdef __x86_64__
    if (dilation != 1) {
        _clifford_conv_1d_forward_other_optimization(B, CI, LI, N, CO, LO, K, stride, padding,
                                                     dilation, groups, x_ptr, w_ptr, g_ptr,
                                                     bias_ptr, _, out_ptr);
        return;
    }
    // idea here is just to vectorize kernel multiplication part (the inner part).
    const float g1 = g_ptr[0];

    __m256 zero = _mm256_setzero_ps();
    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * CO + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * CO + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                __m256 sum0 = zero;
                __m256 sum1 = zero;
                __m256 sum2 = zero;
                __m256 sum3 = zero;

                float sum0_f = 0;
                float sum1_f = 0;
                float sum2_f = 0;
                float sum3_f = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    int k_idx = k_start;
                    for (; k_idx < k_end - 7; k_idx += 8) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;

                        __m256 x0 = _mm256_loadu_ps(x_ptr + a_base_idx);  // a0r, a0i,
                        __m256 x1 = _mm256_loadu_ps(x_ptr + a_base_idx +
                                                    8);  // a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i

                        __m256 x_real_mixed = _mm256_shuffle_ps(
                            x0, x1,
                            _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                        __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                        __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                        __m256d real_pd =
                            _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd =
                            _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real = _mm256_castpd_ps(real_pd);
                        __m256 x_imag = _mm256_castpd_ps(imag_pd);

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;

                        __m256 b0 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx);
                        __m256 b1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx);
                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;
                        sum0 = _mm256_fmadd_ps(b0, x_real, sum0);
                        sum1 = _mm256_fmadd_ps(b1, x_imag, sum1);
                        sum2 = _mm256_fmadd_ps(b1, x_real, sum2);
                        sum3 = _mm256_fmadd_ps(b0, x_imag, sum3);
                    }
                    for (; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        sum0_f += a0 * b0;
                        sum1_f += a1 * b1;
                        sum2_f += a0 * b1;
                        sum3_f += a1 * b0;
                    }
                }
                sum0 = _mm256_hadd_ps(sum0, sum0);
                sum1 = _mm256_hadd_ps(sum1, sum1);
                sum2 = _mm256_hadd_ps(sum2, sum2);
                sum3 = _mm256_hadd_ps(sum3, sum3);
                sum0_f += sum0[0] + sum0[1] + sum0[4] + sum0[5];
                sum1_f += sum1[0] + sum1[1] + sum1[4] + sum1[5];
                sum2_f += sum2[0] + sum2[1] + sum2[4] + sum2[5];
                sum3_f += sum3[0] + sum3[1] + sum3[4] + sum3[5];
                sum0_f = sum0_f + sum1_f * g1;
                sum2_f += sum3_f;
                int out_base_idx = b_idx * CO * LO * N + co_idx * LO * N + lo_idx * N;
                out_ptr[out_base_idx + 0] = sum0_f + bias0;
                out_ptr[out_base_idx + 1] = sum2_f + bias1;
            }
        }
    }
#else {
    _clifford_conv_1d_forward_other_optimization(B, CI, LI, N, CO, LO, K, stride, padding, dilation,
                                                 groups, x_ptr, w_ptr, g_ptr, bias_ptr, _, out_ptr);
}
#endif
}

void _clifford_conv_1d_forward_other_vectorized_unroll_4ci(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *_, float *out_ptr) {
#ifdef __x86_64__
    if (dilation != 1) {
        _clifford_conv_1d_forward_other_optimization(B, CI, LI, N, CO, LO, K, stride, padding,
                                                     dilation, groups, x_ptr, w_ptr, g_ptr,
                                                     bias_ptr, _, out_ptr);
        return;
    }
    const float g1 = g_ptr[0];

    __m256 zero = _mm256_setzero_ps();
    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * CO + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * CO + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                __m256 sum0 = zero;
                __m256 sum0x = zero;  // we need these so that we can issue fma in parallel.
                __m256 sum1 = zero;
                __m256 sum1x = zero;
                __m256 sum2 = zero;
                __m256 sum2x = zero;
                __m256 sum3 = zero;
                __m256 sum3x = zero;

                float sum0_f = 0;
                float sum1_f = 0;
                float sum2_f = 0;
                float sum3_f = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                int ci_idx = 0;
                for (; ci_idx < CI - 3; ci_idx += 4) {
                    int k_idx = k_start;
                    for (; k_idx < k_end - 7; k_idx += 8) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;

                        __m256 x0 = _mm256_loadu_ps(x_ptr + a_base_idx);  // a0r, a0i,
                        __m256 x1 = _mm256_loadu_ps(x_ptr + a_base_idx +
                                                    8);  // a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i
                        __m256 x0_1 =
                            _mm256_loadu_ps(x_ptr + a_base_idx +
                                            1 * LI * N);  // a4r, a4i, a5r, a5i, a6r, a6i, a7r, a7i
                        __m256 x1_1 = _mm256_loadu_ps(x_ptr + a_base_idx + 1 * LI * N +
                                                      8);  // a5r, a5i, a6r, a6i, a7r, a7i, a8r, a8i
                        __m256 x0_2 = _mm256_loadu_ps(
                            x_ptr + a_base_idx +
                            2 * LI * N);  // a8r, a8i, a9r, a9i, a10r, a10i, a11r, a11i
                        __m256 x1_2 =
                            _mm256_loadu_ps(x_ptr + a_base_idx + 2 * LI * N +
                                            8);  // a9r, a9i, a10r, a10i, a11r, a11i, a12r, a12i
                        __m256 x0_3 = _mm256_loadu_ps(
                            x_ptr + a_base_idx +
                            3 * LI * N);  // a12r, a12i, a13r, a13i, a14r, a14i, a15r, a15i
                        __m256 x1_3 =
                            _mm256_loadu_ps(x_ptr + a_base_idx + 3 * LI * N +
                                            8);  // a13r, a13i, a14r, a14i, a15r, a15i, a16r, a16i

                        __m256 x_real_mixed = _mm256_shuffle_ps(
                            x0, x1,
                            _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                        __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                        __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                        __m256d real_pd =
                            _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd =
                            _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real = _mm256_castpd_ps(real_pd);
                        __m256 x_imag = _mm256_castpd_ps(imag_pd);

                        __m256 x_real_mixed_1 =
                            _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(2, 0, 2, 0));
                        __m256 x_imag_mixed_1 =
                            _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd_1 = _mm256_castps_pd(x_real_mixed_1);
                        __m256d temp_im_pd_1 = _mm256_castps_pd(x_imag_mixed_1);
                        __m256d real_pd_1 =
                            _mm256_permute4x64_pd(temp_re_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd_1 =
                            _mm256_permute4x64_pd(temp_im_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real_1 = _mm256_castpd_ps(real_pd_1);
                        __m256 x_imag_1 = _mm256_castpd_ps(imag_pd_1);

                        __m256 x_real_mixed_2 =
                            _mm256_shuffle_ps(x0_2, x1_2, _MM_SHUFFLE(2, 0, 2, 0));
                        __m256 x_imag_mixed_2 =
                            _mm256_shuffle_ps(x0_2, x1_2, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd_2 = _mm256_castps_pd(x_real_mixed_2);
                        __m256d temp_im_pd_2 = _mm256_castps_pd(x_imag_mixed_2);
                        __m256d real_pd_2 =
                            _mm256_permute4x64_pd(temp_re_pd_2, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd_2 =
                            _mm256_permute4x64_pd(temp_im_pd_2, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real_2 = _mm256_castpd_ps(real_pd_2);
                        __m256 x_imag_2 = _mm256_castpd_ps(imag_pd_2);

                        __m256 x_real_mixed_3 =
                            _mm256_shuffle_ps(x0_3, x1_3, _MM_SHUFFLE(2, 0, 2, 0));
                        __m256 x_imag_mixed_3 =
                            _mm256_shuffle_ps(x0_3, x1_3, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd_3 = _mm256_castps_pd(x_real_mixed_3);
                        __m256d temp_im_pd_3 = _mm256_castps_pd(x_imag_mixed_3);
                        __m256d real_pd_3 =
                            _mm256_permute4x64_pd(temp_re_pd_3, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd_3 =
                            _mm256_permute4x64_pd(temp_im_pd_3, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real_3 = _mm256_castpd_ps(real_pd_3);
                        __m256 x_imag_3 = _mm256_castpd_ps(imag_pd_3);

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;

                        __m256 b0 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx);
                        __m256 b1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx);
                        __m256 b0_1 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx + 1 * K);
                        __m256 b1_1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx + 1 * K);
                        __m256 b0_2 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx + 2 * K);
                        __m256 b1_2 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx + 2 * K);
                        __m256 b0_3 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx + 3 * K);
                        __m256 b1_3 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx + 3 * K);

                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;

                        // with x variables we should be able to issue 8 fmadds in parallel-pipeline
                        // so the ports should be always busy.
                        sum0 = _mm256_fmadd_ps(b0, x_real, sum0);
                        sum0 = _mm256_fmadd_ps(b0_1, x_real_1, sum0);
                        sum0x = _mm256_fmadd_ps(b0_2, x_real_2, sum0x);
                        sum0x = _mm256_fmadd_ps(b0_3, x_real_3, sum0x);

                        sum1 = _mm256_fmadd_ps(b1, x_imag, sum1);
                        sum1 = _mm256_fmadd_ps(b1_1, x_imag_1, sum1);
                        sum1x = _mm256_fmadd_ps(b1_2, x_imag_2, sum1x);
                        sum1x = _mm256_fmadd_ps(b1_3, x_imag_3, sum1x);

                        sum2 = _mm256_fmadd_ps(b1, x_real, sum2);
                        sum2 = _mm256_fmadd_ps(b1_1, x_real_1, sum2);
                        sum2x = _mm256_fmadd_ps(b1_2, x_real_2, sum2x);
                        sum2x = _mm256_fmadd_ps(b1_3, x_real_3, sum2x);

                        sum3 = _mm256_fmadd_ps(b0, x_imag, sum3);
                        sum3 = _mm256_fmadd_ps(b0_1, x_imag_1, sum3);
                        sum3x = _mm256_fmadd_ps(b0_2, x_imag_2, sum3x);
                        sum3x = _mm256_fmadd_ps(b0_3, x_imag_3, sum3x);
                    }
                    for (; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        float a0_1 = x_ptr[a_base_idx + 1 * LI * N];  // these should be cache fr
                        float a1_1 = x_ptr[a_base_idx + 1 * LI * N + 1];
                        float a0_2 = x_ptr[a_base_idx + 2 * LI * N];
                        float a1_2 = x_ptr[a_base_idx + 2 * LI * N + 1];
                        float a0_3 = x_ptr[a_base_idx + 3 * LI * N];
                        float a1_3 = x_ptr[a_base_idx + 3 * LI * N + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        float b0_1 = w_ptr[0 * K * CI * CO + b_base_idx + 1 * K];
                        float b1_1 = w_ptr[1 * K * CI * CO + b_base_idx + 1 * K];
                        float b0_2 = w_ptr[0 * K * CI * CO + b_base_idx + 2 * K];
                        float b1_2 = w_ptr[1 * K * CI * CO + b_base_idx + 2 * K];
                        float b0_3 = w_ptr[0 * K * CI * CO + b_base_idx + 3 * K];
                        float b1_3 = w_ptr[1 * K * CI * CO + b_base_idx + 3 * K];
                        sum0_f += a0 * b0;
                        sum0_f += a0_1 * b0_1;
                        sum0_f += a0_2 * b0_2;
                        sum0_f += a0_3 * b0_3;

                        sum1_f += a1 * b1;
                        sum1_f += a1_1 * b1_1;
                        sum1_f += a1_2 * b1_2;
                        sum1_f += a1_3 * b1_3;

                        sum2_f += a0 * b1;
                        sum2_f += a0_1 * b1_1;
                        sum2_f += a0_2 * b1_2;
                        sum2_f += a0_3 * b1_3;

                        sum3_f += a1 * b0;
                        sum3_f += a1_1 * b0_1;
                        sum3_f += a1_2 * b0_2;
                        sum3_f += a1_3 * b0_3;
                    }
                }

                for (; ci_idx < CI; ci_idx++) {
                    int k_idx = k_start;
                    for (; k_idx < k_end - 7; k_idx += 8) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;

                        __m256 x0 = _mm256_loadu_ps(x_ptr + a_base_idx);  // a0r, a0i,
                        __m256 x1 = _mm256_loadu_ps(x_ptr + a_base_idx +
                                                    8);  // a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i

                        __m256 x_real_mixed = _mm256_shuffle_ps(
                            x0, x1,
                            _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                        __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                        __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                        __m256d real_pd =
                            _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd =
                            _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real = _mm256_castpd_ps(real_pd);
                        __m256 x_imag = _mm256_castpd_ps(imag_pd);

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;

                        __m256 b0 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx);
                        __m256 b1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx);
                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;
                        sum0 = _mm256_fmadd_ps(b0, x_real, sum0);
                        sum1 = _mm256_fmadd_ps(b1, x_imag, sum1);
                        sum2 = _mm256_fmadd_ps(b1, x_real, sum2);
                        sum3 = _mm256_fmadd_ps(b0, x_imag, sum3);
                    }
                    for (; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        sum0_f += a0 * b0;
                        sum1_f += a1 * b1;
                        sum2_f += a0 * b1;
                        sum3_f += a1 * b0;
                    }
                }
                sum0 = _mm256_add_ps(sum0, sum0x);
                sum0 = _mm256_hadd_ps(sum0, sum0);
                sum1 = _mm256_add_ps(sum1, sum1x);
                sum1 = _mm256_hadd_ps(sum1, sum1);
                sum2 = _mm256_add_ps(sum2, sum2x);
                sum2 = _mm256_hadd_ps(sum2, sum2);
                sum3 = _mm256_add_ps(sum3, sum3x);
                sum3 = _mm256_hadd_ps(sum3, sum3);
                sum0_f += sum0[0] + sum0[1] + sum0[4] + sum0[5];
                sum1_f += sum1[0] + sum1[1] + sum1[4] + sum1[5];
                sum2_f += sum2[0] + sum2[1] + sum2[4] + sum2[5];
                sum3_f += sum3[0] + sum3[1] + sum3[4] + sum3[5];
                sum0_f = sum0_f + sum1_f * g1;
                sum2_f += sum3_f;
                int out_base_idx = b_idx * CO * LO * N + co_idx * LO * N + lo_idx * N;
                out_ptr[out_base_idx + 0] = sum0_f + bias0;
                out_ptr[out_base_idx + 1] = sum2_f + bias1;
            }
        }
    }
#else {
    _clifford_conv_1d_forward_other_optimization(B, CI, LI, N, CO, LO, K, stride, padding, dilation,
                                                 groups, x_ptr, w_ptr, g_ptr, bias_ptr, _, out_ptr);
}
#endif
}

void _clifford_conv_1d_forward_other_vectorized_unroll_2b(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *_, float *out_ptr) {
#ifdef __x86_64__
    if (dilation != 1) {
        _clifford_conv_1d_forward_other_vectorized(B, CI, LI, N, CO, LO, K, stride, padding,
                                                   dilation, groups, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   _, out_ptr);
        return;
    }
    const float g1 = g_ptr[0];

    __m256 zero = _mm256_setzero_ps();
    int b_idx = 0;
    for (; b_idx < B - 1; b_idx += 2) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * CO + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * CO + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                __m256 sum0 = zero;
                __m256 sum1 = zero;
                __m256 sum2 = zero;
                __m256 sum3 = zero;

                __m256 sum0_1 = zero;
                __m256 sum1_1 = zero;
                __m256 sum2_1 = zero;
                __m256 sum3_1 = zero;

                float sum0_f = 0;
                float sum1_f = 0;
                float sum2_f = 0;
                float sum3_f = 0;
                float sum0_f_1 = 0;
                float sum1_f_1 = 0;
                float sum2_f_1 = 0;
                float sum3_f_1 = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                int ci_idx = 0;
                for (; ci_idx < CI; ci_idx++) {
                    int k_idx = k_start;
                    for (; k_idx < k_end - 7; k_idx += 8) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;

                        __m256 x0 = _mm256_loadu_ps(x_ptr + a_base_idx);  // a0r, a0i,
                        __m256 x1 = _mm256_loadu_ps(x_ptr + a_base_idx +
                                                    8);  // a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i
                        __m256 x0_1 = _mm256_loadu_ps(
                            x_ptr + a_base_idx +
                            1 * CI * LI * N);  // a4r, a4i, a5r, a5i, a6r, a6i, a7r, a7i
                        __m256 x1_1 = _mm256_loadu_ps(x_ptr + a_base_idx + 1 * CI * LI * N +
                                                      8);  // a5r, a5i, a6r, a6i, a7r, a7i, a8r, a8i

                        __m256 x_real_mixed = _mm256_shuffle_ps(
                            x0, x1,
                            _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                        __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                        __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                        __m256d real_pd =
                            _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd =
                            _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real = _mm256_castpd_ps(real_pd);
                        __m256 x_imag = _mm256_castpd_ps(imag_pd);

                        __m256 x_real_mixed_1 =
                            _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(2, 0, 2, 0));
                        __m256 x_imag_mixed_1 =
                            _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd_1 = _mm256_castps_pd(x_real_mixed_1);
                        __m256d temp_im_pd_1 = _mm256_castps_pd(x_imag_mixed_1);
                        __m256d real_pd_1 =
                            _mm256_permute4x64_pd(temp_re_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd_1 =
                            _mm256_permute4x64_pd(temp_im_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real_1 = _mm256_castpd_ps(real_pd_1);
                        __m256 x_imag_1 = _mm256_castpd_ps(imag_pd_1);

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;

                        __m256 b0 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx);
                        __m256 b1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx);

                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;

                        // with x variables we should be able to issue 8 fmadds in parallel-pipeline
                        // so the ports should be always busy.
                        sum0 = _mm256_fmadd_ps(b0, x_real, sum0);
                        sum0_1 = _mm256_fmadd_ps(b0, x_real_1, sum0_1);

                        sum1 = _mm256_fmadd_ps(b1, x_imag, sum1);
                        sum1_1 = _mm256_fmadd_ps(b1, x_imag_1, sum1_1);

                        sum2 = _mm256_fmadd_ps(b1, x_real, sum2);
                        sum2_1 = _mm256_fmadd_ps(b1, x_real_1, sum2_1);

                        sum3 = _mm256_fmadd_ps(b0, x_imag, sum3);
                        sum3_1 = _mm256_fmadd_ps(b0, x_imag_1, sum3_1);
                    }
                    for (; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        float a0_1 =
                            x_ptr[a_base_idx + 1 * CI * LI * N];  // these should be cache friendly
                        float a1_1 = x_ptr[a_base_idx + 1 * CI * LI * N + 1];
                        float a0_2 = x_ptr[a_base_idx + 2 * CI * LI * N];
                        float a1_2 = x_ptr[a_base_idx + 2 * CI * LI * N + 1];
                        float a0_3 = x_ptr[a_base_idx + 3 * CI * LI * N];
                        float a1_3 = x_ptr[a_base_idx + 3 * CI * LI * N + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        sum0_f += a0 * b0;
                        sum0_f_1 += a0_1 * b0;

                        sum1_f += a1 * b1;
                        sum1_f_1 += a1_1 * b1;

                        sum2_f += a0 * b1;
                        sum2_f_1 += a0_1 * b1;

                        sum3_f += a1 * b0;
                        sum3_f_1 += a1_1 * b0;
                    }
                }
                sum0 = _mm256_hadd_ps(sum0, sum0);
                sum0_1 = _mm256_hadd_ps(sum0_1, sum0_1);
                sum1 = _mm256_hadd_ps(sum1, sum1);
                sum1_1 = _mm256_hadd_ps(sum1_1, sum1_1);
                sum2 = _mm256_hadd_ps(sum2, sum2);
                sum2_1 = _mm256_hadd_ps(sum2_1, sum2_1);
                sum3 = _mm256_hadd_ps(sum3, sum3);
                sum3_1 = _mm256_hadd_ps(sum3_1, sum3_1);

                sum0_f += sum0[0] + sum0[1] + sum0[4] + sum0[5];
                sum0_f_1 += sum0_1[0] + sum0_1[1] + sum0_1[4] + sum0_1[5];

                sum1_f += sum1[0] + sum1[1] + sum1[4] + sum1[5];
                sum1_f_1 += sum1_1[0] + sum1_1[1] + sum1_1[4] + sum1_1[5];

                sum2_f += sum2[0] + sum2[1] + sum2[4] + sum2[5];
                sum2_f_1 += sum2_1[0] + sum2_1[1] + sum2_1[4] + sum2_1[5];

                sum3_f += sum3[0] + sum3[1] + sum3[4] + sum3[5];
                sum3_f_1 += sum3_1[0] + sum3_1[1] + sum3_1[4] + sum3_1[5];

                sum0_f = sum0_f + sum1_f * g1;
                sum2_f += sum3_f;

                sum0_f_1 = sum0_f_1 + sum1_f_1 * g1;
                sum2_f_1 += sum3_f_1;

                int out_base_idx = b_idx * CO * LO * N + co_idx * LO * N + lo_idx * N;
                out_ptr[out_base_idx + 0] = sum0_f + bias0;
                out_ptr[out_base_idx + 1] = sum2_f + bias1;
                out_ptr[out_base_idx + 1 * CO * LO * N] = sum0_f_1 + bias0;
                out_ptr[out_base_idx + 1 * CO * LO * N + 1] = sum2_f_1 + bias1;
            }
        }
    }
    for (; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * CO + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * CO + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                __m256 sum0 = zero;
                __m256 sum1 = zero;
                __m256 sum2 = zero;
                __m256 sum3 = zero;

                float sum0_f = 0;
                float sum1_f = 0;
                float sum2_f = 0;
                float sum3_f = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    int k_idx = k_start;
                    for (; k_idx < k_end - 7; k_idx += 8) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;

                        __m256 x0 = _mm256_loadu_ps(x_ptr + a_base_idx);  // a0r, a0i,
                        __m256 x1 = _mm256_loadu_ps(x_ptr + a_base_idx +
                                                    8);  // a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i

                        __m256 x_real_mixed = _mm256_shuffle_ps(
                            x0, x1,
                            _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                        __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                        __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                        __m256d real_pd =
                            _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd =
                            _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real = _mm256_castpd_ps(real_pd);
                        __m256 x_imag = _mm256_castpd_ps(imag_pd);

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;

                        __m256 b0 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx);
                        __m256 b1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx);
                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;
                        sum0 = _mm256_fmadd_ps(b0, x_real, sum0);
                        sum1 = _mm256_fmadd_ps(b1, x_imag, sum1);
                        sum2 = _mm256_fmadd_ps(b1, x_real, sum2);
                        sum3 = _mm256_fmadd_ps(b0, x_imag, sum3);
                    }
                    for (; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        sum0_f += a0 * b0;
                        sum1_f += a1 * b1;
                        sum2_f += a0 * b1;
                        sum3_f += a1 * b0;
                    }
                }
                sum0 = _mm256_hadd_ps(sum0, sum0);
                sum1 = _mm256_hadd_ps(sum1, sum1);
                sum2 = _mm256_hadd_ps(sum2, sum2);
                sum3 = _mm256_hadd_ps(sum3, sum3);
                sum0_f += sum0[0] + sum0[1] + sum0[4] + sum0[5];
                sum1_f += sum1[0] + sum1[1] + sum1[4] + sum1[5];
                sum2_f += sum2[0] + sum2[1] + sum2[4] + sum2[5];
                sum3_f += sum3[0] + sum3[1] + sum3[4] + sum3[5];
                sum0_f = sum0_f + sum1_f * g1;
                sum2_f += sum3_f;
                int out_base_idx = b_idx * CO * LO * N + co_idx * LO * N + lo_idx * N;
                out_ptr[out_base_idx + 0] = sum0_f + bias0;
                out_ptr[out_base_idx + 1] = sum2_f + bias1;
            }
        }
    }

#else {
    _clifford_conv_1d_forward_other_optimization(B, CI, LI, N, CO, LO, K, stride, padding, dilation,
                                                 groups, x_ptr, w_ptr, g_ptr, bias_ptr, _, out_ptr);
}
#endif
}

void _clifford_conv_1d_forward_other_vectorized_unroll_4b(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *_, float *out_ptr) {
#ifdef __x86_64__
    if (dilation != 1) {
        _clifford_conv_1d_forward_other_vectorized(B, CI, LI, N, CO, LO, K, stride, padding,
                                                   dilation, groups, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   _, out_ptr);
        return;
    }
    const float g1 = g_ptr[0];

    __m256 zero = _mm256_setzero_ps();
    int b_idx = 0;
    for (; b_idx < B - 3; b_idx += 4) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * CO + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * CO + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                __m256 sum0 = zero;
                __m256 sum1 = zero;
                __m256 sum2 = zero;
                __m256 sum3 = zero;

                __m256 sum0_1 = zero;
                __m256 sum1_1 = zero;
                __m256 sum2_1 = zero;
                __m256 sum3_1 = zero;
                __m256 sum0_2 = zero;
                __m256 sum1_2 = zero;
                __m256 sum2_2 = zero;
                __m256 sum3_2 = zero;
                __m256 sum0_3 = zero;
                __m256 sum1_3 = zero;
                __m256 sum2_3 = zero;
                __m256 sum3_3 = zero;

                float sum0_f = 0;
                float sum1_f = 0;
                float sum2_f = 0;
                float sum3_f = 0;
                float sum0_f_1 = 0;
                float sum1_f_1 = 0;
                float sum2_f_1 = 0;
                float sum3_f_1 = 0;
                float sum0_f_2 = 0;
                float sum1_f_2 = 0;
                float sum2_f_2 = 0;
                float sum3_f_2 = 0;
                float sum0_f_3 = 0;
                float sum1_f_3 = 0;
                float sum2_f_3 = 0;
                float sum3_f_3 = 0;

                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                int ci_idx = 0;
                for (; ci_idx < CI; ci_idx++) {
                    int k_idx = k_start;
                    for (; k_idx < k_end - 7; k_idx += 8) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;

                        __m256 x0 = _mm256_loadu_ps(x_ptr + a_base_idx);  // a0r, a0i,
                        __m256 x1 = _mm256_loadu_ps(x_ptr + a_base_idx +
                                                    8);  // a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i
                        __m256 x0_1 = _mm256_loadu_ps(
                            x_ptr + a_base_idx +
                            1 * CI * LI * N);  // a4r, a4i, a5r, a5i, a6r, a6i, a7r, a7i
                        __m256 x1_1 = _mm256_loadu_ps(x_ptr + a_base_idx + 1 * CI * LI * N +
                                                      8);  // a5r, a5i, a6r, a6i, a7r, a7i, a8r, a8i
                        __m256 x0_2 = _mm256_loadu_ps(
                            x_ptr + a_base_idx +
                            2 * CI * LI * N);  // a8r, a8i, a9r, a9i, a10r, a10i, a11r, a11i
                        __m256 x1_2 =
                            _mm256_loadu_ps(x_ptr + a_base_idx + 2 * CI * LI * N +
                                            8);  // a9r, a9i, a10r, a10i, a11r, a11i, a12r, a12i
                        __m256 x0_3 = _mm256_loadu_ps(
                            x_ptr + a_base_idx +
                            3 * CI * LI * N);  // a12r, a12i, a13r, a13i, a14r, a14i, a15r, a15i
                        __m256 x1_3 =
                            _mm256_loadu_ps(x_ptr + a_base_idx + 3 * CI * LI * N +
                                            8);  // a13r, a13i, a14r, a14i, a15r, a15i, a16r, a16i

                        __m256 x_real_mixed = _mm256_shuffle_ps(
                            x0, x1,
                            _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                        __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                        __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                        __m256d real_pd =
                            _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd =
                            _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real = _mm256_castpd_ps(real_pd);
                        __m256 x_imag = _mm256_castpd_ps(imag_pd);

                        __m256 x_real_mixed_1 =
                            _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(2, 0, 2, 0));
                        __m256 x_imag_mixed_1 =
                            _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd_1 = _mm256_castps_pd(x_real_mixed_1);
                        __m256d temp_im_pd_1 = _mm256_castps_pd(x_imag_mixed_1);
                        __m256d real_pd_1 =
                            _mm256_permute4x64_pd(temp_re_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd_1 =
                            _mm256_permute4x64_pd(temp_im_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real_1 = _mm256_castpd_ps(real_pd_1);
                        __m256 x_imag_1 = _mm256_castpd_ps(imag_pd_1);

                        __m256 x_real_mixed_2 =
                            _mm256_shuffle_ps(x0_2, x1_2, _MM_SHUFFLE(2, 0, 2, 0));
                        __m256 x_imag_mixed_2 =
                            _mm256_shuffle_ps(x0_2, x1_2, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd_2 = _mm256_castps_pd(x_real_mixed_2);
                        __m256d temp_im_pd_2 = _mm256_castps_pd(x_imag_mixed_2);
                        __m256d real_pd_2 =
                            _mm256_permute4x64_pd(temp_re_pd_2, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd_2 =
                            _mm256_permute4x64_pd(temp_im_pd_2, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real_2 = _mm256_castpd_ps(real_pd_2);
                        __m256 x_imag_2 = _mm256_castpd_ps(imag_pd_2);

                        __m256 x_real_mixed_3 =
                            _mm256_shuffle_ps(x0_3, x1_3, _MM_SHUFFLE(2, 0, 2, 0));
                        __m256 x_imag_mixed_3 =
                            _mm256_shuffle_ps(x0_3, x1_3, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd_3 = _mm256_castps_pd(x_real_mixed_3);
                        __m256d temp_im_pd_3 = _mm256_castps_pd(x_imag_mixed_3);
                        __m256d real_pd_3 =
                            _mm256_permute4x64_pd(temp_re_pd_3, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd_3 =
                            _mm256_permute4x64_pd(temp_im_pd_3, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real_3 = _mm256_castpd_ps(real_pd_3);
                        __m256 x_imag_3 = _mm256_castpd_ps(imag_pd_3);

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;

                        __m256 b0 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx);
                        __m256 b1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx);

                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;

                        // with x variables we should be able to issue 8 fmadds in parallel-pipeline
                        // so the ports should be always busy.
                        sum0 = _mm256_fmadd_ps(b0, x_real, sum0);
                        sum0_1 = _mm256_fmadd_ps(b0, x_real_1, sum0_1);
                        sum0_2 = _mm256_fmadd_ps(b0, x_real_2, sum0_2);
                        sum0_3 = _mm256_fmadd_ps(b0, x_real_3, sum0_3);

                        sum1 = _mm256_fmadd_ps(b1, x_imag, sum1);
                        sum1_1 = _mm256_fmadd_ps(b1, x_imag_1, sum1_1);
                        sum1_2 = _mm256_fmadd_ps(b1, x_imag_2, sum1_2);
                        sum1_3 = _mm256_fmadd_ps(b1, x_imag_3, sum1_3);

                        sum2 = _mm256_fmadd_ps(b1, x_real, sum2);
                        sum2_1 = _mm256_fmadd_ps(b1, x_real_1, sum2_1);
                        sum2_2 = _mm256_fmadd_ps(b1, x_real_2, sum2_2);
                        sum2_3 = _mm256_fmadd_ps(b1, x_real_3, sum2_3);

                        sum3 = _mm256_fmadd_ps(b0, x_imag, sum3);
                        sum3_1 = _mm256_fmadd_ps(b0, x_imag_1, sum3_1);
                        sum3_2 = _mm256_fmadd_ps(b0, x_imag_2, sum3_2);
                        sum3_3 = _mm256_fmadd_ps(b0, x_imag_3, sum3_3);
                    }
                    for (; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        float a0_1 =
                            x_ptr[a_base_idx + 1 * CI * LI * N];  // these should be cache friendly
                        float a1_1 = x_ptr[a_base_idx + 1 * CI * LI * N + 1];
                        float a0_2 = x_ptr[a_base_idx + 2 * CI * LI * N];
                        float a1_2 = x_ptr[a_base_idx + 2 * CI * LI * N + 1];
                        float a0_3 = x_ptr[a_base_idx + 3 * CI * LI * N];
                        float a1_3 = x_ptr[a_base_idx + 3 * CI * LI * N + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        sum0_f += a0 * b0;
                        sum0_f_1 += a0_1 * b0;
                        sum0_f_2 += a0_2 * b0;
                        sum0_f_3 += a0_3 * b0;

                        sum1_f += a1 * b1;
                        sum1_f_1 += a1_1 * b1;
                        sum1_f_2 += a1_2 * b1;
                        sum1_f_3 += a1_3 * b1;

                        sum2_f += a0 * b1;
                        sum2_f_1 += a0_1 * b1;
                        sum2_f_2 += a0_2 * b1;
                        sum2_f_3 += a0_3 * b1;

                        sum3_f += a1 * b0;
                        sum3_f_1 += a1_1 * b0;
                        sum3_f_2 += a1_2 * b0;
                        sum3_f_3 += a1_3 * b0;
                    }
                }
                sum0 = _mm256_hadd_ps(sum0, sum0);
                sum0_1 = _mm256_hadd_ps(sum0_1, sum0_1);
                sum0_2 = _mm256_hadd_ps(sum0_2, sum0_2);
                sum0_3 = _mm256_hadd_ps(sum0_3, sum0_3);
                sum1 = _mm256_hadd_ps(sum1, sum1);
                sum1_1 = _mm256_hadd_ps(sum1_1, sum1_1);
                sum1_2 = _mm256_hadd_ps(sum1_2, sum1_2);
                sum1_3 = _mm256_hadd_ps(sum1_3, sum1_3);
                sum2 = _mm256_hadd_ps(sum2, sum2);
                sum2_1 = _mm256_hadd_ps(sum2_1, sum2_1);
                sum2_2 = _mm256_hadd_ps(sum2_2, sum2_2);
                sum2_3 = _mm256_hadd_ps(sum2_3, sum2_3);
                sum3 = _mm256_hadd_ps(sum3, sum3);
                sum3_1 = _mm256_hadd_ps(sum3_1, sum3_1);
                sum3_2 = _mm256_hadd_ps(sum3_2, sum3_2);
                sum3_3 = _mm256_hadd_ps(sum3_3, sum3_3);

                sum0 = _mm256_hadd_ps(sum0, sum0);
                sum0_1 = _mm256_hadd_ps(sum0_1, sum0_1);
                sum0_2 = _mm256_hadd_ps(sum0_2, sum0_2);
                sum0_3 = _mm256_hadd_ps(sum0_3, sum0_3);
                sum1 = _mm256_hadd_ps(sum1, sum1);
                sum1_1 = _mm256_hadd_ps(sum1_1, sum1_1);
                sum1_2 = _mm256_hadd_ps(sum1_2, sum1_2);
                sum1_3 = _mm256_hadd_ps(sum1_3, sum1_3);
                sum2 = _mm256_hadd_ps(sum2, sum2);
                sum2_1 = _mm256_hadd_ps(sum2_1, sum2_1);
                sum2_2 = _mm256_hadd_ps(sum2_2, sum2_2);
                sum2_3 = _mm256_hadd_ps(sum2_3, sum2_3);
                sum3 = _mm256_hadd_ps(sum3, sum3);
                sum3_1 = _mm256_hadd_ps(sum3_1, sum3_1);
                sum3_2 = _mm256_hadd_ps(sum3_2, sum3_2);
                sum3_3 = _mm256_hadd_ps(sum3_3, sum3_3);

                sum0_f += sum0[0] + sum0[4];
                sum0_f_1 += sum0_1[0] + sum0_1[4];
                sum0_f_2 += sum0_2[0] + sum0_2[4];
                sum0_f_3 += sum0_3[0] + sum0_3[4];

                sum1_f += sum1[0] + sum1[4];
                sum1_f_1 += sum1_1[0] + sum1_1[4];
                sum1_f_2 += sum1_2[0] + sum1_2[4];
                sum1_f_3 += sum1_3[0] + sum1_3[4];

                sum2_f += sum2[0] + sum2[4];
                sum2_f_1 += sum2_1[0] + sum2_1[4];
                sum2_f_2 += sum2_2[0] + sum2_2[4];
                sum2_f_3 += sum2_3[0] + sum2_3[4];

                sum3_f += sum3[0] + sum3[4];
                sum3_f_1 += sum3_1[0] + sum3_1[4];
                sum3_f_2 += sum3_2[0] + sum3_2[4];
                sum3_f_3 += sum3_3[0] + sum3_3[4];

                sum0_f = sum0_f + sum1_f * g1;
                sum2_f += sum3_f;

                sum0_f_1 = sum0_f_1 + sum1_f_1 * g1;
                sum2_f_1 += sum3_f_1;

                sum0_f_2 = sum0_f_2 + sum1_f_2 * g1;
                sum2_f_2 += sum3_f_2;

                sum0_f_3 = sum0_f_3 + sum1_f_3 * g1;
                sum2_f_3 += sum3_f_3;

                int out_base_idx = b_idx * CO * LO * N + co_idx * LO * N + lo_idx * N;
                out_ptr[out_base_idx + 0] = sum0_f + bias0;
                out_ptr[out_base_idx + 1] = sum2_f + bias1;
                out_ptr[out_base_idx + 1 * CO * LO * N] = sum0_f_1 + bias0;
                out_ptr[out_base_idx + 1 * CO * LO * N + 1] = sum2_f_1 + bias1;
                out_ptr[out_base_idx + 2 * CO * LO * N] = sum0_f_2 + bias0;
                out_ptr[out_base_idx + 2 * CO * LO * N + 1] = sum2_f_2 + bias1;
                out_ptr[out_base_idx + 3 * CO * LO * N] = sum0_f_3 + bias0;
                out_ptr[out_base_idx + 3 * CO * LO * N + 1] = sum2_f_3 + bias1;
            }
        }
    }
    for (; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * CO + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * CO + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                __m256 sum0 = zero;
                __m256 sum1 = zero;
                __m256 sum2 = zero;
                __m256 sum3 = zero;

                float sum0_f = 0;
                float sum1_f = 0;
                float sum2_f = 0;
                float sum3_f = 0;
                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    int k_idx = k_start;
                    for (; k_idx < k_end - 7; k_idx += 8) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;

                        __m256 x0 = _mm256_loadu_ps(x_ptr + a_base_idx);  // a0r, a0i,
                        __m256 x1 = _mm256_loadu_ps(x_ptr + a_base_idx +
                                                    8);  // a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i

                        __m256 x_real_mixed = _mm256_shuffle_ps(
                            x0, x1,
                            _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                        __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                        __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                        __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                        __m256d real_pd =
                            _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256d imag_pd =
                            _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                        __m256 x_real = _mm256_castpd_ps(real_pd);
                        __m256 x_imag = _mm256_castpd_ps(imag_pd);

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;

                        __m256 b0 = _mm256_loadu_ps(w_ptr + 0 * K * CI * CO + b_base_idx);
                        __m256 b1 = _mm256_loadu_ps(w_ptr + 1 * K * CI * CO + b_base_idx);
                        // sum0 += a0 * b0 + g1 * a1 * b1;
                        // sum1 += a0 * b1 + a1 * b0;
                        sum0 = _mm256_fmadd_ps(b0, x_real, sum0);
                        sum1 = _mm256_fmadd_ps(b1, x_imag, sum1);
                        sum2 = _mm256_fmadd_ps(b1, x_real, sum2);
                        sum3 = _mm256_fmadd_ps(b0, x_imag, sum3);
                    }
                    for (; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1;

                        int a_base_idx = b_idx * CI * LI * N + ci_idx * LI * N + li_idx * N;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * K * CI + ci_idx * K + k_idx;
                        b0 = w_ptr[0 * K * CI * CO + b_base_idx];
                        b1 = w_ptr[1 * K * CI * CO + b_base_idx];
                        sum0_f += a0 * b0;
                        sum1_f += a1 * b1;
                        sum2_f += a0 * b1;
                        sum3_f += a1 * b0;
                    }
                }
                sum0 = _mm256_hadd_ps(sum0, sum0);
                sum1 = _mm256_hadd_ps(sum1, sum1);
                sum2 = _mm256_hadd_ps(sum2, sum2);
                sum3 = _mm256_hadd_ps(sum3, sum3);
                sum0_f += sum0[0] + sum0[1] + sum0[4] + sum0[5];
                sum1_f += sum1[0] + sum1[1] + sum1[4] + sum1[5];
                sum2_f += sum2[0] + sum2[1] + sum2[4] + sum2[5];
                sum3_f += sum3[0] + sum3[1] + sum3[4] + sum3[5];
                sum0_f = sum0_f + sum1_f * g1;
                sum2_f += sum3_f;
                int out_base_idx = b_idx * CO * LO * N + co_idx * LO * N + lo_idx * N;
                out_ptr[out_base_idx + 0] = sum0_f + bias0;
                out_ptr[out_base_idx + 1] = sum2_f + bias1;
            }
        }
    }

#else {
    _clifford_conv_1d_forward_other_optimization(B, CI, LI, N, CO, LO, K, stride, padding, dilation,
                                                 groups, x_ptr, w_ptr, g_ptr, bias_ptr, _, out_ptr);
}
#endif
}

void _clifford_conv_1d_forward_first_optimization(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *_, float *out_ptr) {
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

    const float g1 = g_ptr[0];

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

void _clifford_conv_1d_forward_unrolling_2co(const int B, const int CI, const int LI, const int N,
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

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO - 1; co_idx += 2) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];

            float bias0_1 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 1];
            float bias1_1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 1];

            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                float sum0 = 0;
                float sum1 = 0;

                float sum0_1 = 0.0f;
                float sum1_1 = 0.0f;

                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;
                        float a0, a1, b0, b1, b0_1, b1_1;

                        int a_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0 = x_ptr[a_base_idx + 0];
                        a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0 = w_ptr[0 * w_stride_n + b_base_idx];
                        b1 = w_ptr[1 * w_stride_n + b_base_idx];
                        sum0 += a0 * b0 + g1 * a1 * b1;
                        sum1 += a0 * b1 + a1 * b0;

                        int b_base_idx_1 =
                            (co_idx + 1) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_1 = w_ptr[0 * w_stride_n + b_base_idx_1];
                        b1_1 = w_ptr[1 * w_stride_n + b_base_idx_1];
                        sum0_1 += a0 * b0_1 + g1 * a1 * b1_1;
                        sum1_1 += a0 * b1_1 + a1 * b0_1;
                    }
                }
                int out_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx + 0] = sum0 + bias0;
                out_ptr[out_base_idx + 1] = sum1 + bias1;

                int out_base_idx_1 =
                    b_idx * out_stride_b + (co_idx + 1) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_1 + 0] = sum0_1 + bias0_1;
                out_ptr[out_base_idx_1 + 1] = sum1_1 + bias1_1;
            }
        }
    }

    if (CO % 2 != 0) {
        for (int b_idx = 0; b_idx < B; b_idx++) {
            int co_idx = CO - 1;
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

void _clifford_conv_1d_forward_unrolling_4co(const int B, const int CI, const int LI, const int N,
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

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO - 3; co_idx += 4) {
            // IDEA: one idea to speed up null pointer case is just to have else if and have two
            // copies of this func
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];

            float bias0_1 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 1];
            float bias1_1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 1];

            float bias0_2 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 2];
            float bias1_2 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 2];

            float bias0_3 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 3];
            float bias1_3 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 3];

            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                float sum0 = 0;
                float sum1 = 0;
                float sum0_1 = 0.0f;
                float sum1_1 = 0.0f;
                float sum0_2 = 0.0f;
                float sum1_2 = 0.0f;
                float sum0_3 = 0.0f;
                float sum1_3 = 0.0f;

                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;

                        int a_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        float a0 = x_ptr[a_base_idx + 0];
                        float a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0 = w_ptr[0 * w_stride_n + b_base_idx];
                        float b1 = w_ptr[1 * w_stride_n + b_base_idx];
                        sum0 += a0 * b0 + g1 * a1 * b1;
                        sum1 += a0 * b1 + a1 * b0;

                        int b_base_idx_1 =
                            (co_idx + 1) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_1 = w_ptr[0 * w_stride_n + b_base_idx_1];
                        float b1_1 = w_ptr[1 * w_stride_n + b_base_idx_1];
                        sum0_1 += a0 * b0_1 + g1 * a1 * b1_1;
                        sum1_1 += a0 * b1_1 + a1 * b0_1;

                        int b_base_idx_2 =
                            (co_idx + 2) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_2 = w_ptr[0 * w_stride_n + b_base_idx_2];
                        float b1_2 = w_ptr[1 * w_stride_n + b_base_idx_2];
                        sum0_2 += a0 * b0_2 + g1 * a1 * b1_2;
                        sum1_2 += a0 * b1_2 + a1 * b0_2;

                        int b_base_idx_3 =
                            (co_idx + 3) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_3 = w_ptr[0 * w_stride_n + b_base_idx_3];
                        float b1_3 = w_ptr[1 * w_stride_n + b_base_idx_3];
                        sum0_3 += a0 * b0_3 + g1 * a1 * b1_3;
                        sum1_3 += a0 * b1_3 + a1 * b0_3;
                    }
                }
                int out_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx + 0] = sum0 + bias0;
                out_ptr[out_base_idx + 1] = sum1 + bias1;

                int out_base_idx_1 =
                    b_idx * out_stride_b + (co_idx + 1) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_1 + 0] = sum0_1 + bias0_1;
                out_ptr[out_base_idx_1 + 1] = sum1_1 + bias1_1;

                int out_base_idx_2 =
                    b_idx * out_stride_b + (co_idx + 2) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_2 + 0] = sum0_2 + bias0_2;
                out_ptr[out_base_idx_2 + 1] = sum1_2 + bias1_2;

                int out_base_idx_3 =
                    b_idx * out_stride_b + (co_idx + 3) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_3 + 0] = sum0_3 + bias0_3;
                out_ptr[out_base_idx_3 + 1] = sum1_3 + bias1_3;
            }
        }
    }

    if (CO % 4 != 0) {
        for (int b_idx = 0; b_idx < B; b_idx++) {
            for (int co_idx = CO - (CO % 4); co_idx < CO; co_idx++) {
                float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
                float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];

                for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    int k_start =
                        std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                    int k_end =
                        std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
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
}

void _clifford_conv_1d_forward_unrolling_8co(const int B, const int CI, const int LI, const int N,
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

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO - 7; co_idx += 8) {
            // IDEA: one idea to speed up null pointer case is just to have else if and have two
            // copies of this func
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];

            float bias0_1 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 1];
            float bias1_1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 1];

            float bias0_2 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 2];
            float bias1_2 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 2];

            float bias0_3 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 3];
            float bias1_3 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 3];

            float bias0_4 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 4];
            float bias1_4 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 4];

            float bias0_5 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 5];
            float bias1_5 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 5];

            float bias0_6 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 6];
            float bias1_6 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 6];

            float bias0_7 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx + 7];
            float bias1_7 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx + 7];

            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                float sum0 = 0;
                float sum1 = 0;
                float sum0_1 = 0.0f;
                float sum1_1 = 0.0f;
                float sum0_2 = 0.0f;
                float sum1_2 = 0.0f;
                float sum0_3 = 0.0f;
                float sum1_3 = 0.0f;
                float sum0_4 = 0.0f;
                float sum1_4 = 0.0f;
                float sum0_5 = 0.0f;
                float sum1_5 = 0.0f;
                float sum0_6 = 0.0f;
                float sum1_6 = 0.0f;
                float sum0_7 = 0.0f;
                float sum1_7 = 0.0f;

                int k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                int k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        int li_idx = lo_idx * stride + k_idx * dilation - padding;

                        int a_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        float a0 = x_ptr[a_base_idx + 0];
                        float a1 = x_ptr[a_base_idx + 1];

                        int b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0 = w_ptr[0 * w_stride_n + b_base_idx];
                        float b1 = w_ptr[1 * w_stride_n + b_base_idx];
                        sum0 += a0 * b0 + g1 * a1 * b1;
                        sum1 += a0 * b1 + a1 * b0;

                        int b_base_idx_1 =
                            (co_idx + 1) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_1 = w_ptr[0 * w_stride_n + b_base_idx_1];
                        float b1_1 = w_ptr[1 * w_stride_n + b_base_idx_1];
                        sum0_1 += a0 * b0_1 + g1 * a1 * b1_1;
                        sum1_1 += a0 * b1_1 + a1 * b0_1;

                        int b_base_idx_2 =
                            (co_idx + 2) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_2 = w_ptr[0 * w_stride_n + b_base_idx_2];
                        float b1_2 = w_ptr[1 * w_stride_n + b_base_idx_2];
                        sum0_2 += a0 * b0_2 + g1 * a1 * b1_2;
                        sum1_2 += a0 * b1_2 + a1 * b0_2;

                        int b_base_idx_3 =
                            (co_idx + 3) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_3 = w_ptr[0 * w_stride_n + b_base_idx_3];
                        float b1_3 = w_ptr[1 * w_stride_n + b_base_idx_3];
                        sum0_3 += a0 * b0_3 + g1 * a1 * b1_3;
                        sum1_3 += a0 * b1_3 + a1 * b0_3;

                        int b_base_idx_4 =
                            (co_idx + 4) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_4 = w_ptr[0 * w_stride_n + b_base_idx_4];
                        float b1_4 = w_ptr[1 * w_stride_n + b_base_idx_4];
                        sum0_4 += a0 * b0_4 + g1 * a1 * b1_4;
                        sum1_4 += a0 * b1_4 + a1 * b0_4;

                        int b_base_idx_5 =
                            (co_idx + 5) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_5 = w_ptr[0 * w_stride_n + b_base_idx_5];
                        float b1_5 = w_ptr[1 * w_stride_n + b_base_idx_5];
                        sum0_5 += a0 * b0_5 + g1 * a1 * b1_5;
                        sum1_5 += a0 * b1_5 + a1 * b0_5;

                        int b_base_idx_6 =
                            (co_idx + 6) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_6 = w_ptr[0 * w_stride_n + b_base_idx_6];
                        float b1_6 = w_ptr[1 * w_stride_n + b_base_idx_6];
                        sum0_6 += a0 * b0_6 + g1 * a1 * b1_6;
                        sum1_6 += a0 * b1_6 + a1 * b0_6;

                        int b_base_idx_7 =
                            (co_idx + 7) * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        float b0_7 = w_ptr[0 * w_stride_n + b_base_idx_7];
                        float b1_7 = w_ptr[1 * w_stride_n + b_base_idx_7];
                        sum0_7 += a0 * b0_7 + g1 * a1 * b1_7;
                        sum1_7 += a0 * b1_7 + a1 * b0_7;
                    }
                }
                int out_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx + 0] = sum0 + bias0;
                out_ptr[out_base_idx + 1] = sum1 + bias1;

                int out_base_idx_1 =
                    b_idx * out_stride_b + (co_idx + 1) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_1 + 0] = sum0_1 + bias0_1;
                out_ptr[out_base_idx_1 + 1] = sum1_1 + bias1_1;

                int out_base_idx_2 =
                    b_idx * out_stride_b + (co_idx + 2) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_2 + 0] = sum0_2 + bias0_2;
                out_ptr[out_base_idx_2 + 1] = sum1_2 + bias1_2;

                int out_base_idx_3 =
                    b_idx * out_stride_b + (co_idx + 3) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_3 + 0] = sum0_3 + bias0_3;
                out_ptr[out_base_idx_3 + 1] = sum1_3 + bias1_3;

                int out_base_idx_4 =
                    b_idx * out_stride_b + (co_idx + 4) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_4 + 0] = sum0_4 + bias0_4;
                out_ptr[out_base_idx_4 + 1] = sum1_4 + bias1_4;

                int out_base_idx_5 =
                    b_idx * out_stride_b + (co_idx + 5) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_5 + 0] = sum0_5 + bias0_5;
                out_ptr[out_base_idx_5 + 1] = sum1_5 + bias1_5;

                int out_base_idx_6 =
                    b_idx * out_stride_b + (co_idx + 6) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_6 + 0] = sum0_6 + bias0_6;
                out_ptr[out_base_idx_6 + 1] = sum1_6 + bias1_6;

                int out_base_idx_7 =
                    b_idx * out_stride_b + (co_idx + 7) * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_base_idx_7 + 0] = sum0_7 + bias0_7;
                out_ptr[out_base_idx_7 + 1] = sum1_7 + bias1_7;
            }
        }
    }

    if (CO % 8 != 0) {
        for (int b_idx = 0; b_idx < B; b_idx++) {
            for (int co_idx = CO - (CO % 8); co_idx < CO; co_idx++) {
                float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
                float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];

                for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    int k_start =
                        std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                    int k_end =
                        std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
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
}

void _clifford_conv_1d_forward_first_optimization_mem(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *kernel_ptr,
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

    // Uncomment for free debug prints :)
    // std::cout << "B: " << B << std::endl;
    // std::cout << "CI: " << CI << std::endl;
    // std::cout << "LI: " << LI << std::endl;
    // std::cout << "N: " << N << std::endl;
    // std::cout << "CO: " << CO << std::endl;
    // std::cout << "LO: " << LO << std::endl;
    // std::cout << "K: " << K << std::endl;
    // std::cout << "stride: " << stride << std::endl;
    // std::cout << "padding: " << padding << std::endl;
    // std::cout << "dilation: " << dilation << std::endl;
    // std::cout << "groups: " << groups << std::endl;

    alignas(64) int k_start[LO];
    alignas(64) int k_end[LO];

    /**
     * @brief I tried to apply this change to the unrolled ones, but it is not significant, probably
     * you get some cache miss / register conflict later
     *
     */
    for (int lo_idx = 0; lo_idx < LO - 7; lo_idx += 8) {
        k_start[lo_idx] = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
        k_end[lo_idx] = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
        k_start[lo_idx + 1] =
            std::max(0, (padding - (lo_idx + 1) * stride + dilation - 1) / dilation);
        k_end[lo_idx + 1] =
            std::min(K, (LI + padding - (lo_idx + 1) * stride + dilation - 1) / dilation);
        k_start[lo_idx + 2] =
            std::max(0, (padding - (lo_idx + 2) * stride + dilation - 1) / dilation);
        k_end[lo_idx + 2] =
            std::min(K, (LI + padding - (lo_idx + 2) * stride + dilation - 1) / dilation);
        k_start[lo_idx + 3] =
            std::max(0, (padding - (lo_idx + 3) * stride + dilation - 1) / dilation);
        k_end[lo_idx + 3] =
            std::min(K, (LI + padding - (lo_idx + 3) * stride + dilation - 1) / dilation);
        k_start[lo_idx + 4] =
            std::max(0, (padding - (lo_idx + 4) * stride + dilation - 1) / dilation);
        k_end[lo_idx + 4] =
            std::min(K, (LI + padding - (lo_idx + 4) * stride + dilation - 1) / dilation);
        k_start[lo_idx + 5] =
            std::max(0, (padding - (lo_idx + 5) * stride + dilation - 1) / dilation);
        k_end[lo_idx + 5] =
            std::min(K, (LI + padding - (lo_idx + 5) * stride + dilation - 1) / dilation);
        k_start[lo_idx + 6] =
            std::max(0, (padding - (lo_idx + 6) * stride + dilation - 1) / dilation);
        k_end[lo_idx + 6] =
            std::min(K, (LI + padding - (lo_idx + 6) * stride + dilation - 1) / dilation);
        k_start[lo_idx + 7] =
            std::max(0, (padding - (lo_idx + 7) * stride + dilation - 1) / dilation);
        k_end[lo_idx + 7] =
            std::min(K, (LI + padding - (lo_idx + 7) * stride + dilation - 1) / dilation);
    }

    for (int lo_idx = LO - 7; lo_idx < LO; lo_idx++) {
        k_start[lo_idx] = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
        k_end[lo_idx] = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
    }

    for (int b_idx = 0; b_idx < B; b_idx++) {
        for (int co_idx = 0; co_idx < CO; co_idx++) {
            float bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            float bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (int lo_idx = 0; lo_idx < LO; lo_idx++) {
                float sum0 = 0;
                float sum1 = 0;
                // std::cout << padding - lo_idx * stride + dilation - 1 << std::endl;

                // max and min are used to move if outside the inner loops, they are computed so
                // that the values of start and end are correct.
                for (int ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start[lo_idx]; k_idx < k_end[lo_idx]; k_idx++) {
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

void _clifford_conv_1d_forward_unrolling_2b_associativity(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *kernel_ptr,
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
    int a_b0_ci0_base_idx, a_b1_ci0_base_idx;
    int b_ci0_base_idx;
    int out_b0_base_idx, out_b1_base_idx;
    float bias0;
    float bias1;
    int k_start;
    int k_end;
    float sum0_b0;
    float sum0_b1;
    float sum1_b0;
    float sum1_b1;
    float sum00_b0_ci0;
    float sum01_b0_ci0;
    float sum10_b0_ci0;
    float sum11_b0_ci0;
    float sum00_b1_ci0;
    float sum01_b1_ci0;
    float sum10_b1_ci0;
    float sum11_b1_ci0;
    float a0_b0_ci0, a0_b0_ci1, a0_b1_ci0;
    float a1_b0_ci0, a1_b0_ci1, a1_b1_ci0;
    float b0_ci0;
    float b1_ci0;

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
                    sum00_b0_ci0 = 0;
                    sum01_b0_ci0 = 0;
                    sum10_b0_ci0 = 0;
                    sum11_b0_ci0 = 0;
                    sum00_b1_ci0 = 0;
                    sum01_b1_ci0 = 0;
                    sum10_b1_ci0 = 0;
                    sum11_b1_ci0 = 0;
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

                        sum00_b0_ci0 += a0_b0_ci0 * b0_ci0;
                        sum01_b0_ci0 += a0_b0_ci0 * b1_ci0;
                        sum10_b0_ci0 += a1_b0_ci0 * b0_ci0;
                        sum11_b0_ci0 += a1_b0_ci0 * b1_ci0;

                        sum00_b1_ci0 += a0_b1_ci0 * b0_ci0;
                        sum01_b1_ci0 += a0_b1_ci0 * b1_ci0;
                        sum10_b1_ci0 += a1_b1_ci0 * b0_ci0;
                        sum11_b1_ci0 += a1_b1_ci0 * b1_ci0;
                    }
                    sum0_b0 += sum00_b0_ci0 + g1 * sum11_b0_ci0;
                    sum1_b0 += sum01_b0_ci0 + sum10_b0_ci0;
                    sum0_b1 += sum00_b1_ci0 + g1 * sum11_b1_ci0;
                    sum1_b1 += sum01_b1_ci0 + sum10_b1_ci0;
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
                    sum00_b0_ci0 = 0;
                    sum01_b0_ci0 = 0;
                    sum10_b0_ci0 = 0;
                    sum11_b0_ci0 = 0;
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum00_b0_ci0 += a0_b0_ci0 * b0_ci0;
                        sum01_b0_ci0 += a0_b0_ci0 * b1_ci0;
                        sum10_b0_ci0 += a1_b0_ci0 * b0_ci0;
                        sum11_b0_ci0 += a1_b0_ci0 * b1_ci0;
                    }
                    sum0_b0 += sum00_b0_ci0 + g1 * sum11_b0_ci0;
                    sum1_b0 += sum01_b0_ci0 + sum10_b0_ci0;
                }

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
            }
        }
    }
}

void _clifford_conv_1d_forward_unrolling_4b_associativity(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *kernel_ptr,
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
    int a_b0_ci0_base_idx, a_b1_ci0_base_idx, a_b2_ci0_base_idx, a_b3_ci0_base_idx;
    int b_ci0_base_idx;
    int out_b0_base_idx, out_b1_base_idx, out_b2_base_idx, out_b3_base_idx;
    float bias0;
    float bias1;
    int k_start;
    int k_end;
    float sum0_b0;
    float sum0_b1;
    float sum0_b2;
    float sum0_b3;
    float sum1_b0;
    float sum1_b1;
    float sum1_b2;
    float sum1_b3;
    float sum00_b0_ci0;
    float sum01_b0_ci0;
    float sum10_b0_ci0;
    float sum11_b0_ci0;
    float sum00_b1_ci0;
    float sum01_b1_ci0;
    float sum10_b1_ci0;
    float sum11_b1_ci0;
    float sum00_b2_ci0;
    float sum01_b2_ci0;
    float sum10_b2_ci0;
    float sum11_b2_ci0;
    float sum00_b3_ci0;
    float sum01_b3_ci0;
    float sum10_b3_ci0;
    float sum11_b3_ci0;
    float a0_b0_ci0, a0_b1_ci0, a0_b2_ci0, a0_b3_ci0;
    float a1_b0_ci0, a1_b1_ci0, a1_b2_ci0, a1_b3_ci0;
    float b0_ci0;
    float b1_ci0;

    b_idx = 0;
    for (; b_idx < B - 3; b_idx += 4) {
        for (co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (lo_idx = 0; lo_idx < LO; lo_idx++) {
                k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                sum00_b0_ci0 = 0;
                sum01_b0_ci0 = 0;
                sum10_b0_ci0 = 0;
                sum11_b0_ci0 = 0;
                sum00_b1_ci0 = 0;
                sum01_b1_ci0 = 0;
                sum10_b1_ci0 = 0;
                sum11_b1_ci0 = 0;
                sum00_b2_ci0 = 0;
                sum01_b2_ci0 = 0;
                sum10_b2_ci0 = 0;
                sum11_b2_ci0 = 0;
                sum00_b3_ci0 = 0;
                sum01_b3_ci0 = 0;
                sum10_b3_ci0 = 0;
                sum11_b3_ci0 = 0;
                for (ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        a_b1_ci0_base_idx = a_b0_ci0_base_idx + 1 * x_stride_b;
                        a0_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 0];
                        a1_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 1];

                        a_b2_ci0_base_idx = a_b0_ci0_base_idx + 2 * x_stride_b;
                        a0_b2_ci0 = x_ptr[a_b2_ci0_base_idx + 0];
                        a1_b2_ci0 = x_ptr[a_b2_ci0_base_idx + 1];

                        a_b3_ci0_base_idx = a_b0_ci0_base_idx + 3 * x_stride_b;
                        a0_b3_ci0 = x_ptr[a_b3_ci0_base_idx + 0];
                        a1_b3_ci0 = x_ptr[a_b3_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum00_b0_ci0 += a0_b0_ci0 * b0_ci0;
                        sum01_b0_ci0 += a0_b0_ci0 * b1_ci0;
                        sum10_b0_ci0 += a1_b0_ci0 * b0_ci0;
                        sum11_b0_ci0 += a1_b0_ci0 * b1_ci0;

                        sum00_b1_ci0 += a0_b1_ci0 * b0_ci0;
                        sum01_b1_ci0 += a0_b1_ci0 * b1_ci0;
                        sum10_b1_ci0 += a1_b1_ci0 * b0_ci0;
                        sum11_b1_ci0 += a1_b1_ci0 * b1_ci0;

                        sum00_b2_ci0 += a0_b2_ci0 * b0_ci0;
                        sum01_b2_ci0 += a0_b2_ci0 * b1_ci0;
                        sum10_b2_ci0 += a1_b2_ci0 * b0_ci0;
                        sum11_b2_ci0 += a1_b2_ci0 * b1_ci0;

                        sum00_b3_ci0 += a0_b3_ci0 * b0_ci0;
                        sum01_b3_ci0 += a0_b3_ci0 * b1_ci0;
                        sum10_b3_ci0 += a1_b3_ci0 * b0_ci0;
                        sum11_b3_ci0 += a1_b3_ci0 * b1_ci0;
                    }
                }

                sum0_b0 = sum00_b0_ci0 + g1 * sum11_b0_ci0;
                sum1_b0 = sum01_b0_ci0 + sum10_b0_ci0;
                sum0_b1 = sum00_b1_ci0 + g1 * sum11_b1_ci0;
                sum1_b1 = sum01_b1_ci0 + sum10_b1_ci0;
                sum0_b2 = sum00_b2_ci0 + g1 * sum11_b2_ci0;
                sum1_b2 = sum01_b2_ci0 + sum10_b2_ci0;
                sum0_b3 = sum00_b3_ci0 + g1 * sum11_b3_ci0;
                sum1_b3 = sum01_b3_ci0 + sum10_b3_ci0;

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;

                out_b1_base_idx = out_b0_base_idx + 1 * out_stride_b;
                out_ptr[out_b1_base_idx + 0] = sum0_b1 + bias0;
                out_ptr[out_b1_base_idx + 1] = sum1_b1 + bias1;

                out_b2_base_idx = out_b0_base_idx + 2 * out_stride_b;
                out_ptr[out_b2_base_idx + 0] = sum0_b2 + bias0;
                out_ptr[out_b2_base_idx + 1] = sum1_b2 + bias1;

                out_b3_base_idx = out_b0_base_idx + 3 * out_stride_b;
                out_ptr[out_b3_base_idx + 0] = sum0_b3 + bias0;
                out_ptr[out_b3_base_idx + 1] = sum1_b3 + bias1;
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
                sum00_b0_ci0 = 0;
                sum01_b0_ci0 = 0;
                sum10_b0_ci0 = 0;
                sum11_b0_ci0 = 0;
                for (ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum00_b0_ci0 += a0_b0_ci0 * b0_ci0;
                        sum01_b0_ci0 += a0_b0_ci0 * b1_ci0;
                        sum10_b0_ci0 += a1_b0_ci0 * b0_ci0;
                        sum11_b0_ci0 += a1_b0_ci0 * b1_ci0;
                    }
                }

                sum0_b0 = sum00_b0_ci0 + g1 * sum11_b0_ci0;
                sum1_b0 = sum01_b0_ci0 + sum10_b0_ci0;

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
void _clifford_conv_1d_forward_unrolling_4b_associativity_vector(
    const int B, const int CI, const int LI, const int N, const int CO, const int LO, const int K,
    const int stride, const int padding, const int dilation, const int groups, const float *x_ptr,
    const float *w_ptr, const float *g_ptr, const float *bias_ptr, float *kernel_ptr,
    float *out_ptr) {
#ifndef __x86_64__
    return _clifford_conv_1d_forward_unrolling_8co(B, CI, LI, N, CO, LO, K, stride, padding,
                                                   dilation, groups, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
#else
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
    int a_b0_ci0_base_idx, a_b1_ci0_base_idx, a_b2_ci0_base_idx, a_b3_ci0_base_idx;
    int b_ci0_base_idx;
    int out_b0_base_idx, out_b1_base_idx, out_b2_base_idx, out_b3_base_idx;
    float bias0;
    float bias1;
    int k_start;
    int k_end;
    float sum0_b0;
    float sum0_b1;
    float sum0_b2;
    float sum0_b3;
    float sum1_b0;
    float sum1_b1;
    float sum1_b2;
    float sum1_b3;
    float sum00_b0_ci0;
    float sum01_b0_ci0;
    float sum10_b0_ci0;
    float sum11_b0_ci0;
    float sum00_b1_ci0;
    float sum01_b1_ci0;
    float sum10_b1_ci0;
    float sum11_b1_ci0;
    float sum00_b2_ci0;
    float sum01_b2_ci0;
    float sum10_b2_ci0;
    float sum11_b2_ci0;
    float sum00_b3_ci0;
    float sum01_b3_ci0;
    float sum10_b3_ci0;
    float sum11_b3_ci0;
    float a0_b0_ci0, a0_b1_ci0, a0_b2_ci0, a0_b3_ci0;
    float a1_b0_ci0, a1_b1_ci0, a1_b2_ci0, a1_b3_ci0;
    float b0_ci0;
    float b1_ci0;

    __m256 g = _mm256_setr_ps(g1, 1, g1, 1, g1, 1, g1, 1);
    b_idx = 0;
    for (; b_idx < B - 3; b_idx += 4) {
        for (co_idx = 0; co_idx < CO; co_idx++) {
            bias0 = bias_ptr == nullptr ? 0 : bias_ptr[0 * bias_stride_n + co_idx];
            bias1 = bias_ptr == nullptr ? 0 : bias_ptr[1 * bias_stride_n + co_idx];
            for (lo_idx = 0; lo_idx < LO; lo_idx++) {
                k_start = std::max(0, (padding - lo_idx * stride + dilation - 1) / dilation);
                k_end = std::min(K, (LI + padding - lo_idx * stride + dilation - 1) / dilation);
                __m256 sum0;
                if (bias_ptr != nullptr) {
                    sum0 = _mm256_setr_ps(bias0, bias1, bias0, bias1, bias0, bias1, bias0, bias1);
                } else {
                    sum0 = _mm256_setzero_ps();
                }
                __m256 sum1 = _mm256_setzero_ps();
                for (ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        a_b1_ci0_base_idx = a_b0_ci0_base_idx + 1 * x_stride_b;
                        a0_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 0];
                        a1_b1_ci0 = x_ptr[a_b1_ci0_base_idx + 1];

                        a_b2_ci0_base_idx = a_b0_ci0_base_idx + 2 * x_stride_b;
                        a0_b2_ci0 = x_ptr[a_b2_ci0_base_idx + 0];
                        a1_b2_ci0 = x_ptr[a_b2_ci0_base_idx + 1];

                        a_b3_ci0_base_idx = a_b0_ci0_base_idx + 3 * x_stride_b;
                        a0_b3_ci0 = x_ptr[a_b3_ci0_base_idx + 0];
                        a1_b3_ci0 = x_ptr[a_b3_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];
                        __m256 a0 = _mm256_setr_ps(a0_b0_ci0, a0_b0_ci0, a0_b1_ci0, a0_b1_ci0,
                                                   a0_b2_ci0, a0_b2_ci0, a0_b3_ci0, a0_b3_ci0);
                        __m256 a1 = _mm256_setr_ps(a1_b0_ci0, a1_b0_ci0, a1_b1_ci0, a1_b1_ci0,
                                                   a1_b2_ci0, a1_b2_ci0, a1_b3_ci0, a1_b3_ci0);
                        __m256 b = _mm256_setr_ps(b0_ci0, b1_ci0, b0_ci0, b1_ci0, b0_ci0, b1_ci0,
                                                  b0_ci0, b1_ci0);
                        __m256 b_inv = _mm256_setr_ps(b1_ci0, b0_ci0, b1_ci0, b0_ci0, b1_ci0,
                                                      b0_ci0, b1_ci0, b0_ci0);

                        // sum00_b0_ci0 += a0_b0_ci0 * b0_ci0;
                        // sum01_b0_ci0 += a0_b0_ci0 * b1_ci0;
                        // sum10_b0_ci0 += a1_b0_ci0 * b0_ci0;
                        // sum11_b0_ci0 += a1_b0_ci0 * b1_ci0;

                        // sum00_b1_ci0 += a0_b1_ci0 * b0_ci0;
                        // sum01_b1_ci0 += a0_b1_ci0 * b1_ci0;
                        // sum10_b1_ci0 += a1_b1_ci0 * b0_ci0;
                        // sum11_b1_ci0 += a1_b1_ci0 * b1_ci0;

                        // sum00_b2_ci0 += a0_b2_ci0 * b0_ci0;
                        // sum01_b2_ci0 += a0_b2_ci0 * b1_ci0;
                        // sum10_b2_ci0 += a1_b2_ci0 * b0_ci0;
                        // sum11_b2_ci0 += a1_b2_ci0 * b1_ci0;

                        // sum00_b3_ci0 += a0_b3_ci0 * b0_ci0;
                        // sum01_b3_ci0 += a0_b3_ci0 * b1_ci0;
                        // sum10_b3_ci0 += a1_b3_ci0 * b0_ci0;
                        // sum11_b3_ci0 += a1_b3_ci0 * b1_ci0;
                        sum0 = _mm256_fmadd_ps(a0, b, sum0);
                        sum1 = _mm256_fmadd_ps(a1, b_inv, sum1);
                    }
                }
                // sum0_b0 = sum00_b0_ci0 + g1 * sum11_b0_ci0;
                // sum1_b0 = sum01_b0_ci0 + sum10_b0_ci0;
                // sum0_b1 = sum00_b1_ci0 + g1 * sum11_b1_ci0;
                // sum1_b1 = sum01_b1_ci0 + sum10_b1_ci0;
                // sum0_b2 = sum00_b2_ci0 + g1 * sum11_b2_ci0;
                // sum1_b2 = sum01_b2_ci0 + sum10_b2_ci0;
                // sum0_b3 = sum00_b3_ci0 + g1 * sum11_b3_ci0;
                // sum1_b3 = sum01_b3_ci0 + sum10_b3_ci0;
                __m256 sum_out = _mm256_fmadd_ps(sum1, g, sum0);
                alignas(32) float temp_array[8];  // Ensure 32-byte alignment for __m256
                _mm256_store_ps(temp_array, sum_out);

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = temp_array[0];
                out_ptr[out_b0_base_idx + 1] = temp_array[1];

                // out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                // out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;

                out_b1_base_idx = out_b0_base_idx + 1 * out_stride_b;
                out_ptr[out_b1_base_idx + 0] = temp_array[2];
                out_ptr[out_b1_base_idx + 1] = temp_array[3];
                // out_ptr[out_b1_base_idx + 0] = sum0_b1 + bias0;
                // out_ptr[out_b1_base_idx + 1] = sum1_b1 + bias1;

                out_b2_base_idx = out_b0_base_idx + 2 * out_stride_b;
                out_ptr[out_b2_base_idx + 0] = temp_array[4];
                out_ptr[out_b2_base_idx + 1] = temp_array[5];
                // out_ptr[out_b2_base_idx + 0] = sum0_b2 + bias0;
                // out_ptr[out_b2_base_idx + 1] = sum1_b2 + bias1;

                out_b3_base_idx = out_b0_base_idx + 3 * out_stride_b;
                out_ptr[out_b3_base_idx + 0] = temp_array[6];
                out_ptr[out_b3_base_idx + 1] = temp_array[7];
                // out_ptr[out_b3_base_idx + 0] = sum0_b3 + bias0;
                // out_ptr[out_b3_base_idx + 1] = sum1_b1 + bias1;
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
                sum00_b0_ci0 = 0;
                sum01_b0_ci0 = 0;
                sum10_b0_ci0 = 0;
                sum11_b0_ci0 = 0;
                for (ci_idx = 0; ci_idx < CI; ci_idx++) {
                    for (int k_idx = k_start; k_idx < k_end; k_idx++) {
                        li_idx = lo_idx * stride + k_idx * dilation - padding;

                        a_b0_ci0_base_idx =
                            b_idx * x_stride_b + ci_idx * x_stride_ci + li_idx * x_stride_li;
                        a0_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 0];
                        a1_b0_ci0 = x_ptr[a_b0_ci0_base_idx + 1];

                        b_ci0_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci + k_idx;
                        b0_ci0 = w_ptr[0 * w_stride_n + b_ci0_base_idx];
                        b1_ci0 = w_ptr[1 * w_stride_n + b_ci0_base_idx];

                        sum00_b0_ci0 += a0_b0_ci0 * b0_ci0;
                        sum01_b0_ci0 += a0_b0_ci0 * b1_ci0;
                        sum10_b0_ci0 += a1_b0_ci0 * b0_ci0;
                        sum11_b0_ci0 += a1_b0_ci0 * b1_ci0;
                    }
                }

                sum0_b0 = sum00_b0_ci0 + g1 * sum11_b0_ci0;
                sum1_b0 = sum01_b0_ci0 + sum10_b0_ci0;

                out_b0_base_idx =
                    b_idx * out_stride_b + co_idx * out_stride_co + lo_idx * out_stride_lo;
                out_ptr[out_b0_base_idx + 0] = sum0_b0 + bias0;
                out_ptr[out_b0_base_idx + 1] = sum1_b0 + bias1;
            }
        }
    }
#endif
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
    _clifford_conv_1d_forward_other_vectorized_unroll_2b(B, CI, LI, N, CO, LO, K, stride, padding,
                                                         dilation, groups, x_ptr, w_ptr, g_ptr,
                                                         bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_conv_1d_forward> map_clifford_conv_1d_forward = {
    {"baseline", _clifford_conv_1d_forward_baseline},
    {"first_optimization", _clifford_conv_1d_forward_first_optimization},
    // {"unrolling_2b", _clifford_conv_1d_forward_unrolling_2b},
    {"unrolling_2b_associativity", _clifford_conv_1d_forward_unrolling_2b_associativity},
    // {"unrolling_4b_associativity", _clifford_conv_1d_forward_unrolling_4b_associativity},
    {"unrolling_4b_associativity_vector",
     _clifford_conv_1d_forward_unrolling_4b_associativity_vector},
    // {"unrolling_2ci", _clifford_conv_1d_forward_unrolling_2ci},
    // {"unrolling_2b_2ci", _clifford_conv_1d_forward_unrolling_2b_2ci},
    // {"unrolling_2co", _clifford_conv_1d_forward_unrolling_2co},
    // {"unrolling_4co", _clifford_conv_1d_forward_unrolling_4co},
    // {"8co", _clifford_conv_1d_forward_unrolling_8co},
    {"other", _clifford_conv_1d_forward_other_optimization},
    {"other_vectorized", _clifford_conv_1d_forward_other_vectorized},
    {"other_vectorized_4ci", _clifford_conv_1d_forward_other_vectorized_unroll_4ci},
    {"other_vectorized_4b", _clifford_conv_1d_forward_other_vectorized_unroll_4b},
    {"other_vectorized_2b", _clifford_conv_1d_forward_other_vectorized_unroll_2b},
    // {"first_optimization_mem", _clifford_conv_1d_forward_first_optimization_mem}
};
