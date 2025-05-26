#include <iostream>

#include "cliffordkernels.h"
#include "cliffordlinear.h"

#ifdef __x86_64__
#include <immintrin.h>
#endif

void _clifford_linear_1d_forward_baseline(const int B, const int I, const int N /* = 2*/,
                                          const int O, const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_1d_forward_first_optimization(const int B, const int I, const int N,
                                                    const int O, const float *x_ptr,
                                                    const float *w_ptr, const float *g_ptr,
                                                    const float *bias_ptr, float *kernel_ptr,
                                                    float *out_ptr) {
    // const int N = 2; always
    float g0 = g_ptr[0];
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
}

void _clifford_linear_1d_forward_vectorized(const int B, const int I, const int N, const int O,
                                            const float *x_ptr, const float *w_ptr,
                                            const float *g_ptr, const float *bias_ptr,
                                            float *kernel_ptr, float *out_ptr) {
#ifdef __x86_64__

    // TODO: perhaps we should try to vectorize also writing to the output O
    // but not sure what can be done in parallel...

    // Vectorized version using AVX2 intrinsics
    const float g0 = g_ptr[0];
    const __m256 zero = _mm256_setzero_ps();
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < O; o++) {
            __m256 accum0 = zero;
            __m256 accum1 = zero;
            __m256 accum2 = zero;
            __m256 accum3 = zero;

            int i = 0;
            for (; i < I - 7; i += 8) {
                __m256 k0 = _mm256_loadu_ps(w_ptr + 0 * O * I + o * I + i);
                __m256 k1 = _mm256_loadu_ps(w_ptr + 1 * O * I + o * I + i);

                __m256 x0 = _mm256_loadu_ps(x_ptr + N * I * b + i * N);
                __m256 x1 = _mm256_loadu_ps(x_ptr + N * I * b + i * N + 8);

                __m256 x_real_mixed = _mm256_shuffle_ps(
                    x0, x1, _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
                                                       // x1[4], x1[6]]  // interleaved
                __m256 x_imag_mixed = _mm256_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1));
                __m256d temp_re_pd = _mm256_castps_pd(x_real_mixed);
                __m256d temp_im_pd = _mm256_castps_pd(x_imag_mixed);
                // permute4x64 is not present for floats, and casting does not generate
                // instructions.
                __m256d real_pd =
                    _mm256_permute4x64_pd(temp_re_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                __m256d imag_pd =
                    _mm256_permute4x64_pd(temp_im_pd, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                __m256 x_real = _mm256_castpd_ps(real_pd);
                __m256 x_imag = _mm256_castpd_ps(imag_pd);

                accum0 = _mm256_fmadd_ps(k0, x_real, accum0);
                accum1 = _mm256_fmadd_ps(k1, x_imag, accum1);

                accum2 = _mm256_fmadd_ps(k1, x_real, accum2);
                accum3 = _mm256_fmadd_ps(k0, x_imag, accum3);
            }

            accum0 = _mm256_hadd_ps(accum0, accum0);
            accum1 = _mm256_hadd_ps(accum1, accum1);
            accum2 = _mm256_hadd_ps(accum2, accum2);
            accum3 = _mm256_hadd_ps(accum3, accum3);
            float accum0_f = accum0[0] + accum0[1] + accum0[4] + accum0[5];
            float accum1_f = accum1[0] + accum1[1] + accum1[4] + accum1[5];
            float accum2_f = accum2[0] + accum2[1] + accum2[4] + accum2[5];
            float accum3_f = accum3[0] + accum3[1] + accum3[4] + accum3[5];

            /*
            // THIS VERSION IS LIKE 0.7x SLOWER THAN THE ABOVE ONE on ANG.
            // (the value is compared to baseline speedup.)

            accum0 = _mm256_hadd_ps(accum0, accum0);
            accum0 = _mm256_hadd_ps(accum0, accum0);
            accum1 = _mm256_hadd_ps(accum1, accum1);
            accum1 = _mm256_hadd_ps(accum1, accum1);
            accum2 = _mm256_hadd_ps(accum2, accum2);
            accum2 = _mm256_hadd_ps(accum2, accum2);
            accum3 = _mm256_hadd_ps(accum3, accum3);
            accum3 = _mm256_hadd_ps(accum3, accum3);
            float accum0_f = accum0[0] + accum0[5];
            float accum1_f = accum1[0] + accum1[5];
            float accum2_f = accum2[0] + accum2[5];
            float accum3_f = accum3[0] + accum3[5];
            */

            for (; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0_f += k0 * x0;
                accum1_f += k1 * x1;

                accum2_f += k1 * x0;
                accum3_f += k0 * x1;
            }

            float accumulator0 = accum0_f + accum1_f * g0;  // real part
            float accumulator1 = accum2_f + accum3_f;       // imaginary part

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }

            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
#else
    // Fallback to the baseline version if AVX2 is not available
    _clifford_linear_1d_forward_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
#endif
}

void _clifford_linear_1d_forward_vectorized_unroll_2b(const int B, const int I, const int N,
                                                      const int O, const float *x_ptr,
                                                      const float *w_ptr, const float *g_ptr,
                                                      const float *bias_ptr, float *kernel_ptr,
                                                      float *out_ptr) {
#ifdef __x86_64__

    // TODO: perhaps we should try to vectorize also writing to the output O
    // but not sure what can be done in parallel...

    // Vectorized version using AVX2 intrinsics
    const float g0 = g_ptr[0];
    const __m256 zero = _mm256_setzero_ps();
    int b = 0;
    for (; b < B - 1; b += 2) {
        for (int o = 0; o < O; o++) {
            __m256 accum0 = zero;
            __m256 accum1 = zero;
            __m256 accum2 = zero;
            __m256 accum3 = zero;

            __m256 accum0_1 = zero;
            __m256 accum1_1 = zero;
            __m256 accum2_1 = zero;
            __m256 accum3_1 = zero;

            int i = 0;
            for (; i < I - 7; i += 8) {
                __m256 k0 = _mm256_loadu_ps(w_ptr + 0 * O * I + o * I + i);
                __m256 k1 = _mm256_loadu_ps(w_ptr + 1 * O * I + o * I + i);

                __m256 x0 = _mm256_loadu_ps(x_ptr + N * I * b + i * N);
                __m256 x1 = _mm256_loadu_ps(x_ptr + N * I * b + i * N + 8);
                __m256 x0_1 = _mm256_loadu_ps(x_ptr + N * I * (b + 1) + i * N);
                __m256 x1_1 = _mm256_loadu_ps(x_ptr + N * I * (b + 1) + i * N + 8);

                __m256 x_real_mixed = _mm256_shuffle_ps(
                    x0, x1, _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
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

                __m256 x_real_mixed_1 = _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(2, 0, 2, 0));
                __m256 x_imag_mixed_1 = _mm256_shuffle_ps(x0_1, x1_1, _MM_SHUFFLE(3, 1, 3, 1));
                __m256d temp_re_pd_1 = _mm256_castps_pd(x_real_mixed_1);
                __m256d temp_im_pd_1 = _mm256_castps_pd(x_imag_mixed_1);
                __m256d real_pd_1 =
                    _mm256_permute4x64_pd(temp_re_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                __m256d imag_pd_1 =
                    _mm256_permute4x64_pd(temp_im_pd_1, _MM_SHUFFLE(3, 1, 2, 0));  // 0xD8
                __m256 x_real_1 = _mm256_castpd_ps(real_pd_1);
                __m256 x_imag_1 = _mm256_castpd_ps(imag_pd_1);

                accum0 = _mm256_fmadd_ps(k0, x_real, accum0);
                accum1 = _mm256_fmadd_ps(k1, x_imag, accum1);
                accum2 = _mm256_fmadd_ps(k1, x_real, accum2);
                accum3 = _mm256_fmadd_ps(k0, x_imag, accum3);

                accum0_1 = _mm256_fmadd_ps(k0, x_real_1, accum0_1);
                accum1_1 = _mm256_fmadd_ps(k1, x_imag_1, accum1_1);
                accum2_1 = _mm256_fmadd_ps(k1, x_real_1, accum2_1);
                accum3_1 = _mm256_fmadd_ps(k0, x_imag_1, accum3_1);
            }

            accum0 = _mm256_hadd_ps(accum0, accum0);
            accum1 = _mm256_hadd_ps(accum1, accum1);
            accum2 = _mm256_hadd_ps(accum2, accum2);
            accum3 = _mm256_hadd_ps(accum3, accum3);
            float accum0_f = accum0[0] + accum0[1] + accum0[4] + accum0[5];
            float accum1_f = accum1[0] + accum1[1] + accum1[4] + accum1[5];
            float accum2_f = accum2[0] + accum2[1] + accum2[4] + accum2[5];
            float accum3_f = accum3[0] + accum3[1] + accum3[4] + accum3[5];

            accum0_1 = _mm256_hadd_ps(accum0_1, accum0_1);
            accum1_1 = _mm256_hadd_ps(accum1_1, accum1_1);
            accum2_1 = _mm256_hadd_ps(accum2_1, accum2_1);
            accum3_1 = _mm256_hadd_ps(accum3_1, accum3_1);

            float accum0_f_1 = accum0_1[0] + accum0_1[1] + accum0_1[4] + accum0_1[5];
            float accum1_f_1 = accum1_1[0] + accum1_1[1] + accum1_1[4] + accum1_1[5];
            float accum2_f_1 = accum2_1[0] + accum2_1[1] + accum2_1[4] + accum2_1[5];
            float accum3_f_1 = accum3_1[0] + accum3_1[1] + accum3_1[4] + accum3_1[5];
            for (; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];
                float x0_1 = x_ptr[N * I * (b + 1) + i * N + 0];
                float x1_1 = x_ptr[N * I * (b + 1) + i * N + 1];

                accum0_f += k0 * x0;
                accum1_f += k1 * x1;

                accum2_f += k1 * x0;
                accum3_f += k0 * x1;

                accum0_f_1 += k0 * x0_1;
                accum1_f_1 += k1 * x1_1;

                accum2_f_1 += k1 * x0_1;
                accum3_f_1 += k0 * x1_1;
            }

            float accumulator0 = accum0_f + accum1_f * g0;        // real part
            float accumulator1 = accum2_f + accum3_f;             // imaginary part
            float accumulator0_1 = accum0_f_1 + accum1_f_1 * g0;  // real part
            float accumulator1_1 = accum2_f_1 + accum3_f_1;       // imaginary part

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
                accumulator0_1 += bias_ptr[0 * O + o];
                accumulator1_1 += bias_ptr[1 * O + o];
            }

            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
            out_ptr[(b + 1) * N * O + N * o + 0] = accumulator0_1;
            out_ptr[(b + 1) * N * O + N * o + 1] = accumulator1_1;
        }
    }
    for (; b < B; b++) {
        for (int o = 0; o < O; o++) {
            __m256 accum0 = zero;
            __m256 accum1 = zero;
            __m256 accum2 = zero;
            __m256 accum3 = zero;

            int i = 0;
            for (; i < I - 7; i += 8) {
                __m256 k0 = _mm256_loadu_ps(w_ptr + 0 * O * I + o * I + i);
                __m256 k1 = _mm256_loadu_ps(w_ptr + 1 * O * I + o * I + i);

                __m256 x0 = _mm256_loadu_ps(x_ptr + N * I * b + i * N);
                __m256 x1 = _mm256_loadu_ps(x_ptr + N * I * b + i * N + 8);

                __m256 x_real_mixed = _mm256_shuffle_ps(
                    x0, x1, _MM_SHUFFLE(2, 0, 2, 0));  // [x0[0], x0[2], x1[0], x1[2], x0[4], x0[6],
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

                accum0 = _mm256_fmadd_ps(k0, x_real, accum0);
                accum1 = _mm256_fmadd_ps(k1, x_imag, accum1);

                accum2 = _mm256_fmadd_ps(k1, x_real, accum2);
                accum3 = _mm256_fmadd_ps(k0, x_imag, accum3);
            }

            float accum0_f = accum0[0] + accum0[1] + accum0[2] + accum0[3] + accum0[4] + accum0[5] +
                             accum0[6] + accum0[7];
            float accum1_f = accum1[0] + accum1[1] + accum1[2] + accum1[3] + accum1[4] + accum1[5] +
                             accum1[6] + accum1[7];
            float accum2_f = accum2[0] + accum2[1] + accum2[2] + accum2[3] + accum2[4] + accum2[5] +
                             accum2[6] + accum2[7];
            float accum3_f = accum3[0] + accum3[1] + accum3[2] + accum3[3] + accum3[4] + accum3[5] +
                             accum3[6] + accum3[7];

            for (; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0_f += k0 * x0;
                accum1_f += k1 * x1;

                accum2_f += k1 * x0;
                accum3_f += k0 * x1;
            }

            float accumulator0 = accum0_f + accum1_f * g0;  // real part
            float accumulator1 = accum2_f + accum3_f;       // imaginary part

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }

            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
#else
    // Fallback to the baseline version if AVX2 is not available
    _clifford_linear_1d_forward_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
#endif
}

void _clifford_linear_1d_forward_vectorized_load(const int B, const int I, const int N, const int O,
                                                 const float *x_ptr, const float *w_ptr,
                                                 const float *g_ptr, const float *bias_ptr,
                                                 float *kernel_ptr, float *out_ptr) {
#ifdef __x86_64__

    // TODO: perhaps we should try to vectorize also writing to the output O
    // but not sure what can be done in parallel...

    // Vectorized version using AVX2 intrinsics
    const float g0 = g_ptr[0];
    const __m256 zero = _mm256_setzero_ps();
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < O; o++) {
            __m256 accum0 = zero;
            __m256 accum1 = zero;
            __m256 accum2 = zero;
            __m256 accum3 = zero;

            int i = 0;
            const float *x = x_ptr + N * I * b;
            for (; i < I - 7; i += 8) {
                __m256 k0 = _mm256_loadu_ps(w_ptr + 0 * O * I + o * I + i);
                __m256 k1 = _mm256_loadu_ps(w_ptr + 1 * O * I + o * I + i);

                __m256 x0 = _mm256_loadu_ps(x_ptr + N * I * b + i * N);
                __m256 x1 = _mm256_loadu_ps(x_ptr + N * I * b + i * N + 8);

                __m256 x_real = _mm256_set_ps(x[14], x[12], x[10], x[8], x[6], x[4], x[2], x[0]);
                __m256 x_imag = _mm256_set_ps(x[15], x[13], x[11], x[9], x[7], x[5], x[3], x[1]);

                accum0 = _mm256_fmadd_ps(k0, x_real, accum0);
                accum1 = _mm256_fmadd_ps(k1, x_imag, accum1);

                accum2 = _mm256_fmadd_ps(k1, x_real, accum2);
                accum3 = _mm256_fmadd_ps(k0, x_imag, accum3);
            }

            float accum0_f = accum0[0] + accum0[1] + accum0[2] + accum0[3] + accum0[4] + accum0[5] +
                             accum0[6] + accum0[7];
            float accum1_f = accum1[0] + accum1[1] + accum1[2] + accum1[3] + accum1[4] + accum1[5] +
                             accum1[6] + accum1[7];
            float accum2_f = accum2[0] + accum2[1] + accum2[2] + accum2[3] + accum2[4] + accum2[5] +
                             accum2[6] + accum2[7];
            float accum3_f = accum3[0] + accum3[1] + accum3[2] + accum3[3] + accum3[4] + accum3[5] +
                             accum3[6] + accum3[7];

            for (; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0_f += k0 * x0;
                accum1_f += k1 * x1;

                accum2_f += k1 * x0;
                accum3_f += k0 * x1;
            }

            float accumulator0 = accum0_f + accum1_f * g0;  // real part
            float accumulator1 = accum2_f + accum3_f;       // imaginary part

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }

            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
#else
    // Fallback to the baseline version if AVX2 is not available
    _clifford_linear_1d_forward_first_optimization(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                   kernel_ptr, out_ptr);
#endif
}

void _clifford_linear_1d_forward_unroll_o(const int B, const int I, const int N, const int O,
                                          const float *x_ptr, const float *w_ptr,
                                          const float *g_ptr, const float *bias_ptr,
                                          float *kernel_ptr, float *out_ptr) {
    // Usual dimensions
    // b is variable from 16 to 256 big num...
    // const int N = 2; always
    // const int O = 100; or big num often
    // const int I = 100; or big num often
    // w_ptr with current 23/May dimensions has 80kb of size, stays in L2, not in L1 on its whole.

    const float g0 = g_ptr[0];
    for (int b = 0; b < B; b++) {
        int o = 0;
        for (; o < O; o += 2) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            float accum0_1 = 0.0f;
            float accum1_1 = 0.0f;
            float accum2_1 = 0.0f;
            float accum3_1 = 0.0f;

            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float k0_1 = w_ptr[0 * O * I + (o + 1) * I + i];
                float k1_1 = w_ptr[1 * O * I + (o + 1) * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;

                accum0_1 += k0_1 * x0;
                accum1_1 += k1_1 * x1;

                accum2_1 += k1_1 * x0;
                accum3_1 += k0_1 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;  // real part
            float accumulator1 = accum2 + accum3;       // imaginary part

            float accumulator0_1 = accum0_1 + accum1_1 * g0;  // real part
            float accumulator1_1 = accum2_1 + accum3_1;       // imaginary part

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];

                accumulator0_1 += bias_ptr[0 * O + (o + 1)];
                accumulator1_1 += bias_ptr[1 * O + (o + 1)];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;

            out_ptr[b * N * O + N * (o + 1) + 0] = accumulator0_1;
            out_ptr[b * N * O + N * (o + 1) + 1] = accumulator1_1;
        }

        for (; b < B; b++) {
            for (int o = 0; o < O; o++) {
                float accum0 = 0.0f;
                float accum1 = 0.0f;
                float accum2 = 0.0f;
                float accum3 = 0.0f;
                for (int i = 0; i < I; i++) {
                    float k0 = w_ptr[0 * O * I + o * I + i];
                    float k1 = w_ptr[1 * O * I + o * I + i];

                    float x0 = x_ptr[N * I * b + i * N + 0];
                    float x1 = x_ptr[N * I * b + i * N + 1];

                    accum0 += k0 * x0;
                    accum1 += k1 * x1;

                    accum2 += k1 * x0;
                    accum3 += k0 * x1;
                }
                float accumulator0 = accum0 + accum1 * g0;
                float accumulator1 = accum2 + accum3;

                if (bias_ptr != nullptr) {
                    accumulator0 += bias_ptr[0 * O + o];
                    accumulator1 += bias_ptr[1 * O + o];
                }
                out_ptr[b * N * O + N * o + 0] = accumulator0;
                out_ptr[b * N * O + N * o + 1] = accumulator1;
            }
        }
    }
}

void _clifford_linear_1d_forward_unroll_o2_i2(const int B, const int I, const int N, const int O,
                                              const float *x_ptr, const float *w_ptr,
                                              const float *g_ptr, const float *bias_ptr,
                                              float *kernel_ptr, float *out_ptr) {
    // Usual dimensions
    // b is variable from 16 to 256 big num...
    // const int N = 2; always
    // const int O = 100; or big num often
    // const int I = 100; or big num often
    // w_ptr with current 23/May dimensions has 80kb of size, stays in L2, not in L1 on its whole.

    const float g0 = g_ptr[0];
    for (int b = 0; b < B; b++) {
        int o = 0;
        for (; o < O; o += 2) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            float accum0_1 = 0.0f;
            float accum1_1 = 0.0f;
            float accum2_1 = 0.0f;
            float accum3_1 = 0.0f;

            int i = 0;
            for (; i < I; i += 2) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float k0_1 = w_ptr[0 * O * I + (o + 1) * I + i];
                float k1_1 = w_ptr[1 * O * I + (o + 1) * I + i];

                float k0_2 = w_ptr[0 * O * I + o * I + i + 1];
                float k1_2 = w_ptr[1 * O * I + o * I + i + 1];
                float k0_1_2 = w_ptr[0 * O * I + (o + 1) * I + i + 1];
                float k1_1_2 = w_ptr[1 * O * I + (o + 1) * I + i + 1];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];
                float x0_1 = x_ptr[N * I * b + (i + 1) * N + 0];
                float x1_1 = x_ptr[N * I * b + (i + 1) * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;
                accum2 += k1 * x0;
                accum3 += k0 * x1;
                accum0_1 += k0_1 * x0;
                accum1_1 += k1_1 * x1;
                accum2_1 += k1_1 * x0;
                accum3_1 += k0_1 * x1;

                accum0 += k0_2 * x0_1;
                accum1 += k1_2 * x1_1;
                accum2 += k1_2 * x0_1;
                accum3 += k0_2 * x1_1;
                accum0_1 += k0_1_2 * x0_1;
                accum1_1 += k1_1_2 * x1_1;
                accum2_1 += k1_1_2 * x0_1;
                accum3_1 += k0_1_2 * x1_1;
            }
            for (; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float k0_1 = w_ptr[0 * O * I + (o + 1) * I + i];
                float k1_1 = w_ptr[1 * O * I + (o + 1) * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;
                accum2 += k1 * x0;
                accum3 += k0 * x1;

                accum0_1 += k0_1 * x0;
                accum1_1 += k1_1 * x1;
                accum2_1 += k1_1 * x0;
                accum3_1 += k0_1 * x1;
            }

            float accumulator0 = accum0 + accum1 * g0;  // real part
            float accumulator1 = accum2 + accum3;       // imaginary part

            float accumulator0_1 = accum0_1 + accum1_1 * g0;  // real part
            float accumulator1_1 = accum2_1 + accum3_1;       // imaginary part

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];

                accumulator0_1 += bias_ptr[0 * O + (o + 1)];
                accumulator1_1 += bias_ptr[1 * O + (o + 1)];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;

            out_ptr[b * N * O + N * (o + 1) + 0] = accumulator0_1;
            out_ptr[b * N * O + N * (o + 1) + 1] = accumulator1_1;
        }
    }
}

void _clifford_linear_1d_forward_unrolling_2b(const int B, const int I, const int N, const int O,
                                              const float *x_ptr, const float *w_ptr,
                                              const float *g_ptr, const float *bias_ptr,
                                              float *kernel_ptr, float *out_ptr) {
    // const int N = 2; always
    float g0 = g_ptr[0];
    int b = 0;
    for (; b < B - 1; b += 2) {
        for (int o = 0; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            float accum4 = 0.0f;
            float accum5 = 0.0f;
            float accum6 = 0.0f;
            float accum7 = 0.0f;
            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                float x01 = x_ptr[N * I * (b + 1) + i * N + 0];
                float x11 = x_ptr[N * I * (b + 1) + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum4 += k0 * x01;
                accum5 += k1 * x11;

                accum2 += k1 * x0;
                accum3 += k0 * x1;

                accum6 += k1 * x01;
                accum7 += k0 * x11;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;
            float accumulator2 = accum4 + accum5 * g0;
            float accumulator3 = accum6 + accum7;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
                accumulator2 += bias_ptr[0 * O + o];
                accumulator3 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
            out_ptr[(b + 1) * N * O + N * o + 0] = accumulator2;
            out_ptr[(b + 1) * N * O + N * o + 1] = accumulator3;
        }
    }
    for (; b < B; b++) {
        for (int o = 0; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;
            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
}

void _clifford_linear_1d_forward_unroll_o4_i2(const int B, const int I, const int N, const int O,
                                              const float *x_ptr, const float *w_ptr,
                                              const float *g_ptr, const float *bias_ptr,
                                              float *kernel_ptr, float *out_ptr) {
    // Usual dimensions
    // Compared to o, this version is very bad, probably because the access to the w, makes  miss
    // every single time.
    const float g0 = g_ptr[0];
    for (int b = 0; b < B; b++) {
        int o = 0;
        for (; o < O - 3; o += 4) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            float accum0_1 = 0.0f;
            float accum1_1 = 0.0f;
            float accum2_1 = 0.0f;
            float accum3_1 = 0.0f;

            float accum0_2 = 0.0f;
            float accum1_2 = 0.0f;
            float accum2_2 = 0.0f;
            float accum3_2 = 0.0f;
            float accum0_3 = 0.0f;
            float accum1_3 = 0.0f;
            float accum2_3 = 0.0f;
            float accum3_3 = 0.0f;

            for (int i = 0; i < I; i += 2) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float k0_1 = w_ptr[0 * O * I + (o + 1) * I + i];
                float k1_1 = w_ptr[1 * O * I + (o + 1) * I + i];
                float k0_2 = w_ptr[0 * O * I + (o + 2) * I + i];
                float k1_2 = w_ptr[1 * O * I + (o + 2) * I + i];
                float k0_3 = w_ptr[0 * O * I + (o + 3) * I + i];
                float k1_3 = w_ptr[1 * O * I + (o + 3) * I + i];

                float k0_0_1 = w_ptr[0 * O * I + o * I + (i + 1)];
                float k1_0_1 = w_ptr[1 * O * I + o * I + (i + 1)];
                float k0_1_1 = w_ptr[0 * O * I + (o + 1) * I + (i + 1)];
                float k1_1_1 = w_ptr[1 * O * I + (o + 1) * I + (i + 1)];
                float k0_2_1 = w_ptr[0 * O * I + (o + 2) * I + (i + 1)];
                float k1_2_1 = w_ptr[1 * O * I + (o + 2) * I + (i + 1)];
                float k0_3_1 = w_ptr[0 * O * I + (o + 3) * I + (i + 1)];
                float k1_3_1 = w_ptr[1 * O * I + (o + 3) * I + (i + 1)];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];
                float x0_1 = x_ptr[N * I * b + (i + 1) * N + 0];
                float x1_1 = x_ptr[N * I * b + (i + 1) * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;
                accum2 += k1 * x0;
                accum3 += k0 * x1;
                accum0_1 += k0_1 * x0;
                accum1_1 += k1_1 * x1;
                accum2_1 += k1_1 * x0;
                accum3_1 += k0_1 * x1;
                accum0_2 += k0_2 * x0;
                accum1_2 += k1_2 * x1;
                accum2_2 += k1_2 * x0;
                accum3_2 += k0_2 * x1;
                accum0_3 += k0_3 * x0;
                accum1_3 += k1_3 * x1;
                accum2_3 += k1_3 * x0;
                accum3_3 += k0_3 * x1;

                accum0 += k0_0_1 * x0_1;
                accum1 += k1_0_1 * x1_1;
                accum2 += k1_0_1 * x0_1;
                accum3 += k0_0_1 * x1_1;
                accum0_1 += k0_1_1 * x0_1;
                accum1_1 += k1_1_1 * x1_1;
                accum2_1 += k1_1_1 * x0_1;
                accum3_1 += k0_1_1 * x1_1;
                accum0_2 += k0_2_1 * x0_1;
                accum1_2 += k1_2_1 * x1_1;
                accum2_2 += k1_2_1 * x0_1;
                accum3_2 += k0_2_1 * x1_1;
                accum0_3 += k0_3_1 * x0_1;
                accum1_3 += k1_3_1 * x1_1;
                accum2_3 += k1_3_1 * x0_1;
                accum3_3 += k0_3_1 * x1_1;
            }  // TODO: to make it fully correct you should also add the rest I value.
            float accumulator0 = accum0 + accum1 * g0;  // real part
            float accumulator1 = accum2 + accum3;       // imaginary part

            float accumulator0_1 = accum0_1 + accum1_1 * g0;  // real part
            float accumulator1_1 = accum2_1 + accum3_1;       // imaginary part
            float accumulator0_2 = accum0_2 + accum1_2 * g0;  // real part
            float accumulator1_2 = accum2_2 + accum3_2;       // imaginary part
            float accumulator0_3 = accum0_3 + accum1_3 * g0;  // real part
            float accumulator1_3 = accum2_3 + accum3_3;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];

                accumulator0_1 += bias_ptr[0 * O + (o + 1)];
                accumulator1_1 += bias_ptr[1 * O + (o + 1)];
                accumulator0_2 += bias_ptr[0 * O + (o + 2)];
                accumulator1_2 += bias_ptr[1 * O + (o + 2)];
                accumulator0_3 += bias_ptr[0 * O + (o + 3)];
                accumulator1_3 += bias_ptr[1 * O + (o + 3)];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;

            // since N = 2 this writing is memory friendly
            out_ptr[b * N * O + N * (o + 1) + 0] = accumulator0_1;
            out_ptr[b * N * O + N * (o + 1) + 1] = accumulator1_1;
            out_ptr[b * N * O + N * (o + 2) + 0] = accumulator0_2;
            out_ptr[b * N * O + N * (o + 2) + 1] = accumulator1_2;
            out_ptr[b * N * O + N * (o + 3) + 0] = accumulator0_3;
            out_ptr[b * N * O + N * (o + 3) + 1] = accumulator1_3;
        }

        for (; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
}

void _clifford_linear_1d_forward_unroll_o8(const int B, const int I, const int N, const int O,
                                           const float *x_ptr, const float *w_ptr,
                                           const float *g_ptr, const float *bias_ptr,
                                           float *kernel_ptr, float *out_ptr) {
    // Usual dimensions
    // Compared to o, this version is very bad, probably because the access to the w, makes  miss
    // every single time.
    const float g0 = g_ptr[0];
    for (int b = 0; b < B; b++) {
        int o = 0;
        for (; o < O - 7; o += 8) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            float accum0_1 = 0.0f;
            float accum1_1 = 0.0f;
            float accum2_1 = 0.0f;
            float accum3_1 = 0.0f;

            float accum0_2 = 0.0f;
            float accum1_2 = 0.0f;
            float accum2_2 = 0.0f;
            float accum3_2 = 0.0f;
            float accum0_3 = 0.0f;
            float accum1_3 = 0.0f;
            float accum2_3 = 0.0f;
            float accum3_3 = 0.0f;
            float accum0_4 = 0.0f;
            float accum1_4 = 0.0f;
            float accum2_4 = 0.0f;
            float accum3_4 = 0.0f;
            float accum0_5 = 0.0f;
            float accum1_5 = 0.0f;
            float accum2_5 = 0.0f;
            float accum3_5 = 0.0f;
            float accum0_6 = 0.0f;
            float accum1_6 = 0.0f;
            float accum2_6 = 0.0f;
            float accum3_6 = 0.0f;
            float accum0_7 = 0.0f;
            float accum1_7 = 0.0f;
            float accum2_7 = 0.0f;
            float accum3_7 = 0.0f;

            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float k0_1 = w_ptr[0 * O * I + (o + 1) * I + i];
                float k1_1 = w_ptr[1 * O * I + (o + 1) * I + i];
                float k0_2 = w_ptr[0 * O * I + (o + 2) * I + i];
                float k1_2 = w_ptr[1 * O * I + (o + 2) * I + i];
                float k0_3 = w_ptr[0 * O * I + (o + 3) * I + i];
                float k1_3 = w_ptr[1 * O * I + (o + 3) * I + i];
                float k0_4 = w_ptr[0 * O * I + (o + 4) * I + i];
                float k1_4 = w_ptr[1 * O * I + (o + 4) * I + i];
                float k0_5 = w_ptr[0 * O * I + (o + 5) * I + i];
                float k1_5 = w_ptr[1 * O * I + (o + 5) * I + i];
                float k0_6 = w_ptr[0 * O * I + (o + 6) * I + i];
                float k1_6 = w_ptr[1 * O * I + (o + 6) * I + i];
                float k0_7 = w_ptr[0 * O * I + (o + 7) * I + i];
                float k1_7 = w_ptr[1 * O * I + (o + 7) * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;

                accum0_1 += k0_1 * x0;
                accum1_1 += k1_1 * x1;
                accum2_1 += k1_1 * x0;
                accum3_1 += k0_1 * x1;
                accum0_2 += k0_2 * x0;
                accum1_2 += k1_2 * x1;
                accum2_2 += k1_2 * x0;
                accum3_2 += k0_2 * x1;
                accum0_3 += k0_3 * x0;
                accum1_3 += k1_3 * x1;
                accum2_3 += k1_3 * x0;
                accum3_3 += k0_3 * x1;
                accum0_4 += k0_4 * x0;
                accum1_4 += k1_4 * x1;
                accum2_4 += k1_4 * x0;
                accum3_4 += k0_4 * x1;
                accum0_5 += k0_5 * x0;
                accum1_5 += k1_5 * x1;
                accum2_5 += k1_5 * x0;
                accum3_5 += k0_5 * x1;
                accum0_6 += k0_6 * x0;
                accum1_6 += k1_6 * x1;
                accum2_6 += k1_6 * x0;
                accum3_6 += k0_6 * x1;
                accum0_7 += k0_7 * x0;
                accum1_7 += k1_7 * x1;
                accum2_7 += k1_7 * x0;
                accum3_7 += k0_7 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;  // real part
            float accumulator1 = accum2 + accum3;       // imaginary part

            float accumulator0_1 = accum0_1 + accum1_1 * g0;  // real part
            float accumulator1_1 = accum2_1 + accum3_1;       // imaginary part
            float accumulator0_2 = accum0_2 + accum1_2 * g0;  // real part
            float accumulator1_2 = accum2_2 + accum3_2;       // imaginary part
            float accumulator0_3 = accum0_3 + accum1_3 * g0;  // real part
            float accumulator1_3 = accum2_3 + accum3_3;       // imaginary part
            float accumulator0_4 = accum0_4 + accum1_4 * g0;  // real part
            float accumulator1_4 = accum2_4 + accum3_4;       // imaginary part
            float accumulator0_5 = accum0_5 + accum1_5 * g0;  // real part
            float accumulator1_5 = accum2_5 + accum3_5;       // imaginary part
            float accumulator0_6 = accum0_6 + accum1_6 * g0;  // real part
            float accumulator1_6 = accum2_6 + accum3_6;       // imaginary part
            float accumulator0_7 = accum0_7 + accum1_7 * g0;  // real part
            float accumulator1_7 = accum2_7 + accum3_7;       // imaginary part

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];

                accumulator0_1 += bias_ptr[0 * O + (o + 1)];
                accumulator1_1 += bias_ptr[1 * O + (o + 1)];
                accumulator0_2 += bias_ptr[0 * O + (o + 2)];
                accumulator1_2 += bias_ptr[1 * O + (o + 2)];
                accumulator0_3 += bias_ptr[0 * O + (o + 3)];
                accumulator1_3 += bias_ptr[1 * O + (o + 3)];
                accumulator0_4 += bias_ptr[0 * O + (o + 4)];
                accumulator1_4 += bias_ptr[1 * O + (o + 4)];
                accumulator0_5 += bias_ptr[0 * O + (o + 5)];
                accumulator1_5 += bias_ptr[1 * O + (o + 5)];
                accumulator0_6 += bias_ptr[0 * O + (o + 6)];
                accumulator1_6 += bias_ptr[1 * O + (o + 6)];
                accumulator0_7 += bias_ptr[0 * O + (o + 7)];
                accumulator1_7 += bias_ptr[1 * O + (o + 7)];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;

            // since N = 2 this writing is memory friendly
            out_ptr[b * N * O + N * (o + 1) + 0] = accumulator0_1;
            out_ptr[b * N * O + N * (o + 1) + 1] = accumulator1_1;
            out_ptr[b * N * O + N * (o + 2) + 0] = accumulator0_2;
            out_ptr[b * N * O + N * (o + 2) + 1] = accumulator1_2;
            out_ptr[b * N * O + N * (o + 3) + 0] = accumulator0_3;
            out_ptr[b * N * O + N * (o + 3) + 1] = accumulator1_3;
            out_ptr[b * N * O + N * (o + 4) + 0] = accumulator0_4;
            out_ptr[b * N * O + N * (o + 4) + 1] = accumulator1_4;
            out_ptr[b * N * O + N * (o + 5) + 0] = accumulator0_5;
            out_ptr[b * N * O + N * (o + 5) + 1] = accumulator1_5;
            out_ptr[b * N * O + N * (o + 6) + 0] = accumulator0_6;
            out_ptr[b * N * O + N * (o + 6) + 1] = accumulator1_6;
            out_ptr[b * N * O + N * (o + 7) + 0] = accumulator0_7;
            out_ptr[b * N * O + N * (o + 7) + 1] = accumulator1_7;
        }

        for (; o < O; o++) {
            float accum0 = 0.0f;
            float accum1 = 0.0f;
            float accum2 = 0.0f;
            float accum3 = 0.0f;

            for (int i = 0; i < I; i++) {
                float k0 = w_ptr[0 * O * I + o * I + i];
                float k1 = w_ptr[1 * O * I + o * I + i];

                float x0 = x_ptr[N * I * b + i * N + 0];
                float x1 = x_ptr[N * I * b + i * N + 1];

                accum0 += k0 * x0;
                accum1 += k1 * x1;

                accum2 += k1 * x0;
                accum3 += k0 * x1;
            }
            float accumulator0 = accum0 + accum1 * g0;
            float accumulator1 = accum2 + accum3;

            if (bias_ptr != nullptr) {
                accumulator0 += bias_ptr[0 * O + o];
                accumulator1 += bias_ptr[1 * O + o];
            }
            out_ptr[b * N * O + N * o + 0] = accumulator0;
            out_ptr[b * N * O + N * o + 1] = accumulator1;
        }
    }
}

void _clifford_linear_1d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_1d_forward_vectorized_unroll_2b(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr,
                                                     kernel_ptr, out_ptr);
}

std::map<std::string, f_linear> map_clifford_linear_1d_forward = {
    {"baseline", _clifford_linear_1d_forward_baseline},
    {"first_optimization", _clifford_linear_1d_forward_first_optimization},
    {"unrolling_2b", _clifford_linear_1d_forward_unrolling_2b},
    // {"unroll_o", _clifford_linear_1d_forward_unroll_o},
    // {"unroll_o2_i2", _clifford_linear_1d_forward_unroll_o2_i2},
    // {"unroll_o8", _clifford_linear_1d_forward_unroll_o8},
    // {"unroll_o4_i2", _clifford_linear_1d_forward_unroll_o4_i2},
    {"first_vectorization", _clifford_linear_1d_forward_vectorized},
    {"vectorized_unroll_2b", _clifford_linear_1d_forward_vectorized_unroll_2b},
    {"vectorized_load",
     _clifford_linear_1d_forward_vectorized_load},  // this load is like 3x (to baseline e.g. 21x
                                                    // instead of 24x) slower to first vec on ANG
                                                    // pc.
};
