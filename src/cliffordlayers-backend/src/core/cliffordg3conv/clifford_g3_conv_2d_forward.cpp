#include <algorithm>

#include "cliffordg3conv.h"
#include "cliffordkernels.h"

#ifdef __x86_64__
#include "immintrin.h"
#endif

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

void _clifford_g3_conv_2d_forward_2b(const int B, const int CI, const int LI1, const int LI2,
                                     const int N, const int CO, const int LO1, const int LO2,
                                     const int K1, const int K2, const int stride1,
                                     const int stride2, const int padding1, const int padding2,
                                     const int dilation1, const int dilation2, const int groups,
                                     const float *x_ptr, const float *w_ptr, const float *bias_ptr,
                                     float *kernel_ptr, float *out_ptr) {
    int I = CO * CI * K1 * K2;
    const float *w0 = w_ptr + 0 * I;
    const float *w1 = w_ptr + 1 * I;
    const float *w2 = w_ptr + 2 * I;
    const float *w3 = w_ptr + 3 * I;
    const float *w4 = w_ptr + 4 * I;

    const int K12 = K1 * K2;
    const int LI12N = LI1 * LI2 * N;
    const int LO12N = LO1 * LO2 * N;
    int b = 0;
    for (; b + 1 < B; b += 2) {
        for (int co = 0; co < CO; co++) {
            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum0_0 = 0;
                    float sum0_1 = 0;
                    float sum0_2 = 0;
                    float sum1_0 = 0;
                    float sum1_1 = 0;
                    float sum1_2 = 0;
                    for (int ci = 0; ci < CI; ci++) {
                        // calculate bounds on k1
                        int base1 = lo1 * stride1 - padding1;
                        int k1_min = std::max(0, (-base1 + dilation1 - 1) / dilation1);
                        int k1_max = std::min(K1 - 1, (LI1 - base1 - 1) / dilation1);
                        for (int k1 = k1_min; k1 <= k1_max; ++k1) {
                            int li1 = base1 + k1 * dilation1;

                            // calculate bounts on k2
                            int base2 = lo2 * stride2 - padding2;
                            int k2_min = std::max(0, (-base2 + dilation2 - 1) / dilation2);
                            int k2_max = std::min(K2 - 1, (LI2 - 1 - base2) / dilation2);
                            for (int k2 = k2_min; k2 <= k2_max; ++k2) {
                                int li2 = base2 + k2 * dilation2;

                                // compute "kernel" values
                                int read_w_idx = (co * CI + ci) * K12 + k1 * K2 + k2;
                                float w0_val = w0[read_w_idx];
                                float w1_val = w1[read_w_idx];
                                float w2_val = w2[read_w_idx];
                                float w3_val = w3[read_w_idx];
                                float w4_val = w4[read_w_idx];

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

                                float k00 = (half_norm - s3 - s4) * w4factor;
                                float k11 = (half_norm - s2 - s4) * w4factor;
                                float k22 = (half_norm - s2 - s3) * w4factor;

                                float k01 = (rot23 - rot14) * w4factor;
                                float k10 = (rot23 + rot14) * w4factor;

                                float k12 = (rot34 - rot12) * w4factor;
                                float k21 = (rot34 + rot12) * w4factor;

                                float k02 = (rot24 + rot13) * w4factor;
                                float k20 = (rot24 - rot13) * w4factor;

                                // compute convolution values
                                int read_x_idx =
                                    b * CI * LI12N + ci * LI12N + li1 * LI2 * N + li2 * N;
                                float x0_0 = x_ptr[read_x_idx + 0];
                                float x0_1 = x_ptr[read_x_idx + 1];
                                float x0_2 = x_ptr[read_x_idx + 2];
                                float x1_0 = x_ptr[read_x_idx + 0 + CI * LI12N];
                                float x1_1 = x_ptr[read_x_idx + 1 + CI * LI12N];
                                float x1_2 = x_ptr[read_x_idx + 2 + CI * LI12N];
                                sum0_0 += x0_0 * k00;
                                sum0_0 += x0_1 * k01;
                                sum0_0 += x0_2 * k02;
                                sum0_1 += x0_0 * k10;
                                sum0_1 += x0_1 * k11;
                                sum0_1 += x0_2 * k12;
                                sum0_2 += x0_0 * k20;
                                sum0_2 += x0_1 * k21;
                                sum0_2 += x0_2 * k22;

                                sum1_0 += x1_0 * k00;
                                sum1_0 += x1_1 * k01;
                                sum1_0 += x1_2 * k02;
                                sum1_1 += x1_0 * k10;
                                sum1_1 += x1_1 * k11;
                                sum1_1 += x1_2 * k12;
                                sum1_2 += x1_0 * k20;
                                sum1_2 += x1_1 * k21;
                                sum1_2 += x1_2 * k22;
                            }
                        }
                    }

                    int write_idx = b * CO * LO12N + co * LO12N + lo1 * LO2 * N + lo2 * N;
                    out_ptr[write_idx + 0] = sum0_0;
                    out_ptr[write_idx + 1] = sum0_1;
                    out_ptr[write_idx + 2] = sum0_2;
                    out_ptr[write_idx + 0 + CO * LO12N] = sum1_0;
                    out_ptr[write_idx + 1 + CO * LO12N] = sum1_1;
                    out_ptr[write_idx + 2 + CO * LO12N] = sum1_2;
                }
            }
        }
    }
    for (; b < B; b++) {
        for (int co = 0; co < CO; co++) {
            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    for (int ci = 0; ci < CI; ci++) {
                        // calculate bounds on k1
                        int base1 = lo1 * stride1 - padding1;
                        int k1_min = std::max(0, (-base1 + dilation1 - 1) / dilation1);
                        int k1_max = std::min(K1 - 1, (LI1 - base1 - 1) / dilation1);
                        for (int k1 = k1_min; k1 <= k1_max; ++k1) {
                            int li1 = base1 + k1 * dilation1;

                            // calculate bounts on k2
                            int base2 = lo2 * stride2 - padding2;
                            int k2_min = std::max(0, (-base2 + dilation2 - 1) / dilation2);
                            int k2_max = std::min(K2 - 1, (LI2 - 1 - base2) / dilation2);
                            for (int k2 = k2_min; k2 <= k2_max; ++k2) {
                                int li2 = base2 + k2 * dilation2;

                                // compute "kernel" values
                                int read_w_idx = (co * CI + ci) * K12 + k1 * K2 + k2;
                                float w0_val = w0[read_w_idx];
                                float w1_val = w1[read_w_idx];
                                float w2_val = w2[read_w_idx];
                                float w3_val = w3[read_w_idx];
                                float w4_val = w4[read_w_idx];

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

                                float k00 = (half_norm - s3 - s4) * w4factor;
                                float k11 = (half_norm - s2 - s4) * w4factor;
                                float k22 = (half_norm - s2 - s3) * w4factor;

                                float k01 = (rot23 - rot14) * w4factor;
                                float k10 = (rot23 + rot14) * w4factor;

                                float k12 = (rot34 - rot12) * w4factor;
                                float k21 = (rot34 + rot12) * w4factor;

                                float k02 = (rot24 + rot13) * w4factor;
                                float k20 = (rot24 - rot13) * w4factor;

                                // compute convolution values
                                int read_x_idx =
                                    b * CI * LI12N + ci * LI12N + li1 * LI2 * N + li2 * N;
                                float x0 = x_ptr[read_x_idx + 0];
                                float x1 = x_ptr[read_x_idx + 1];
                                float x2 = x_ptr[read_x_idx + 2];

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

                    int write_idx = b * CO * LO12N + co * LO12N + lo1 * LO2 * N + lo2 * N;
                    out_ptr[write_idx + 0] = sum0;
                    out_ptr[write_idx + 1] = sum1;
                    out_ptr[write_idx + 2] = sum2;
                }
            }
        }
    }
    if (bias_ptr) {
        for (int b = 0; b < B; ++b) {
            for (int co = 0; co < CO; ++co) {
                for (int h = 0; h < LO1; ++h) {
                    for (int w = 0; w < LO2; ++w) {
                        int base = ((b * CO + co) * LO1 + h) * LO2 * N + w * N;
                        out_ptr[base + 0] += bias_ptr[0 * CO + co];
                        out_ptr[base + 1] += bias_ptr[1 * CO + co];
                        out_ptr[base + 2] += bias_ptr[2 * CO + co];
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
    // const int N = 3;  // n_blades

    const int I = CO * CI * K1 * K2;
    const float *w0 = w_ptr + 0 * I;
    const float *w1 = w_ptr + 1 * I;
    const float *w2 = w_ptr + 2 * I;
    const float *w3 = w_ptr + 3 * I;
    const float *w4 = w_ptr + 4 * I;

    const int K12 = K1 * K2;
    const int LI12N = LI1 * LI2 * N;
    const int LO12N = LO1 * LO2 * N;
    for (int b = 0; b < B; b++) {
        for (int co = 0; co < CO; co++) {
            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    for (int ci = 0; ci < CI; ci++) {
                        // calculate bounds on k1
                        int base1 = lo1 * stride1 - padding1;
                        int k1_min = std::max(0, (-base1 + dilation1 - 1) / dilation1);
                        int k1_max = std::min(K1 - 1, (LI1 - base1 - 1) / dilation1);
                        for (int k1 = k1_min; k1 <= k1_max; ++k1) {
                            int li1 = base1 + k1 * dilation1;

                            // calculate bounts on k2
                            int base2 = lo2 * stride2 - padding2;
                            int k2_min = std::max(0, (-base2 + dilation2 - 1) / dilation2);
                            int k2_max = std::min(K2 - 1, (LI2 - 1 - base2) / dilation2);
                            for (int k2 = k2_min; k2 <= k2_max; ++k2) {
                                int li2 = base2 + k2 * dilation2;

                                // compute "kernel" values
                                int read_w_idx = (co * CI + ci) * K12 + k1 * K2 + k2;
                                float w0_val = w0[read_w_idx];
                                float w1_val = w1[read_w_idx];
                                float w2_val = w2[read_w_idx];
                                float w3_val = w3[read_w_idx];
                                float w4_val = w4[read_w_idx];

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

                                float k00 = (half_norm - s3 - s4) * w4factor;
                                float k11 = (half_norm - s2 - s4) * w4factor;
                                float k22 = (half_norm - s2 - s3) * w4factor;

                                float k01 = (rot23 - rot14) * w4factor;
                                float k10 = (rot23 + rot14) * w4factor;

                                float k12 = (rot34 - rot12) * w4factor;
                                float k21 = (rot34 + rot12) * w4factor;

                                float k02 = (rot24 + rot13) * w4factor;
                                float k20 = (rot24 - rot13) * w4factor;

                                // compute convolution values
                                int read_x_idx =
                                    b * CI * LI12N + ci * LI12N + li1 * LI2 * N + li2 * N;
                                float x0 = x_ptr[read_x_idx + 0];
                                float x1 = x_ptr[read_x_idx + 1];
                                float x2 = x_ptr[read_x_idx + 2];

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

                    int write_idx = b * CO * LO12N + co * LO12N + lo1 * LO2 * N + lo2 * N;
                    out_ptr[write_idx + 0] = sum0;
                    out_ptr[write_idx + 1] = sum1;
                    out_ptr[write_idx + 2] = sum2;
                }
            }
        }
    }
    if (bias_ptr) {
        for (int b = 0; b < B; ++b) {
            for (int co = 0; co < CO; ++co) {
                for (int h = 0; h < LO1; ++h) {
                    for (int w = 0; w < LO2; ++w) {
                        int base = ((b * CO + co) * LO1 + h) * LO2 * N + w * N;
                        out_ptr[base + 0] += bias_ptr[0 * CO + co];
                        out_ptr[base + 1] += bias_ptr[1 * CO + co];
                        out_ptr[base + 2] += bias_ptr[2 * CO + co];
                    }
                }
            }
        }
    }
}

void _clifford_g3_conv_2d_vectorized(const int B, const int CI, const int LI1, const int LI2,
                                     const int N, const int CO, const int LO1, const int LO2,
                                     const int K1, const int K2, const int stride1,
                                     const int stride2, const int padding1, const int padding2,
                                     const int dilation1, const int dilation2, const int groups,
                                     const float *x_ptr, const float *w_ptr, const float *bias_ptr,
                                     float *kernel_ptr, float *out_ptr) {
#ifdef __x86_64__
    const int I = CO * CI * K1 * K2;
    const float *w0 = w_ptr + 0 * I;
    const float *w1 = w_ptr + 1 * I;
    const float *w2 = w_ptr + 2 * I;
    const float *w3 = w_ptr + 3 * I;
    const float *w4 = w_ptr + 4 * I;

    __m256 eps = _mm256_set1_ps(0.0001);
    __m256 half = _mm256_set1_ps(0.5f);
    __m256 twos = _mm256_set1_ps(2.0f);

    const int K12 = K1 * K2;
    const int LI12N = LI1 * LI2 * N;
    const int LO12N = LO1 * LO2 * N;
    for (int b = 0; b < B; b++) {
        for (int co = 0; co < CO; co++) {
            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum0 = 0;
                    float sum1 = 0;
                    float sum2 = 0;
                    for (int ci = 0; ci < CI; ci++) {
                        // calculate bounds on k1
                        int base1 = lo1 * stride1 - padding1;
                        int k1_min = std::max(0, (-base1 + dilation1 - 1) / dilation1);
                        int k1_max = std::min(K1 - 1, (LI1 - base1 - 1) / dilation1);
                        for (int k1 = k1_min; k1 <= k1_max; ++k1) {
                            int li1 = base1 + k1 * dilation1;

                            // calculate bounds on k2
                            int base2 = lo2 * stride2 - padding2;
                            int k2_min = std::max(0, (-base2 + dilation2 - 1) / dilation2);
                            int k2_max = std::min(K2 - 1, (LI2 - 1 - base2) / dilation2);

                            __m256 sum00_vec = _mm256_setzero_ps();
                            __m256 sum01_vec = _mm256_setzero_ps();
                            __m256 sum02_vec = _mm256_setzero_ps();
                            __m256 sum10_vec = _mm256_setzero_ps();
                            __m256 sum11_vec = _mm256_setzero_ps();
                            __m256 sum12_vec = _mm256_setzero_ps();
                            __m256 sum20_vec = _mm256_setzero_ps();
                            __m256 sum21_vec = _mm256_setzero_ps();
                            __m256 sum22_vec = _mm256_setzero_ps();
                            int k2 = k2_min;
                            for (; k2 <= k2_max - 7; k2 += 8) {
                                // gather input values into arrays & registers
                                alignas(32) float x0_arr[8], x1_arr[8], x2_arr[8];
                                int read_x_idx =
                                    b * CI * LI12N + ci * LI12N + li1 * LI2 * N + base2 * N;
                                for (int n = 0; n < 8; ++n) {
                                    int offset = (k2 + n) * dilation2 * N;
                                    const float *base = x_ptr + read_x_idx + offset;
                                    x0_arr[n] = base[0];
                                    x1_arr[n] = base[1];
                                    x2_arr[n] = base[2];
                                }
                                __m256 x0_vec = _mm256_load_ps(x0_arr);
                                __m256 x1_vec = _mm256_load_ps(x1_arr);
                                __m256 x2_vec = _mm256_load_ps(x2_arr);

                                // load weights into registers
                                int read_w_idx = (co * CI + ci) * K12 + k1 * K2;
                                __m256 w0_vec = _mm256_loadu_ps(w0 + read_w_idx + k2);
                                __m256 w1_vec = _mm256_loadu_ps(w1 + read_w_idx + k2);
                                __m256 w2_vec = _mm256_loadu_ps(w2 + read_w_idx + k2);
                                __m256 w3_vec = _mm256_loadu_ps(w3 + read_w_idx + k2);
                                __m256 w4_vec = _mm256_loadu_ps(w4 + read_w_idx + k2);

                                // compute "kernel" values
                                __m256 s1_vec = _mm256_mul_ps(w0_vec, w0_vec);
                                __m256 s2_vec = _mm256_mul_ps(w1_vec, w1_vec);
                                __m256 s3_vec = _mm256_mul_ps(w2_vec, w2_vec);
                                __m256 s4_vec = _mm256_mul_ps(w3_vec, w3_vec);

                                __m256 norm_vec = _mm256_add_ps(s1_vec, s2_vec);
                                __m256 norm_vec_t = _mm256_add_ps(s3_vec, s4_vec);
                                norm_vec = _mm256_add_ps(eps, norm_vec);
                                norm_vec = _mm256_add_ps(norm_vec, norm_vec_t);
                                __m256 half_norm_vec = _mm256_mul_ps(half, norm_vec);

                                __m256 w4factor_vec =
                                    _mm256_mul_ps(w4_vec, _mm256_div_ps(twos, norm_vec));

                                __m256 rot12_vec = _mm256_mul_ps(w0_vec, w1_vec);
                                __m256 rot13_vec = _mm256_mul_ps(w0_vec, w2_vec);
                                __m256 rot14_vec = _mm256_mul_ps(w0_vec, w3_vec);
                                __m256 rot23_vec = _mm256_mul_ps(w1_vec, w2_vec);
                                __m256 rot24_vec = _mm256_mul_ps(w1_vec, w3_vec);
                                __m256 rot34_vec = _mm256_mul_ps(w2_vec, w3_vec);

                                __m256 k00_vec =
                                    _mm256_sub_ps(half_norm_vec, _mm256_add_ps(s3_vec, s4_vec));
                                k00_vec = _mm256_mul_ps(k00_vec, w4factor_vec);

                                __m256 k11_vec =
                                    _mm256_sub_ps(half_norm_vec, _mm256_add_ps(s2_vec, s4_vec));
                                k11_vec = _mm256_mul_ps(k11_vec, w4factor_vec);

                                __m256 k22_vec =
                                    _mm256_sub_ps(half_norm_vec, _mm256_add_ps(s2_vec, s3_vec));
                                k22_vec = _mm256_mul_ps(k22_vec, w4factor_vec);

                                __m256 k01_vec = _mm256_mul_ps(_mm256_sub_ps(rot23_vec, rot14_vec),
                                                               w4factor_vec);
                                __m256 k10_vec = _mm256_mul_ps(_mm256_add_ps(rot23_vec, rot14_vec),
                                                               w4factor_vec);

                                __m256 k12_vec = _mm256_mul_ps(_mm256_sub_ps(rot34_vec, rot12_vec),
                                                               w4factor_vec);
                                __m256 k21_vec = _mm256_mul_ps(_mm256_add_ps(rot34_vec, rot12_vec),
                                                               w4factor_vec);

                                __m256 k02_vec = _mm256_mul_ps(_mm256_add_ps(rot24_vec, rot13_vec),
                                                               w4factor_vec);
                                __m256 k20_vec = _mm256_mul_ps(_mm256_sub_ps(rot24_vec, rot13_vec),
                                                               w4factor_vec);

                                // compute convolution values & accumulate
                                sum00_vec = _mm256_fmadd_ps(x0_vec, k00_vec, sum00_vec);
                                sum01_vec = _mm256_fmadd_ps(x1_vec, k01_vec, sum01_vec);
                                sum02_vec = _mm256_fmadd_ps(x2_vec, k02_vec, sum02_vec);

                                sum10_vec = _mm256_fmadd_ps(x0_vec, k10_vec, sum10_vec);
                                sum11_vec = _mm256_fmadd_ps(x1_vec, k11_vec, sum11_vec);
                                sum12_vec = _mm256_fmadd_ps(x2_vec, k12_vec, sum12_vec);

                                sum20_vec = _mm256_fmadd_ps(x0_vec, k20_vec, sum20_vec);
                                sum21_vec = _mm256_fmadd_ps(x1_vec, k21_vec, sum21_vec);
                                sum22_vec = _mm256_fmadd_ps(x2_vec, k22_vec, sum22_vec);
                            }
                            // accumulate values inside vectors
                            sum00_vec = _mm256_add_ps(sum00_vec, sum01_vec);
                            sum00_vec = _mm256_add_ps(sum00_vec, sum02_vec);

                            sum10_vec = _mm256_add_ps(sum10_vec, sum11_vec);
                            sum10_vec = _mm256_add_ps(sum10_vec, sum12_vec);

                            sum20_vec = _mm256_add_ps(sum20_vec, sum21_vec);
                            sum20_vec = _mm256_add_ps(sum20_vec, sum22_vec);

                            // hadd: a0+a1, a2+a3, b0+b1, b2+b3, a4+a5, a6+a7, b4+b5, b6+b7
                            sum00_vec = _mm256_hadd_ps(sum00_vec, sum00_vec);
                            sum10_vec = _mm256_hadd_ps(sum10_vec, sum10_vec);
                            sum20_vec = _mm256_hadd_ps(sum20_vec, sum20_vec);

                            sum00_vec = _mm256_hadd_ps(sum00_vec, sum00_vec);
                            sum10_vec = _mm256_hadd_ps(sum10_vec, sum10_vec);
                            sum20_vec = _mm256_hadd_ps(sum20_vec, sum20_vec);

                            // extract results
                            sum0 += sum00_vec[0] + sum00_vec[4];
                            sum1 += sum10_vec[0] + sum10_vec[4];
                            sum2 += sum20_vec[0] + sum20_vec[4];

                            // handle remaining k2 values
                            for (; k2 <= k2_max; k2++) {
                                // read weights
                                int read_w_idx = (co * CI + ci) * K12 + k1 * K2 + k2;
                                float w0_val = w0[read_w_idx];
                                float w1_val = w1[read_w_idx];
                                float w2_val = w2[read_w_idx];
                                float w3_val = w3[read_w_idx];
                                float w4_val = w4[read_w_idx];

                                // read input values
                                int li2 = base2 + k2 * dilation2;
                                int read_x_idx =
                                    b * CI * LI12N + ci * LI12N + li1 * LI2 * N + li2 * N;
                                float x0 = x_ptr[read_x_idx + 0];
                                float x1 = x_ptr[read_x_idx + 1];
                                float x2 = x_ptr[read_x_idx + 2];

                                // compute "kernel" values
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

                                float k00 = (half_norm - s3 - s4) * w4factor;
                                float k11 = (half_norm - s2 - s4) * w4factor;
                                float k22 = (half_norm - s2 - s3) * w4factor;

                                float k01 = (rot23 - rot14) * w4factor;
                                float k10 = (rot23 + rot14) * w4factor;

                                float k12 = (rot34 - rot12) * w4factor;
                                float k21 = (rot34 + rot12) * w4factor;

                                float k02 = (rot24 + rot13) * w4factor;
                                float k20 = (rot24 - rot13) * w4factor;

                                // compute convolution values and accumulate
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

                    int write_idx = b * CO * LO12N + co * LO12N + lo1 * LO2 * N + lo2 * N;
                    out_ptr[write_idx + 0] = sum0;
                    out_ptr[write_idx + 1] = sum1;
                    out_ptr[write_idx + 2] = sum2;
                }
            }
        }
    }
    if (bias_ptr) {
        for (int b = 0; b < B; ++b) {
            for (int co = 0; co < CO; ++co) {
                for (int h = 0; h < LO1; ++h) {
                    for (int w = 0; w < LO2; ++w) {
                        int base = ((b * CO + co) * LO1 + h) * LO2 * N + w * N;
                        out_ptr[base + 0] += bias_ptr[0 * CO + co];
                        out_ptr[base + 1] += bias_ptr[1 * CO + co];
                        out_ptr[base + 2] += bias_ptr[2 * CO + co];
                    }
                }
            }
        }
    }
#else
    _clifford_g3_conv_2d_forward_2b(B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2,
                                    padding1, padding2, dilation1, dilation2, groups, x_ptr, w_ptr,
                                    bias_ptr, kernel_ptr, out_ptr);
#endif
}

void _clifford_g3_conv_2d_forward(const int B, const int CI, const int LI1, const int LI2,
                                  const int N, const int CO, const int LO1, const int LO2,
                                  const int K1, const int K2, const int stride1, const int stride2,
                                  const int padding1, const int padding2, const int dilation1,
                                  const int dilation2, const int groups, const float *x_ptr,
                                  const float *w_ptr, const float *bias_ptr, float *kernel_ptr,
                                  float *out_ptr) {
    _clifford_g3_conv_2d_vectorized(B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2,
                                    padding1, padding2, dilation1, dilation2, groups, x_ptr, w_ptr,
                                    bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_g3_conv_2d_forward> map_clifford_g3_conv_2d_forward = {
    {"baseline", _clifford_g3_conv_2d_forward_baseline},
    {"first_optimization", _clifford_g3_conv_2d_forward_first_optimization},
    {"2b", _clifford_g3_conv_2d_forward_2b},
    {"vectorized", _clifford_g3_conv_2d_vectorized},
};
