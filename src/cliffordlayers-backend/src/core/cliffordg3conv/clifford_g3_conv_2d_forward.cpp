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
                    __m256 sum00_vec = _mm256_setzero_ps();
                    __m256 sum01_vec = _mm256_setzero_ps();
                    __m256 sum02_vec = _mm256_setzero_ps();
                    __m256 sum10_vec = _mm256_setzero_ps();
                    __m256 sum11_vec = _mm256_setzero_ps();
                    __m256 sum12_vec = _mm256_setzero_ps();
                    __m256 sum20_vec = _mm256_setzero_ps();
                    __m256 sum21_vec = _mm256_setzero_ps();
                    __m256 sum22_vec = _mm256_setzero_ps();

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
                                __m256 s2_vec = _mm256_mul_ps(w1_vec, w1_vec);
                                __m256 s4_vec = _mm256_mul_ps(w3_vec, w3_vec);

                                // normalization
                                __m256 norm_vec = _mm256_fmadd_ps(w0_vec, w0_vec, s2_vec);
                                __m256 norm_vec_t = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                norm_vec = _mm256_add_ps(eps, norm_vec);
                                norm_vec = _mm256_add_ps(norm_vec, norm_vec_t);

                                __m256 w4factor_vec = _mm256_mul_ps(w4_vec, twos);
                                w4factor_vec = _mm256_div_ps(w4factor_vec, norm_vec);

                                __m256 rot12_vec = _mm256_mul_ps(w0_vec, w1_vec);
                                __m256 rot13_vec = _mm256_mul_ps(w0_vec, w2_vec);
                                __m256 rot14_vec = _mm256_mul_ps(w0_vec, w3_vec);

                                __m256 k00_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                k00_vec = _mm256_fmsub_ps(half, norm_vec, k00_vec);
                                k00_vec = _mm256_mul_ps(k00_vec, w4factor_vec);

                                __m256 k11_vec = _mm256_add_ps(s2_vec, s4_vec);
                                k11_vec = _mm256_fmsub_ps(half, norm_vec, k11_vec);
                                k11_vec = _mm256_mul_ps(k11_vec, w4factor_vec);

                                __m256 k22_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s2_vec);
                                k22_vec = _mm256_fmsub_ps(half, norm_vec, k22_vec);
                                k22_vec = _mm256_mul_ps(k22_vec, w4factor_vec);

                                __m256 k01_vec = _mm256_fmsub_ps(w1_vec, w2_vec, rot14_vec);
                                k01_vec = _mm256_mul_ps(k01_vec, w4factor_vec);

                                __m256 k10_vec = _mm256_fmadd_ps(w1_vec, w2_vec, rot14_vec);
                                k10_vec = _mm256_mul_ps(k10_vec, w4factor_vec);

                                __m256 k12_vec = _mm256_fmsub_ps(w2_vec, w3_vec, rot12_vec);
                                k12_vec = _mm256_mul_ps(k12_vec, w4factor_vec);

                                __m256 k21_vec = _mm256_fmadd_ps(w2_vec, w3_vec, rot12_vec);
                                k21_vec = _mm256_mul_ps(k21_vec, w4factor_vec);

                                __m256 k02_vec = _mm256_fmadd_ps(w1_vec, w3_vec, rot13_vec);
                                k02_vec = _mm256_mul_ps(k02_vec, w4factor_vec);

                                __m256 k20_vec = _mm256_fmsub_ps(w1_vec, w3_vec, rot13_vec);
                                k20_vec = _mm256_mul_ps(k20_vec, w4factor_vec);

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

void _clifford_g3_conv_2d_vectorized_4b(const int B, const int CI, const int LI1, const int LI2,
                                        const int N, const int CO, const int LO1, const int LO2,
                                        const int K1, const int K2, const int stride1,
                                        const int stride2, const int padding1, const int padding2,
                                        const int dilation1, const int dilation2, const int groups,
                                        const float *x_ptr, const float *w_ptr,
                                        const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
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
    int b = 0;
    for (; b < B - 3; b += 4) {
        for (int co = 0; co < CO; co++) {
            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum00 = 0, sum01 = 0, sum02 = 0;
                    float sum10 = 0, sum11 = 0, sum12 = 0;
                    float sum20 = 0, sum21 = 0, sum22 = 0;
                    float sum30 = 0, sum31 = 0, sum32 = 0;

                    __m256 sum00_vec = _mm256_setzero_ps();
                    __m256 sum01_vec = _mm256_setzero_ps();
                    __m256 sum02_vec = _mm256_setzero_ps();
                    __m256 sum10_vec = _mm256_setzero_ps();
                    __m256 sum11_vec = _mm256_setzero_ps();
                    __m256 sum12_vec = _mm256_setzero_ps();
                    __m256 sum20_vec = _mm256_setzero_ps();
                    __m256 sum21_vec = _mm256_setzero_ps();
                    __m256 sum22_vec = _mm256_setzero_ps();
                    __m256 sum30_vec = _mm256_setzero_ps();
                    __m256 sum31_vec = _mm256_setzero_ps();
                    __m256 sum32_vec = _mm256_setzero_ps();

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

                            int k2 = k2_min;
                            for (; k2 <= k2_max - 7; k2 += 8) {
                                // gather input values into arrays & registers
                                alignas(32) float x00_arr[8], x01_arr[8], x02_arr[8];
                                alignas(32) float x10_arr[8], x11_arr[8], x12_arr[8];
                                alignas(32) float x20_arr[8], x21_arr[8], x22_arr[8];
                                alignas(32) float x30_arr[8], x31_arr[8], x32_arr[8];

                                int read_base = ci * LI12N + li1 * LI2 * N + base2 * N;
                                int read_x_idx0 = (b + 0) * CI * LI12N;
                                int read_x_idx1 = (b + 1) * CI * LI12N;
                                int read_x_idx2 = (b + 2) * CI * LI12N;
                                int read_x_idx3 = (b + 3) * CI * LI12N;
                                for (int n = 0; n < 8; ++n) {
                                    int offset = (k2 + n) * dilation2 * N;
                                    const float *base0 = x_ptr + read_x_idx0 + read_base + offset;
                                    const float *base1 = x_ptr + read_x_idx1 + read_base + offset;
                                    const float *base2 = x_ptr + read_x_idx2 + read_base + offset;
                                    const float *base3 = x_ptr + read_x_idx3 + read_base + offset;
                                    x00_arr[n] = base0[0];
                                    x01_arr[n] = base0[1];
                                    x02_arr[n] = base0[2];

                                    x10_arr[n] = base1[0];
                                    x11_arr[n] = base1[1];
                                    x12_arr[n] = base1[2];

                                    x20_arr[n] = base2[0];
                                    x21_arr[n] = base2[1];
                                    x22_arr[n] = base2[2];

                                    x30_arr[n] = base3[0];
                                    x31_arr[n] = base3[1];
                                    x32_arr[n] = base3[2];
                                }
                                __m256 x00_vec = _mm256_load_ps(x00_arr);
                                __m256 x01_vec = _mm256_load_ps(x01_arr);
                                __m256 x02_vec = _mm256_load_ps(x02_arr);

                                __m256 x10_vec = _mm256_load_ps(x10_arr);
                                __m256 x11_vec = _mm256_load_ps(x11_arr);
                                __m256 x12_vec = _mm256_load_ps(x12_arr);

                                __m256 x20_vec = _mm256_load_ps(x20_arr);
                                __m256 x21_vec = _mm256_load_ps(x21_arr);
                                __m256 x22_vec = _mm256_load_ps(x22_arr);

                                __m256 x30_vec = _mm256_load_ps(x30_arr);
                                __m256 x31_vec = _mm256_load_ps(x31_arr);
                                __m256 x32_vec = _mm256_load_ps(x32_arr);

                                // load weights into registers
                                int read_w_idx = (co * CI + ci) * K12 + k1 * K2;
                                __m256 w0_vec = _mm256_loadu_ps(w0 + read_w_idx + k2);
                                __m256 w1_vec = _mm256_loadu_ps(w1 + read_w_idx + k2);
                                __m256 w2_vec = _mm256_loadu_ps(w2 + read_w_idx + k2);
                                __m256 w3_vec = _mm256_loadu_ps(w3 + read_w_idx + k2);
                                __m256 w4_vec = _mm256_loadu_ps(w4 + read_w_idx + k2);

                                // compute "kernel" values
                                __m256 s2_vec = _mm256_mul_ps(w1_vec, w1_vec);
                                __m256 s4_vec = _mm256_mul_ps(w3_vec, w3_vec);

                                // normalization
                                __m256 norm_vec = _mm256_fmadd_ps(w0_vec, w0_vec, s2_vec);
                                __m256 norm_vec_t = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                norm_vec = _mm256_add_ps(eps, norm_vec);
                                norm_vec = _mm256_add_ps(norm_vec, norm_vec_t);

                                __m256 w4factor_vec = _mm256_mul_ps(w4_vec, twos);
                                w4factor_vec = _mm256_div_ps(w4factor_vec, norm_vec);

                                __m256 rot12_vec = _mm256_mul_ps(w0_vec, w1_vec);
                                __m256 rot13_vec = _mm256_mul_ps(w0_vec, w2_vec);
                                __m256 rot14_vec = _mm256_mul_ps(w0_vec, w3_vec);

                                __m256 k00_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                k00_vec = _mm256_fmsub_ps(half, norm_vec, k00_vec);
                                k00_vec = _mm256_mul_ps(k00_vec, w4factor_vec);

                                __m256 k11_vec = _mm256_add_ps(s2_vec, s4_vec);
                                k11_vec = _mm256_fmsub_ps(half, norm_vec, k11_vec);
                                k11_vec = _mm256_mul_ps(k11_vec, w4factor_vec);

                                __m256 k22_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s2_vec);
                                k22_vec = _mm256_fmsub_ps(half, norm_vec, k22_vec);
                                k22_vec = _mm256_mul_ps(k22_vec, w4factor_vec);

                                __m256 k01_vec = _mm256_fmsub_ps(w1_vec, w2_vec, rot14_vec);
                                k01_vec = _mm256_mul_ps(k01_vec, w4factor_vec);

                                __m256 k10_vec = _mm256_fmadd_ps(w1_vec, w2_vec, rot14_vec);
                                k10_vec = _mm256_mul_ps(k10_vec, w4factor_vec);

                                __m256 k12_vec = _mm256_fmsub_ps(w2_vec, w3_vec, rot12_vec);
                                k12_vec = _mm256_mul_ps(k12_vec, w4factor_vec);

                                __m256 k21_vec = _mm256_fmadd_ps(w2_vec, w3_vec, rot12_vec);
                                k21_vec = _mm256_mul_ps(k21_vec, w4factor_vec);

                                __m256 k02_vec = _mm256_fmadd_ps(w1_vec, w3_vec, rot13_vec);
                                k02_vec = _mm256_mul_ps(k02_vec, w4factor_vec);

                                __m256 k20_vec = _mm256_fmsub_ps(w1_vec, w3_vec, rot13_vec);
                                k20_vec = _mm256_mul_ps(k20_vec, w4factor_vec);

                                // compute convolution values & accumulate
                                sum00_vec = _mm256_fmadd_ps(x00_vec, k00_vec, sum00_vec);
                                sum00_vec = _mm256_fmadd_ps(x01_vec, k01_vec, sum00_vec);
                                sum00_vec = _mm256_fmadd_ps(x02_vec, k02_vec, sum00_vec);
                                sum01_vec = _mm256_fmadd_ps(x00_vec, k10_vec, sum01_vec);
                                sum01_vec = _mm256_fmadd_ps(x01_vec, k11_vec, sum01_vec);
                                sum01_vec = _mm256_fmadd_ps(x02_vec, k12_vec, sum01_vec);
                                sum02_vec = _mm256_fmadd_ps(x00_vec, k20_vec, sum02_vec);
                                sum02_vec = _mm256_fmadd_ps(x01_vec, k21_vec, sum02_vec);
                                sum02_vec = _mm256_fmadd_ps(x02_vec, k22_vec, sum02_vec);

                                sum10_vec = _mm256_fmadd_ps(x10_vec, k00_vec, sum10_vec);
                                sum10_vec = _mm256_fmadd_ps(x11_vec, k01_vec, sum10_vec);
                                sum10_vec = _mm256_fmadd_ps(x12_vec, k02_vec, sum10_vec);
                                sum11_vec = _mm256_fmadd_ps(x10_vec, k10_vec, sum11_vec);
                                sum11_vec = _mm256_fmadd_ps(x11_vec, k11_vec, sum11_vec);
                                sum11_vec = _mm256_fmadd_ps(x12_vec, k12_vec, sum11_vec);
                                sum12_vec = _mm256_fmadd_ps(x10_vec, k20_vec, sum12_vec);
                                sum12_vec = _mm256_fmadd_ps(x11_vec, k21_vec, sum12_vec);
                                sum12_vec = _mm256_fmadd_ps(x12_vec, k22_vec, sum12_vec);

                                sum20_vec = _mm256_fmadd_ps(x20_vec, k00_vec, sum20_vec);
                                sum20_vec = _mm256_fmadd_ps(x21_vec, k01_vec, sum20_vec);
                                sum20_vec = _mm256_fmadd_ps(x22_vec, k02_vec, sum20_vec);
                                sum21_vec = _mm256_fmadd_ps(x20_vec, k10_vec, sum21_vec);
                                sum21_vec = _mm256_fmadd_ps(x21_vec, k11_vec, sum21_vec);
                                sum21_vec = _mm256_fmadd_ps(x22_vec, k12_vec, sum21_vec);
                                sum22_vec = _mm256_fmadd_ps(x20_vec, k20_vec, sum22_vec);
                                sum22_vec = _mm256_fmadd_ps(x21_vec, k21_vec, sum22_vec);
                                sum22_vec = _mm256_fmadd_ps(x22_vec, k22_vec, sum22_vec);

                                sum30_vec = _mm256_fmadd_ps(x30_vec, k00_vec, sum30_vec);
                                sum30_vec = _mm256_fmadd_ps(x31_vec, k01_vec, sum30_vec);
                                sum30_vec = _mm256_fmadd_ps(x32_vec, k02_vec, sum30_vec);
                                sum31_vec = _mm256_fmadd_ps(x30_vec, k10_vec, sum31_vec);
                                sum31_vec = _mm256_fmadd_ps(x31_vec, k11_vec, sum31_vec);
                                sum31_vec = _mm256_fmadd_ps(x32_vec, k12_vec, sum31_vec);
                                sum32_vec = _mm256_fmadd_ps(x30_vec, k20_vec, sum32_vec);
                                sum32_vec = _mm256_fmadd_ps(x31_vec, k21_vec, sum32_vec);
                                sum32_vec = _mm256_fmadd_ps(x32_vec, k22_vec, sum32_vec);
                            }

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
                                int base_x = ci * LI12N + li1 * LI2 * N + li2 * N;
                                int read_x_idx0 = (b + 0) * CI * LI12N + base_x;
                                int read_x_idx1 = (b + 1) * CI * LI12N + base_x;
                                int read_x_idx2 = (b + 2) * CI * LI12N + base_x;
                                int read_x_idx3 = (b + 3) * CI * LI12N + base_x;

                                float x00 = x_ptr[read_x_idx0 + 0];
                                float x01 = x_ptr[read_x_idx0 + 1];
                                float x02 = x_ptr[read_x_idx0 + 2];

                                float x10 = x_ptr[read_x_idx1 + 0];
                                float x11 = x_ptr[read_x_idx1 + 1];
                                float x12 = x_ptr[read_x_idx1 + 2];

                                float x20 = x_ptr[read_x_idx2 + 0];
                                float x21 = x_ptr[read_x_idx2 + 1];
                                float x22 = x_ptr[read_x_idx2 + 2];

                                float x30 = x_ptr[read_x_idx3 + 0];
                                float x31 = x_ptr[read_x_idx3 + 1];
                                float x32 = x_ptr[read_x_idx3 + 2];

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
                                sum00 += x00 * k00;
                                sum00 += x01 * k01;
                                sum00 += x02 * k02;
                                sum01 += x00 * k10;
                                sum01 += x01 * k11;
                                sum01 += x02 * k12;
                                sum02 += x00 * k20;
                                sum02 += x01 * k21;
                                sum02 += x02 * k22;

                                sum10 += x10 * k00;
                                sum10 += x11 * k01;
                                sum10 += x12 * k02;
                                sum11 += x10 * k10;
                                sum11 += x11 * k11;
                                sum11 += x12 * k12;
                                sum12 += x10 * k20;
                                sum12 += x11 * k21;
                                sum12 += x12 * k22;

                                sum20 += x20 * k00;
                                sum20 += x21 * k01;
                                sum20 += x22 * k02;
                                sum21 += x20 * k10;
                                sum21 += x21 * k11;
                                sum21 += x22 * k12;
                                sum22 += x20 * k20;
                                sum22 += x21 * k21;
                                sum22 += x22 * k22;

                                sum30 += x30 * k00;
                                sum30 += x31 * k01;
                                sum30 += x32 * k02;
                                sum31 += x30 * k10;
                                sum31 += x31 * k11;
                                sum31 += x32 * k12;
                                sum32 += x30 * k20;
                                sum32 += x31 * k21;
                                sum32 += x32 * k22;
                            }
                        }
                    }

                    // hadd: a0+a1, a2+a3, b0+b1, b2+b3, a4+a5, a6+a7, b4+b5, b6+b7
                    sum00_vec = _mm256_hadd_ps(sum00_vec, sum00_vec);
                    sum01_vec = _mm256_hadd_ps(sum01_vec, sum01_vec);
                    sum02_vec = _mm256_hadd_ps(sum02_vec, sum02_vec);

                    sum10_vec = _mm256_hadd_ps(sum10_vec, sum10_vec);
                    sum11_vec = _mm256_hadd_ps(sum11_vec, sum11_vec);
                    sum12_vec = _mm256_hadd_ps(sum12_vec, sum12_vec);

                    sum20_vec = _mm256_hadd_ps(sum20_vec, sum20_vec);
                    sum21_vec = _mm256_hadd_ps(sum21_vec, sum21_vec);
                    sum22_vec = _mm256_hadd_ps(sum22_vec, sum22_vec);

                    sum30_vec = _mm256_hadd_ps(sum30_vec, sum30_vec);
                    sum31_vec = _mm256_hadd_ps(sum31_vec, sum31_vec);
                    sum32_vec = _mm256_hadd_ps(sum32_vec, sum32_vec);

                    // final hadd to combine results
                    sum00_vec = _mm256_hadd_ps(sum00_vec, sum00_vec);
                    sum01_vec = _mm256_hadd_ps(sum01_vec, sum01_vec);
                    sum02_vec = _mm256_hadd_ps(sum02_vec, sum02_vec);

                    sum10_vec = _mm256_hadd_ps(sum10_vec, sum10_vec);
                    sum11_vec = _mm256_hadd_ps(sum11_vec, sum11_vec);
                    sum12_vec = _mm256_hadd_ps(sum12_vec, sum12_vec);

                    sum20_vec = _mm256_hadd_ps(sum20_vec, sum20_vec);
                    sum21_vec = _mm256_hadd_ps(sum21_vec, sum21_vec);
                    sum22_vec = _mm256_hadd_ps(sum22_vec, sum22_vec);

                    sum30_vec = _mm256_hadd_ps(sum30_vec, sum30_vec);
                    sum31_vec = _mm256_hadd_ps(sum31_vec, sum31_vec);
                    sum32_vec = _mm256_hadd_ps(sum32_vec, sum32_vec);

                    // extract results
                    sum00 += sum00_vec[0] + sum00_vec[4];
                    sum01 += sum01_vec[0] + sum01_vec[4];
                    sum02 += sum02_vec[0] + sum02_vec[4];

                    sum10 += sum10_vec[0] + sum10_vec[4];
                    sum11 += sum11_vec[0] + sum11_vec[4];
                    sum12 += sum12_vec[0] + sum12_vec[4];

                    sum20 += sum20_vec[0] + sum20_vec[4];
                    sum21 += sum21_vec[0] + sum21_vec[4];
                    sum22 += sum22_vec[0] + sum22_vec[4];

                    sum30 += sum30_vec[0] + sum30_vec[4];
                    sum31 += sum31_vec[0] + sum31_vec[4];
                    sum32 += sum32_vec[0] + sum32_vec[4];

                    int write_base = co * LO12N + lo1 * LO2 * N + lo2 * N;
                    int write_idx0 = (b + 0) * CO * LO12N + write_base;
                    int write_idx1 = (b + 1) * CO * LO12N + write_base;
                    int write_idx2 = (b + 2) * CO * LO12N + write_base;
                    int write_idx3 = (b + 3) * CO * LO12N + write_base;

                    out_ptr[write_idx0 + 0] = sum00;
                    out_ptr[write_idx0 + 1] = sum01;
                    out_ptr[write_idx0 + 2] = sum02;

                    out_ptr[write_idx1 + 0] = sum10;
                    out_ptr[write_idx1 + 1] = sum11;
                    out_ptr[write_idx1 + 2] = sum12;

                    out_ptr[write_idx2 + 0] = sum20;
                    out_ptr[write_idx2 + 1] = sum21;
                    out_ptr[write_idx2 + 2] = sum22;

                    out_ptr[write_idx3 + 0] = sum30;
                    out_ptr[write_idx3 + 1] = sum31;
                    out_ptr[write_idx3 + 2] = sum32;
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

                    __m256 sum00_vec = _mm256_setzero_ps();
                    __m256 sum01_vec = _mm256_setzero_ps();
                    __m256 sum02_vec = _mm256_setzero_ps();
                    __m256 sum10_vec = _mm256_setzero_ps();
                    __m256 sum11_vec = _mm256_setzero_ps();
                    __m256 sum12_vec = _mm256_setzero_ps();
                    __m256 sum20_vec = _mm256_setzero_ps();
                    __m256 sum21_vec = _mm256_setzero_ps();
                    __m256 sum22_vec = _mm256_setzero_ps();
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
                                __m256 s2_vec = _mm256_mul_ps(w1_vec, w1_vec);
                                __m256 s4_vec = _mm256_mul_ps(w3_vec, w3_vec);

                                // normalization
                                __m256 norm_vec = _mm256_fmadd_ps(w0_vec, w0_vec, s2_vec);
                                __m256 norm_vec_t = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                norm_vec = _mm256_add_ps(eps, norm_vec);
                                norm_vec = _mm256_add_ps(norm_vec, norm_vec_t);

                                __m256 w4factor_vec = _mm256_mul_ps(w4_vec, twos);
                                w4factor_vec = _mm256_div_ps(w4factor_vec, norm_vec);

                                __m256 rot12_vec = _mm256_mul_ps(w0_vec, w1_vec);
                                __m256 rot13_vec = _mm256_mul_ps(w0_vec, w2_vec);
                                __m256 rot14_vec = _mm256_mul_ps(w0_vec, w3_vec);

                                __m256 k00_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                k00_vec = _mm256_fmsub_ps(half, norm_vec, k00_vec);
                                k00_vec = _mm256_mul_ps(k00_vec, w4factor_vec);

                                __m256 k11_vec = _mm256_add_ps(s2_vec, s4_vec);
                                k11_vec = _mm256_fmsub_ps(half, norm_vec, k11_vec);
                                k11_vec = _mm256_mul_ps(k11_vec, w4factor_vec);

                                __m256 k22_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s2_vec);
                                k22_vec = _mm256_fmsub_ps(half, norm_vec, k22_vec);
                                k22_vec = _mm256_mul_ps(k22_vec, w4factor_vec);

                                __m256 k01_vec = _mm256_fmsub_ps(w1_vec, w2_vec, rot14_vec);
                                k01_vec = _mm256_mul_ps(k01_vec, w4factor_vec);

                                __m256 k10_vec = _mm256_fmadd_ps(w1_vec, w2_vec, rot14_vec);
                                k10_vec = _mm256_mul_ps(k10_vec, w4factor_vec);

                                __m256 k12_vec = _mm256_fmsub_ps(w2_vec, w3_vec, rot12_vec);
                                k12_vec = _mm256_mul_ps(k12_vec, w4factor_vec);

                                __m256 k21_vec = _mm256_fmadd_ps(w2_vec, w3_vec, rot12_vec);
                                k21_vec = _mm256_mul_ps(k21_vec, w4factor_vec);

                                __m256 k02_vec = _mm256_fmadd_ps(w1_vec, w3_vec, rot13_vec);
                                k02_vec = _mm256_mul_ps(k02_vec, w4factor_vec);

                                __m256 k20_vec = _mm256_fmsub_ps(w1_vec, w3_vec, rot13_vec);
                                k20_vec = _mm256_mul_ps(k20_vec, w4factor_vec);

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

void _clifford_g3_conv_2d_vectorized_4b_loads(const int B, const int CI, const int LI1, const int LI2,
                                        const int N, const int CO, const int LO1, const int LO2,
                                        const int K1, const int K2, const int stride1,
                                        const int stride2, const int padding1, const int padding2,
                                        const int dilation1, const int dilation2, const int groups,
                                        const float *x_ptr, const float *w_ptr,
                                        const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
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

    __m256i off1 = _mm256_set1_epi32(1);
    __m256i off2 = _mm256_set1_epi32(2);

    const int K12 = K1 * K2;
    const int LI12N = LI1 * LI2 * N;
    const int LO12N = LO1 * LO2 * N;
    int b = 0;
    for (; b < B - 3; b += 4) {
        for (int co = 0; co < CO; co++) {
            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum00 = 0, sum01 = 0, sum02 = 0;
                    float sum10 = 0, sum11 = 0, sum12 = 0;
                    float sum20 = 0, sum21 = 0, sum22 = 0;
                    float sum30 = 0, sum31 = 0, sum32 = 0;

                    __m256 sum00_vec = _mm256_setzero_ps();
                    __m256 sum01_vec = _mm256_setzero_ps();
                    __m256 sum02_vec = _mm256_setzero_ps();
                    __m256 sum10_vec = _mm256_setzero_ps();
                    __m256 sum11_vec = _mm256_setzero_ps();
                    __m256 sum12_vec = _mm256_setzero_ps();
                    __m256 sum20_vec = _mm256_setzero_ps();
                    __m256 sum21_vec = _mm256_setzero_ps();
                    __m256 sum22_vec = _mm256_setzero_ps();
                    __m256 sum30_vec = _mm256_setzero_ps();
                    __m256 sum31_vec = _mm256_setzero_ps();
                    __m256 sum32_vec = _mm256_setzero_ps();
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

                            int k2 = k2_min;
                            for (; k2 <= k2_max - 7; k2 += 8) {

                                // gather input values into registers
                                int read_base = ci * LI12N + li1 * LI2 * N + base2 * N;
                                __m256i read_x_idx0 = _mm256_set1_epi32(read_base +(b + 0) * CI * LI12N);
                                __m256i read_x_idx1 = _mm256_set1_epi32(read_base +(b + 1) * CI * LI12N);
                                __m256i read_x_idx2 = _mm256_set1_epi32(read_base +(b + 2) * CI * LI12N);
                                __m256i read_x_idx3 = _mm256_set1_epi32(read_base +(b + 3) * CI * LI12N);
                                __m256i offset = _mm256_setr_epi32(
                                    (k2 + 0) * dilation2 * N,
                                    (k2 + 1) * dilation2 * N,
                                    (k2 + 2) * dilation2 * N,
                                    (k2 + 3) * dilation2 * N,
                                    (k2 + 4) * dilation2 * N,
                                    (k2 + 5) * dilation2 * N,
                                    (k2 + 6) * dilation2 * N,
                                    (k2 + 7) * dilation2 * N
                                );

                                __m256i idx0 = _mm256_add_epi32(offset, read_x_idx0);
                                __m256i idx1 = _mm256_add_epi32(offset, read_x_idx1);
                                __m256i idx2 = _mm256_add_epi32(offset, read_x_idx2);
                                __m256i idx3 = _mm256_add_epi32(offset, read_x_idx3);

                                __m256 x00_vec = _mm256_i32gather_ps(x_ptr, idx0, 4);
                                __m256 x01_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx0, off1), 4);
                                __m256 x02_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx0, off2), 4);

                                __m256 x10_vec = _mm256_i32gather_ps(x_ptr, idx1, 4);
                                __m256 x11_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx1, off1), 4);
                                __m256 x12_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx1, off2), 4);

                                __m256 x20_vec = _mm256_i32gather_ps(x_ptr, idx2, 4);
                                __m256 x21_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx2, off1), 4);
                                __m256 x22_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx2, off2), 4);

                                __m256 x30_vec = _mm256_i32gather_ps(x_ptr, idx3, 4);
                                __m256 x31_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx3, off1), 4);
                                __m256 x32_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx3, off2), 4);

                                // load weights into registers
                                int read_w_idx = (co * CI + ci) * K12 + k1 * K2;
                                __m256 w0_vec = _mm256_loadu_ps(w0 + read_w_idx + k2);
                                __m256 w1_vec = _mm256_loadu_ps(w1 + read_w_idx + k2);
                                __m256 w2_vec = _mm256_loadu_ps(w2 + read_w_idx + k2);
                                __m256 w3_vec = _mm256_loadu_ps(w3 + read_w_idx + k2);
                                __m256 w4_vec = _mm256_loadu_ps(w4 + read_w_idx + k2);

                                // compute "kernel" values
                                __m256 s2_vec = _mm256_mul_ps(w1_vec, w1_vec);
                                __m256 s4_vec = _mm256_mul_ps(w3_vec, w3_vec);

                                // normalization
                                __m256 norm_vec = _mm256_fmadd_ps(w0_vec, w0_vec, s2_vec);
                                __m256 norm_vec_t = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                norm_vec = _mm256_add_ps(eps, norm_vec);
                                norm_vec = _mm256_add_ps(norm_vec, norm_vec_t);

                                __m256 w4factor_vec = _mm256_mul_ps(w4_vec, twos);
                                w4factor_vec = _mm256_div_ps(w4factor_vec, norm_vec);

                                __m256 rot12_vec = _mm256_mul_ps(w0_vec, w1_vec);
                                __m256 rot13_vec = _mm256_mul_ps(w0_vec, w2_vec);
                                __m256 rot14_vec = _mm256_mul_ps(w0_vec, w3_vec);

                                __m256 k00_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s4_vec);
                                k00_vec = _mm256_fmsub_ps(half, norm_vec, k00_vec);
                                k00_vec = _mm256_mul_ps(k00_vec, w4factor_vec);

                                __m256 k11_vec = _mm256_add_ps(s2_vec, s4_vec);
                                k11_vec = _mm256_fmsub_ps(half, norm_vec, k11_vec);
                                k11_vec = _mm256_mul_ps(k11_vec, w4factor_vec);

                                __m256 k22_vec = _mm256_fmadd_ps(w2_vec, w2_vec, s2_vec);
                                k22_vec = _mm256_fmsub_ps(half, norm_vec, k22_vec);
                                k22_vec = _mm256_mul_ps(k22_vec, w4factor_vec);

                                __m256 k01_vec = _mm256_fmsub_ps(w1_vec, w2_vec, rot14_vec);
                                k01_vec = _mm256_mul_ps(k01_vec, w4factor_vec);

                                __m256 k10_vec = _mm256_fmadd_ps(w1_vec, w2_vec, rot14_vec);
                                k10_vec = _mm256_mul_ps(k10_vec, w4factor_vec);

                                __m256 k12_vec = _mm256_fmsub_ps(w2_vec, w3_vec, rot12_vec);
                                k12_vec = _mm256_mul_ps(k12_vec, w4factor_vec);

                                __m256 k21_vec = _mm256_fmadd_ps(w2_vec, w3_vec, rot12_vec);
                                k21_vec = _mm256_mul_ps(k21_vec, w4factor_vec);

                                __m256 k02_vec = _mm256_fmadd_ps(w1_vec, w3_vec, rot13_vec);
                                k02_vec = _mm256_mul_ps(k02_vec, w4factor_vec);

                                __m256 k20_vec = _mm256_fmsub_ps(w1_vec, w3_vec, rot13_vec);
                                k20_vec = _mm256_mul_ps(k20_vec, w4factor_vec);

                                // compute convolution values & accumulate
                                sum00_vec = _mm256_fmadd_ps(x00_vec, k00_vec, sum00_vec);
                                sum00_vec = _mm256_fmadd_ps(x01_vec, k01_vec, sum00_vec);
                                sum00_vec = _mm256_fmadd_ps(x02_vec, k02_vec, sum00_vec);
                                sum01_vec = _mm256_fmadd_ps(x00_vec, k10_vec, sum01_vec);
                                sum01_vec = _mm256_fmadd_ps(x01_vec, k11_vec, sum01_vec);
                                sum01_vec = _mm256_fmadd_ps(x02_vec, k12_vec, sum01_vec);
                                sum02_vec = _mm256_fmadd_ps(x00_vec, k20_vec, sum02_vec);
                                sum02_vec = _mm256_fmadd_ps(x01_vec, k21_vec, sum02_vec);
                                sum02_vec = _mm256_fmadd_ps(x02_vec, k22_vec, sum02_vec);

                                sum10_vec = _mm256_fmadd_ps(x10_vec, k00_vec, sum10_vec);
                                sum10_vec = _mm256_fmadd_ps(x11_vec, k01_vec, sum10_vec);
                                sum10_vec = _mm256_fmadd_ps(x12_vec, k02_vec, sum10_vec);
                                sum11_vec = _mm256_fmadd_ps(x10_vec, k10_vec, sum11_vec);
                                sum11_vec = _mm256_fmadd_ps(x11_vec, k11_vec, sum11_vec);
                                sum11_vec = _mm256_fmadd_ps(x12_vec, k12_vec, sum11_vec);
                                sum12_vec = _mm256_fmadd_ps(x10_vec, k20_vec, sum12_vec);
                                sum12_vec = _mm256_fmadd_ps(x11_vec, k21_vec, sum12_vec);
                                sum12_vec = _mm256_fmadd_ps(x12_vec, k22_vec, sum12_vec);

                                sum20_vec = _mm256_fmadd_ps(x20_vec, k00_vec, sum20_vec);
                                sum20_vec = _mm256_fmadd_ps(x21_vec, k01_vec, sum20_vec);
                                sum20_vec = _mm256_fmadd_ps(x22_vec, k02_vec, sum20_vec);
                                sum21_vec = _mm256_fmadd_ps(x20_vec, k10_vec, sum21_vec);
                                sum21_vec = _mm256_fmadd_ps(x21_vec, k11_vec, sum21_vec);
                                sum21_vec = _mm256_fmadd_ps(x22_vec, k12_vec, sum21_vec);
                                sum22_vec = _mm256_fmadd_ps(x20_vec, k20_vec, sum22_vec);
                                sum22_vec = _mm256_fmadd_ps(x21_vec, k21_vec, sum22_vec);
                                sum22_vec = _mm256_fmadd_ps(x22_vec, k22_vec, sum22_vec);

                                sum30_vec = _mm256_fmadd_ps(x30_vec, k00_vec, sum30_vec);
                                sum30_vec = _mm256_fmadd_ps(x31_vec, k01_vec, sum30_vec);
                                sum30_vec = _mm256_fmadd_ps(x32_vec, k02_vec, sum30_vec);
                                sum31_vec = _mm256_fmadd_ps(x30_vec, k10_vec, sum31_vec);
                                sum31_vec = _mm256_fmadd_ps(x31_vec, k11_vec, sum31_vec);
                                sum31_vec = _mm256_fmadd_ps(x32_vec, k12_vec, sum31_vec);
                                sum32_vec = _mm256_fmadd_ps(x30_vec, k20_vec, sum32_vec);
                                sum32_vec = _mm256_fmadd_ps(x31_vec, k21_vec, sum32_vec);
                                sum32_vec = _mm256_fmadd_ps(x32_vec, k22_vec, sum32_vec);
                            }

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
                                int base_x = ci * LI12N + li1 * LI2 * N + li2 * N;
                                int read_x_idx0 = (b + 0) * CI * LI12N + base_x;
                                int read_x_idx1 = (b + 1) * CI * LI12N + base_x;
                                int read_x_idx2 = (b + 2) * CI * LI12N + base_x;
                                int read_x_idx3 = (b + 3) * CI * LI12N + base_x;

                                float x00 = x_ptr[read_x_idx0 + 0];
                                float x01 = x_ptr[read_x_idx0 + 1];
                                float x02 = x_ptr[read_x_idx0 + 2];

                                float x10 = x_ptr[read_x_idx1 + 0];
                                float x11 = x_ptr[read_x_idx1 + 1];
                                float x12 = x_ptr[read_x_idx1 + 2];

                                float x20 = x_ptr[read_x_idx2 + 0];
                                float x21 = x_ptr[read_x_idx2 + 1];
                                float x22 = x_ptr[read_x_idx2 + 2];

                                float x30 = x_ptr[read_x_idx3 + 0];
                                float x31 = x_ptr[read_x_idx3 + 1];
                                float x32 = x_ptr[read_x_idx3 + 2];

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
                                sum00 += x00 * k00;
                                sum00 += x01 * k01;
                                sum00 += x02 * k02;
                                sum01 += x00 * k10;
                                sum01 += x01 * k11;
                                sum01 += x02 * k12;
                                sum02 += x00 * k20;
                                sum02 += x01 * k21;
                                sum02 += x02 * k22;

                                sum10 += x10 * k00;
                                sum10 += x11 * k01;
                                sum10 += x12 * k02;
                                sum11 += x10 * k10;
                                sum11 += x11 * k11;
                                sum11 += x12 * k12;
                                sum12 += x10 * k20;
                                sum12 += x11 * k21;
                                sum12 += x12 * k22;

                                sum20 += x20 * k00;
                                sum20 += x21 * k01;
                                sum20 += x22 * k02;
                                sum21 += x20 * k10;
                                sum21 += x21 * k11;
                                sum21 += x22 * k12;
                                sum22 += x20 * k20;
                                sum22 += x21 * k21;
                                sum22 += x22 * k22;

                                sum30 += x30 * k00;
                                sum30 += x31 * k01;
                                sum30 += x32 * k02;
                                sum31 += x30 * k10;
                                sum31 += x31 * k11;
                                sum31 += x32 * k12;
                                sum32 += x30 * k20;
                                sum32 += x31 * k21;
                                sum32 += x32 * k22;
                            }
                        }
                    }

                    // hadd: a0+a1, a2+a3, b0+b1, b2+b3, a4+a5, a6+a7, b4+b5, b6+b7
                    sum00_vec = _mm256_hadd_ps(sum00_vec, sum00_vec);
                    sum01_vec = _mm256_hadd_ps(sum01_vec, sum01_vec);
                    sum02_vec = _mm256_hadd_ps(sum02_vec, sum02_vec);

                    sum10_vec = _mm256_hadd_ps(sum10_vec, sum10_vec);
                    sum11_vec = _mm256_hadd_ps(sum11_vec, sum11_vec);
                    sum12_vec = _mm256_hadd_ps(sum12_vec, sum12_vec);

                    sum20_vec = _mm256_hadd_ps(sum20_vec, sum20_vec);
                    sum21_vec = _mm256_hadd_ps(sum21_vec, sum21_vec);
                    sum22_vec = _mm256_hadd_ps(sum22_vec, sum22_vec);

                    sum30_vec = _mm256_hadd_ps(sum30_vec, sum30_vec);
                    sum31_vec = _mm256_hadd_ps(sum31_vec, sum31_vec);
                    sum32_vec = _mm256_hadd_ps(sum32_vec, sum32_vec);

                    // final hadd to combine results
                    sum00_vec = _mm256_hadd_ps(sum00_vec, sum00_vec);
                    sum01_vec = _mm256_hadd_ps(sum01_vec, sum01_vec);
                    sum02_vec = _mm256_hadd_ps(sum02_vec, sum02_vec);

                    sum10_vec = _mm256_hadd_ps(sum10_vec, sum10_vec);
                    sum11_vec = _mm256_hadd_ps(sum11_vec, sum11_vec);
                    sum12_vec = _mm256_hadd_ps(sum12_vec, sum12_vec);

                    sum20_vec = _mm256_hadd_ps(sum20_vec, sum20_vec);
                    sum21_vec = _mm256_hadd_ps(sum21_vec, sum21_vec);
                    sum22_vec = _mm256_hadd_ps(sum22_vec, sum22_vec);

                    sum30_vec = _mm256_hadd_ps(sum30_vec, sum30_vec);
                    sum31_vec = _mm256_hadd_ps(sum31_vec, sum31_vec);
                    sum32_vec = _mm256_hadd_ps(sum32_vec, sum32_vec);

                    // extract results
                    sum00 += sum00_vec[0] + sum00_vec[4];
                    sum01 += sum01_vec[0] + sum01_vec[4];
                    sum02 += sum02_vec[0] + sum02_vec[4];

                    sum10 += sum10_vec[0] + sum10_vec[4];
                    sum11 += sum11_vec[0] + sum11_vec[4];
                    sum12 += sum12_vec[0] + sum12_vec[4];

                    sum20 += sum20_vec[0] + sum20_vec[4];
                    sum21 += sum21_vec[0] + sum21_vec[4];
                    sum22 += sum22_vec[0] + sum22_vec[4];

                    sum30 += sum30_vec[0] + sum30_vec[4];
                    sum31 += sum31_vec[0] + sum31_vec[4];
                    sum32 += sum32_vec[0] + sum32_vec[4];

                    int write_base = co * LO12N + lo1 * LO2 * N + lo2 * N;
                    int write_idx0 = (b + 0) * CO * LO12N + write_base;
                    int write_idx1 = (b + 1) * CO * LO12N + write_base;
                    int write_idx2 = (b + 2) * CO * LO12N + write_base;
                    int write_idx3 = (b + 3) * CO * LO12N + write_base;

                    out_ptr[write_idx0 + 0] = sum00;
                    out_ptr[write_idx0 + 1] = sum01;
                    out_ptr[write_idx0 + 2] = sum02;

                    out_ptr[write_idx1 + 0] = sum10;
                    out_ptr[write_idx1 + 1] = sum11;
                    out_ptr[write_idx1 + 2] = sum12;

                    out_ptr[write_idx2 + 0] = sum20;
                    out_ptr[write_idx2 + 1] = sum21;
                    out_ptr[write_idx2 + 2] = sum22;

                    out_ptr[write_idx3 + 0] = sum30;
                    out_ptr[write_idx3 + 1] = sum31;
                    out_ptr[write_idx3 + 2] = sum32;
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
                    __m256 sum00_vec = _mm256_setzero_ps();
                    __m256 sum01_vec = _mm256_setzero_ps();
                    __m256 sum02_vec = _mm256_setzero_ps();
                    __m256 sum10_vec = _mm256_setzero_ps();
                    __m256 sum11_vec = _mm256_setzero_ps();
                    __m256 sum12_vec = _mm256_setzero_ps();
                    __m256 sum20_vec = _mm256_setzero_ps();
                    __m256 sum21_vec = _mm256_setzero_ps();
                    __m256 sum22_vec = _mm256_setzero_ps();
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

                            int k2 = k2_min;
                            for (; k2 <= k2_max - 7; k2 += 8) {
                                // gather input values into arrays & registers
                                int read_x_idx = b * CI * LI12N + ci * LI12N + li1 * LI2 * N + base2 * N;
                                __m256i idx = _mm256_setr_epi32(
                                    read_x_idx + (k2 + 0) * dilation2 * N,
                                    read_x_idx + (k2 + 1) * dilation2 * N,
                                    read_x_idx + (k2 + 2) * dilation2 * N,
                                    read_x_idx + (k2 + 3) * dilation2 * N,
                                    read_x_idx + (k2 + 4) * dilation2 * N,
                                    read_x_idx + (k2 + 5) * dilation2 * N,
                                    read_x_idx + (k2 + 6) * dilation2 * N,
                                    read_x_idx + (k2 + 7) * dilation2 * N
                                );
                                __m256 x0_vec = _mm256_i32gather_ps(x_ptr, idx, 4);
                                __m256 x1_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx, off1), 4);
                                __m256 x2_vec = _mm256_i32gather_ps(x_ptr, _mm256_add_epi32(idx, off2), 4);
                                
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
    _clifford_g3_conv_2d_vectorized_4b(B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2,
                                       padding1, padding2, dilation1, dilation2, groups, x_ptr,
                                       w_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string, f_signature_clifford_g3_conv_2d_forward> map_clifford_g3_conv_2d_forward = {
    {"baseline", _clifford_g3_conv_2d_forward_baseline},
    {"first_optimization", _clifford_g3_conv_2d_forward_first_optimization},
    {"2b", _clifford_g3_conv_2d_forward_2b},
    {"vectorized", _clifford_g3_conv_2d_vectorized},
    {"vectorized_4b", _clifford_g3_conv_2d_vectorized_4b},
    {"vectorized_4b_loads", _clifford_g3_conv_2d_vectorized_4b_loads},
};

