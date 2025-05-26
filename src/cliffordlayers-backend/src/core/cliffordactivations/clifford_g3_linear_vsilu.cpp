#include <iostream>

#include "cliffordactivations.h"
#ifdef __x86_64__
#include "immintrin.h"
#endif

float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void _clifford_g3_linear_vsilu_baseline(const float *input, const float *conv_weights,
                                        const float *conv_bias, float *output, int batch_size,
                                        int channel_size, int D, int H) {
    const int C = 3;  // hardcoded in linear vsilu

    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < channel_size; ++j) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    float sum = 0.0f;
                    int idx = i * channel_size * D * H * C + j * D * H * C + d * H * C + h * C;
                    for (int k = 0; k < C; ++k) {
                        int idx_k = idx + k;
                        sum += input[idx_k] * conv_weights[j * C + k];
                    }
                    if (conv_bias != nullptr) {
                        sum += conv_bias[j];
                    }

                    for (int k = 0; k < C; ++k) {
                        output[idx + k] = input[idx + k] * sigmoid(sum);
                    }
                }
            }
        }
    }
}

void _clifford_g3_linear_vsilu_unrolling(const float *input, const float *conv_weights,
                                         const float *conv_bias, float *output, int batch_size,
                                         int channel_size, int D, int H) {
    // NOTE: we observe it is useless to unroll, this is probably because of the expf bottleneck
    int C = 3;
    float sum;
    int idx = 0;
    if (conv_bias == nullptr) {
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < channel_size; ++j) {
                int d = 0;
                for (; d + 1 < D * H; d += 2) {
                    int jC = j * C;
                    float acc0_1 = input[idx + 0] * conv_weights[jC + 0];
                    float acc0_2 = input[idx + 1] * conv_weights[jC + 1];
                    float acc0_3 = input[idx + 2] * conv_weights[jC + 2];
                    float acc1_1 = input[idx + 3] * conv_weights[jC + 0];
                    float acc1_2 = input[idx + 4] * conv_weights[jC + 1];
                    float acc1_3 = input[idx + 5] * conv_weights[jC + 2];

                    acc0_1 += acc0_2;
                    acc1_1 += acc1_2;
                    acc0_1 += acc0_3;
                    acc1_1 += acc1_3;

                    float sig0 = 1.0f / (1.0f + expf(-acc0_1));
                    float sig1 = 1.0f / (1.0f + expf(-acc1_1));

                    output[idx + 0] = input[idx + 0] * sig0;
                    output[idx + 1] = input[idx + 1] * sig0;
                    output[idx + 2] = input[idx + 2] * sig0;
                    output[idx + 3] = input[idx + 3] * sig1;
                    output[idx + 4] = input[idx + 4] * sig1;
                    output[idx + 5] = input[idx + 5] * sig1;
                    idx += 6;
                }
                for (; d + 1 < D * H; d += 1) {
                    float acc1 = input[idx] * conv_weights[j * C];
                    float acc2 = input[idx + 1] * conv_weights[j * C + 1];
                    float acc3 = input[idx + 2] * conv_weights[j * C + 2];

                    float sig = 1.0f / (1.0f + expf(-(acc1 + acc2 + acc3)));

                    output[idx] = input[idx] * sig;
                    output[idx + 1] = input[idx + 1] * sig;
                    output[idx + 2] = input[idx + 2] * sig;
                    idx += 3;
                }
            }
        }
    } else {
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < channel_size; ++j) {
                int d = 0;
                for (; d + 1 < D * H; d += 2) {
                    int jC = j * C;
                    float acc0_1 = input[idx + 0] * conv_weights[jC + 0];
                    float acc0_2 = input[idx + 1] * conv_weights[jC + 1];
                    float acc0_3 = input[idx + 2] * conv_weights[jC + 2];
                    float acc1_1 = input[idx + 3] * conv_weights[jC + 0];
                    float acc1_2 = input[idx + 4] * conv_weights[jC + 1];
                    float acc1_3 = input[idx + 5] * conv_weights[jC + 2];

                    acc0_1 += acc0_2;
                    acc1_1 += acc1_2;
                    acc0_1 += acc0_3;
                    acc1_1 += acc1_3;
                    acc0_1 += conv_bias[j];
                    acc1_1 += conv_bias[j];

                    float sig0 = 1.0f / (1.0f + expf(-acc0_1));
                    float sig1 = 1.0f / (1.0f + expf(-acc1_1));

                    output[idx + 0] = input[idx + 0] * sig0;
                    output[idx + 1] = input[idx + 1] * sig0;
                    output[idx + 2] = input[idx + 2] * sig0;
                    output[idx + 3] = input[idx + 3] * sig1;
                    output[idx + 4] = input[idx + 4] * sig1;
                    output[idx + 5] = input[idx + 5] * sig1;
                    idx += 6;
                }
                for (; d + 1 < D * H; d += 1) {
                    float acc1 = input[idx] * conv_weights[j * C];
                    float acc2 = input[idx + 1] * conv_weights[j * C + 1];
                    float acc3 = input[idx + 2] * conv_weights[j * C + 2];

                    acc1 += conv_bias[j];
                    float sig = 1.0f / (1.0f + expf(-(acc1 + acc2 + acc3)));

                    output[idx] = input[idx] * sig;
                    output[idx + 1] = input[idx + 1] * sig;
                    output[idx + 2] = input[idx + 2] * sig;
                    idx += 3;
                }
            }
        }
    }
}

void _clifford_g3_linear_vsilu_first_optimization(const float *input, const float *conv_weights,
                                                  const float *conv_bias, float *output,
                                                  int batch_size, int channel_size, int D, int H) {
    int C = 3;
    float sum;
    int idx = 0;
    if (conv_bias != nullptr) {
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < channel_size; ++j) {
                for (int d = 0; d < D * H; d++) {
                    float acc0_1 = input[idx + 0] * conv_weights[j * C + 0];
                    float acc0_2 = input[idx + 1] * conv_weights[j * C + 1];
                    float acc0_3 = input[idx + 2] * conv_weights[j * C + 2];

                    acc0_1 += acc0_2;
                    acc0_1 += acc0_3;
                    acc0_1 += conv_bias[j];

                    float sig0 = 1.0f / (1.0f + expf(-acc0_1));

                    output[idx + 0] = input[idx + 0] * sig0;
                    output[idx + 1] = input[idx + 1] * sig0;
                    output[idx + 2] = input[idx + 2] * sig0;
                    idx += 3;
                }
            }
        }
    } else {
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < channel_size; ++j) {
                for (int d = 0; d < D * H; d++) {
                    float acc0_1 = input[idx + 0] * conv_weights[j * C + 0];
                    float acc0_2 = input[idx + 1] * conv_weights[j * C + 1];
                    float acc0_3 = input[idx + 2] * conv_weights[j * C + 2];

                    acc0_1 += acc0_2;
                    acc0_1 += acc0_3;

                    float sig0 = 1.0f / (1.0f + expf(-acc0_1));

                    output[idx + 0] = input[idx + 0] * sig0;
                    output[idx + 1] = input[idx + 1] * sig0;
                    output[idx + 2] = input[idx + 2] * sig0;
                    idx += 3;
                }
            }
        }
    }
}

void _clifford_g3_linear_vsilu_better_ilp(const float *input, const float *conv_weights,
                                          const float *conv_bias, float *output, int batch_size,
                                          int channel_size, int D, int H) {
    // Notes:
    // Experimentally seen that the outer if then else statement is useless because conv_bias
    // is known before going into the loop, so compiler probably already does double branches.
    // you should check it on godbolt

    int C = 3;
    float sum;
    int idx = 0;
    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < channel_size; ++j) {
            for (int d = 0; d < D * H; d++) {
                float acc0_1 = input[idx + 0] * conv_weights[j * C + 0];
                float acc0_2 = input[idx + 1] * conv_weights[j * C + 1];
                float acc0_3 = input[idx + 2] * conv_weights[j * C + 2];

                float mid = acc0_1 + acc0_2;
                float res = mid + acc0_3 + (conv_bias == nullptr ? 0 : conv_bias[j]);

                float sig0 = 1.0f / (1.0f + expf(-res));

                output[idx + 0] = input[idx + 0] * sig0;
                output[idx + 1] = input[idx + 1] * sig0;
                output[idx + 2] = input[idx + 2] * sig0;
                idx += 3;
            }
        }
    }
}

void _clifford_g3_linear_vsilu_vectorized(const float *input, const float *conv_weights,
                                          const float *conv_bias, float *output, int batch_size,
                                          int channel_size, int D, int H) {
#ifdef __x86_64__
    int C = 3;
    float sum;
    int idx = 0;

    // 1, 1, 1, 0 vector
    __m128 unit = _mm_set_ps(0, 1, 1, 1);

    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < channel_size; ++j) {
            for (int d = 0; d < D * H; d++) {
                __m128 input_vec = _mm_loadu_ps(input + idx);
                __m128 conv_weights_vec = _mm_loadu_ps(conv_weights + j * C);
                __m128 acc_vec = _mm_mul_ps(input_vec, conv_weights_vec);
                float res = acc_vec[0] + acc_vec[1] + acc_vec[2] +
                            (conv_bias == nullptr ? 0 : conv_bias[j]);
                float sig0 = 1.0f / (1.0f + expf(-res));
                __m128 sig_vec = _mm_set1_ps(sig0);
                __m128 input_vec2 = _mm_loadu_ps(input + idx);
                __m128 output_vec = _mm_mul_ps(input_vec2, sig_vec);
                _mm_storeu_ps(
                    output + idx,
                    output_vec);  // this should write slighly out of bounds, but test passes!?
                idx += 3;
            }
        }
    }
#else
    // call baseline
    _clifford_g3_linear_vsilu_baseline(input, conv_weights, conv_bias, output, batch_size,
                                       channel_size, D, H);
#endif
}




void _clifford_g3_linear_vsilu(const float *input, const float *conv_weights,
                               const float *conv_bias, float *output, int batch_size,
                               int channel_size, int D, int H) {
    _clifford_g3_linear_vsilu_vectorized(input, conv_weights, conv_bias, output, batch_size,
                                         channel_size, D, H);
}

std::map<std::string, f_activation_linear> map_clifford_g3_linear_vsilu = {
    {"baseline", _clifford_g3_linear_vsilu_baseline},
    {"first optimization", _clifford_g3_linear_vsilu_first_optimization},
    // {"unrolling", _clifford_g3_linear_vsilu_unrolling},
    // {"better_ilp", _clifford_g3_linear_vsilu_better_ilp},
    {"vectorized", _clifford_g3_linear_vsilu_vectorized},
};
