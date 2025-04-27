#include "cliffordactivations.h"

#include <math.h>

inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

inline void sigmoid_elementwise(const float *input, float *const output, const int length) {
    for (long long i = 0; i < length; ++i) {
        output[i] = sigmoid(input[i]);
    }
}

float *sum_last_dim_keepdim(const float *input, int total_elements, int last_dim_size) {
    float *output = (float *)aligned_alloc(64, total_elements * sizeof(float));
    if (!output) return 0;
    long long outer_elements = total_elements / last_dim_size;

    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dn im_size; ++j) {
            current_sum += input[input_base_idx + j];
        }

        // this can be easily optimized later, for now this is easy to handle
        // broadcast.
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = current_sum;
        }
    }

    return output;
}

float *mean_last_dim_keepdim(const float *input, int total_elements, int last_dim_size) {
    float *output = (float *)aligned_alloc(64, total_elements * sizeof(float));
    if (!output) return 0;
    long long outer_elements = total_elements / last_dim_size;

    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }

        float mean = current_sum / last_dim_size;
        // this can be easily optimized later, for now this is easy to handle
        // broadcast.
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = mean;
        }
    }

    return output;
}

void _clifford_g3_sum_vsilu(const float *input, float *output, int total_elements,
                            int last_dim_size) {
    float *sum = sum_last_dim_keepdim(input, total_elements, last_dim_size);

    sigmoid_elementwise(sum, sum, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] = input[i] * sum[i];
    }

    free(sum);
}

void _clifford_g3_mean_vsilu(const float *input, float *output, int total_elements,
                             int last_dim_size) {
    float *mean = mean_last_dim_keepdim(input, total_elements, last_dim_size);

    sigmoid_elementwise(mean, mean, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] = input[i] * mean[i];
    }

    free(mean);
}

void _clifford_g3_linear_vsilu(const float *input, const float *conv_weights,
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
