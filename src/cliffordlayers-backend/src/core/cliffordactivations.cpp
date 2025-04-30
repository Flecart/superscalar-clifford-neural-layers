#include "cliffordactivations.h"

#include <math.h>

// expf is considered 12 FLOPS
// FLOPS = 1 (division) + 1 (addition) + 12 (expf) = 14
inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// FLOP = 14 (sigmoid) * length
inline void sigmoid_elementwise(const float *input, float *const output, const int length) {
    for (long long i = 0; i < length; ++i) {
        output[i] = sigmoid(input[i]);
    }
}

// FLOP =  ( last_dim_size* outer_elements )= total_element  (the addition)
void sum_last_dim_keepdim(const float *input, int total_elements, int last_dim_size, float* output) {
    long long outer_elements = total_elements / last_dim_size;

    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }

        // this can be easily optimized later, for now this is easy to handle
        // broadcast.
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = current_sum;
        }
    }

}

// FLOP = last_dim_size* outer_elements (addition) + outer_elements (div)
// = total_element +total_element/last_dim_size
void mean_last_dim_keepdim(const float *input, int total_elements, int last_dim_size,float* output) {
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

}

// FLOP = total_element *  16  (14 for the sig)
void _clifford_g3_sum_vsilu(const float *input, float *output, int total_elements,
                            int last_dim_size) {

    sum_last_dim_keepdim(input, total_elements, last_dim_size, output);
    sigmoid_elementwise(output, output, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] *= input[i] ;
    }
}

// FLOP = total_element  *2 +total_element/last_dim_size + total_element * 14
// total_element  *16 +total_element/last_dim_size
void _clifford_g3_mean_vsilu(const float *input, float *output, int total_elements,
                             int last_dim_size) {
    mean_last_dim_keepdim(input, total_elements, last_dim_size,output);

    sigmoid_elementwise(output, output, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i]* = input[i] ;
    }
}

// FLOP  = batch_size*channel_size*D*H *C  * (3 + 14)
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
