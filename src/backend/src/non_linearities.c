#include <stdbool.h>


#include <math.h>
#include <cstddef>

/**
 * @brief Computes the softmax function for a single vector input.
 * 
 * @param input 1D array of dimension (len)
 * @param output 1D array of dimension (len)
 * @param len Length of the input vector
 */
void softmax(float *input, float *output, int len) {
    double expsum = 0;

    for (int i = 0; i < len; i++) {
        expsum += exp(input[i]);
    }

    for (int i = 0; i < len; i++) {
        output[i] = exp(input[i]) / expsum;
    }
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

inline void sigmoid_elementwise(const float* input, float* const output, const int length) {
    for (long long i = 0; i < length; ++i) {
        output[i] = sigmoid(input[i]);
    }
}

float* sum_last_dim_keepdim(const float* input, int total_elements, int last_dim_size) {
    float* output = (float*)aligned_alloc(64, total_elements * sizeof(float));
    if (!output) return 0;
    long long outer_elements = total_elements / last_dim_size;

    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }

        // this can be easily optimized later, for now this is easy to handle broadcast.
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = current_sum;
        }
    }

    return output;
}


float* mean_last_dim_keepdim(const float* input, int total_elements, int last_dim_size) {
    float* output = (float*)aligned_alloc(64, total_elements * sizeof(float));
    if (!output) return 0;
    long long outer_elements = total_elements / last_dim_size;

    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }

        float mean = current_sum / last_dim_size;
        // this can be easily optimized later, for now this is easy to handle broadcast.
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = mean;
        }
    }

    return output;
}


/**
 * @brief Computes clifford g3 sum vsilu of gcan.py 393
 * 
 * @param input 1D array of dimension (batch_size, vector_dim)
 * @param output 1D array of dimension (batch_size, vector_dim)
 * @param batch_size Number of samples
 * @param vector_dim Dimension of the input vector
 * @return true on success, false on failure
 */
bool clifford_g3_sum_vsilu(float *input, float *output, int total_elements, int last_dim_size) {

    float *sum = sum_last_dim_keepdim(input, total_elements, last_dim_size);
    if (!sum) return false;

    sigmoid_elementwise(sum, sum, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] = input[i] * sum[i];
    }

    free(sum);

    return true;
}

bool clifford_g3_mean_vsilu(float *input, float *output, int total_elements, int last_dim_size) {

    float *mean = mean_last_dim_keepdim(input, total_elements, last_dim_size);
    if (!mean) return false;

    sigmoid_elementwise(mean, mean, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] = input[i] * mean[i];
    }

    free(mean);

    return true;
}