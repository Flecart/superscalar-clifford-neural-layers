#include "cliffordactivations.h"

void _clifford_g3_sum_vsilu_first_optimization(const float *input, float *output,
                                               int total_elements, int last_dim_size) {
    long long outer_elements = total_elements / last_dim_size;
    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }
        float sigmoid = 1.0f / (1.0f + expf(-current_sum));
        for (int i = 0; i < last_dim_size; ++i) {
            output[input_base_idx + i] = sigmoid * input[input_base_idx + i];
        }
    }
}

inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

inline void sigmoid_elementwise(const float *input, float *const output, const int length) {
    for (long long i = 0; i < length; ++i) {
        output[i] = sigmoid(input[i]);
    }
}

void sum_last_dim_keepdim(const float *input, int total_elements, int last_dim_size,
                          float *output) {
    long long outer_elements = total_elements / last_dim_size;
    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = current_sum;
        }
    }
}

void _clifford_g3_sum_vsilu_baseline(const float *input, float *output, int total_elements,
                                     int last_dim_size) {
    sum_last_dim_keepdim(input, total_elements, last_dim_size, output);
    sigmoid_elementwise(output, output, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] *= input[i];
    }
}

void _clifford_g3_sum_vsilu(const float *input, float *output, int total_elements,
                            int last_dim_size) {
    _clifford_g3_sum_vsilu_first_optimization(input, output, total_elements, last_dim_size);
}

std::map<std::string, f_activation> map_clifford_g3_sum_vsilu = {
    {"baseline", _clifford_g3_sum_vsilu_baseline},
    {"first optimization", _clifford_g3_sum_vsilu_first_optimization}};
