#include "cliffordactivations.h"

void _clifford_g3_mean_vsilu_unrooling(const float *input, float *output,
                                                int total_elements, int last_dim_size) {
    long long outer_elements = total_elements / last_dim_size;
    for (long long i = 0; i < outer_elements; ++i) {
        long long input_base_idx = i * last_dim_size;
        int j = 0;
        float acc0 = 0;
        float acc1 = 0;
        float acc2 = 0;
        float acc3 = 0;
        for (; j+3 < last_dim_size; j+=4) {
            acc0 += input[input_base_idx + j + 0];
            acc1 += input[input_base_idx + j + 1];
            acc2 += input[input_base_idx + j + 2];
            acc3 += input[input_base_idx + j + 3];
        }
        for (; j < last_dim_size; j++) {
            acc0 += input[input_base_idx + j];
        }
        acc0 += acc1;
        acc2 += acc3;
        acc0 += acc2;
        float mean = acc0 / last_dim_size;
        float sigmoid = 1.0f / (1.0f + expf(-mean));
        j = 0;
        for (; j+3 < last_dim_size; j+=4) {
            output[input_base_idx + j + 0] = sigmoid * input[input_base_idx + j + 0];
            output[input_base_idx + j + 1] = sigmoid * input[input_base_idx + j + 1];
            output[input_base_idx + j + 2] = sigmoid * input[input_base_idx + j + 2];
            output[input_base_idx + j + 3] = sigmoid * input[input_base_idx + j + 3];
        }
        for (; j < last_dim_size; ++j) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
}
void _clifford_g3_mean_vsilu_first_optimization(const float *input, float *output,
                                                int total_elements, int last_dim_size) {
    long long outer_elements = total_elements / last_dim_size;
    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }
        float mean = current_sum / last_dim_size;
        float sigmoid = 1.0f / (1.0f + expf(-mean));
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
}

inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

inline void sigmoid_elementwise(const float *input, float *const output, const int length) {
    for (long long i = 0; i < length; ++i) {
        output[i] = sigmoid(input[i]);
    }
}

void mean_last_dim_keepdim(const float *input, int total_elements, int last_dim_size,
                           float *output) {
    long long outer_elements = total_elements / last_dim_size;
    for (long long i = 0; i < outer_elements; ++i) {
        float current_sum = 0.0f;
        long long input_base_idx = i * last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            current_sum += input[input_base_idx + j];
        }

        float mean = current_sum / last_dim_size;
        for (int j = 0; j < last_dim_size; ++j) {
            output[input_base_idx + j] = mean;
        }
    }
}

void _clifford_g3_mean_vsilu_baseline(const float *input, float *output, int total_elements,
                                      int last_dim_size) {
    mean_last_dim_keepdim(input, total_elements, last_dim_size, output);
    sigmoid_elementwise(output, output, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] *= input[i];
    }
}

void _clifford_g3_mean_vsilu(const float *input, float *output, int total_elements,
                             int last_dim_size) {
    _clifford_g3_mean_vsilu_unrooling(input, output, total_elements, last_dim_size);
}
std::map<std::string, f_activation> map_clifford_g3_mean_vsilu = {
    {"baseline", _clifford_g3_mean_vsilu_baseline},
    {"first optimization", _clifford_g3_mean_vsilu_first_optimization},
    {"unrolling",_clifford_g3_mean_vsilu_unrooling}

};
