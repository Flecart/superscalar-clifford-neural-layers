#include "cliffordactivations.h"

#ifdef __x86_64__
#include "immintrin.h"
#endif

void _clifford_g3_sum_vsilu_unrolling(const float *input, float *output, int total_elements,
                                      int last_dim_size) {
    long long outer_elements = total_elements / last_dim_size;
    for (long long i = 0; i < outer_elements; ++i) {
        float acc1, acc2, acc3, acc4;
        acc3 = acc4 = acc1 = acc2 = 0.0f;
        long long input_base_idx = i * last_dim_size;
        int j = 0;
        for (; j + 3 < last_dim_size; j += 4) {
            acc1 += input[input_base_idx + j];
            acc2 += input[input_base_idx + j + 1];
            acc3 += input[input_base_idx + j + 2];
            acc4 += input[input_base_idx + j + 3];
        }
        for (; j < last_dim_size; j += 1) {
            acc1 += input[input_base_idx + j];
        }
        acc1 += acc2;
        acc3 += acc4;
        float sigmoid = 1.0f / (1.0f + expf(-(acc1 + acc3)));
        j = 0;
        for (; j + 3 < last_dim_size; j += 4) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
            output[input_base_idx + j + 1] = sigmoid * input[input_base_idx + j + 1];
            output[input_base_idx + j + 2] = sigmoid * input[input_base_idx + j + 2];
            output[input_base_idx + j + 3] = sigmoid * input[input_base_idx + j + 3];
        }
        for (; j < last_dim_size; j += 1) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
}

void _clifford_g3_sum_vsilu_vectorized(const float *input, float *output, int total_elements,
                                       int last_dim_size) {
#ifdef __x86_64__
    long long outer_elements = total_elements / last_dim_size;
    __m128 zeros = _mm_setzero_ps();
    for (long long i = 0; i < outer_elements; ++i) {
        long long input_base_idx = i * last_dim_size;
        int j = 0;
        __m128 acc0 = zeros;
        for (; j + 3 < last_dim_size; j += 4) {
            __m128 input_vec = _mm_load_ps(input + input_base_idx + j);
            acc0 = _mm_add_ps(acc0, input_vec);
        }
        float res = 0;
        for (; j < last_dim_size; j++) {
            res += input[input_base_idx + j];
        }
        acc0 = _mm_hadd_ps(acc0, acc0);
        res += acc0[0] + acc0[1];
        float sigmoid = 1.0f / (1.0f + expf(-res));
        j = 0;
        __m128 sigmoid_vec = _mm_set1_ps(sigmoid);
        for (; j + 3 < last_dim_size; j += 4) {
            __m128 input_vec = _mm_load_ps(input + input_base_idx + j);
            __m128 output_vec = _mm_mul_ps(input_vec, sigmoid_vec);
            _mm_store_ps(output + input_base_idx + j, output_vec);
        }
        for (; j < last_dim_size; ++j) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
#else
    _clifford_g3_sum_vsilu_unrolling(input, output, total_elements, last_dim_size);
#endif
}

void _clifford_g3_sum_vsilu_vectorized_8(const float *input, float *output, int total_elements,
                                         int last_dim_size) {
#ifdef __x86_64__
    long long outer_elements = total_elements / last_dim_size;
    __m256 zeros = _mm256_setzero_ps();
    for (long long i = 0; i < outer_elements; ++i) {
        long long input_base_idx = i * last_dim_size;
        int j = 0;
        __m256 acc0 = zeros;
        for (; j < last_dim_size - 7; j += 8) {
            __m256 input_vec = _mm256_load_ps(input + input_base_idx + j);
            acc0 = _mm256_add_ps(acc0, input_vec);
        }
        float res = 0;
        for (; j < last_dim_size; j++) {
            res += input[input_base_idx + j];
        }
        acc0 = _mm256_hadd_ps(acc0, acc0);
        res += acc0[0] + acc0[1];
        float sigmoid = 1.0f / (1.0f + expf(-res));
        j = 0;
        __m256 sigmoid_vec = _mm256_set1_ps(sigmoid);
        for (; j < last_dim_size - 7; j += 8) {
            __m256 input_vec = _mm256_load_ps(input + input_base_idx + j);
            __m256 output_vec = _mm256_mul_ps(input_vec, sigmoid_vec);
            _mm256_store_ps(output + input_base_idx + j, output_vec);
        }
        for (; j < last_dim_size; ++j) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
#else
    _clifford_g3_sum_vsilu_unrolling(input, output, total_elements, last_dim_size);
#endif
}

void _clifford_g3_sum_vsilu_vectorized_16(const float *input, float *output, int total_elements,
                                          int last_dim_size) {
#ifdef AVX512
    long long outer_elements = total_elements / last_dim_size;
    __m512 zeros = _mm512_setzero_ps();
    for (long long i = 0; i < outer_elements; ++i) {
        long long input_base_idx = i * last_dim_size;
        int j = 0;
        __m512 acc0 = zeros;
        for (; j + 3 < last_dim_size; j += 16) {
            __m512 input_vec = _mm512_load_ps(input + input_base_idx + j);
            acc0 = _mm512_add_ps(acc0, input_vec);
        }
        float res = 0;
        for (; j < last_dim_size; j++) {
            res += input[input_base_idx + j];
        }
        __m256 acc1 = _mm512_extractf32x8_ps(acc0, 1);
        __m256 acc2 = _mm512_extractf32x8_ps(acc0, 0);
        __m256 new_acc = _mm256_add_ps(acc1, acc2);
        new_acc = _mm256_hadd_ps(new_acc, new_acc);
        res += new_acc[0] + new_acc[1];
        float sigmoid = 1.0f / (1.0f + expf(-res));
        j = 0;

        __m512 sigmoid_vec = _mm512_set1_ps(sigmoid);
        for (; j + 3 < last_dim_size; j += 16) {
            __m512 input_vec = _mm512_load_ps(input + input_base_idx + j);
            __m512 output_vec = _mm512_mul_ps(input_vec, sigmoid_vec);
            _mm512_store_ps(output + input_base_idx + j, output_vec);
        }
        for (; j < last_dim_size; ++j) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
#else
    _clifford_g3_sum_vsilu_unrolling(input, output, total_elements, last_dim_size);
#endif
}

void _clifford_g3_sum_vsilu_vectorized_8_unrolled(const float *input, float *output,
                                                  int total_elements, int last_dim_size) {
#ifdef __x86_64__
    long long outer_elements = total_elements / last_dim_size;
    __m256 zeros = _mm256_setzero_ps();
    for (long long i = 0; i < outer_elements; ++i) {
        long long input_base_idx = i * last_dim_size;
        int j = 0;
        __m256 acc0 = zeros;
        __m256 acc1 = zeros;
        __m256 acc2 = zeros;
        __m256 acc3 = zeros;
        for (; j < last_dim_size - 31; j += 32) {
            __m256 input_vec = _mm256_load_ps(input + input_base_idx + j);
            __m256 input_vec2 = _mm256_load_ps(input + input_base_idx + j + 8);
            __m256 input_vec3 = _mm256_load_ps(input + input_base_idx + j + 16);
            __m256 input_vec4 = _mm256_load_ps(input + input_base_idx + j + 24);
            acc0 = _mm256_add_ps(acc0, input_vec);
            acc1 = _mm256_add_ps(acc1, input_vec2);
            acc2 = _mm256_add_ps(acc2, input_vec3);
            acc3 = _mm256_add_ps(acc3, input_vec4);
        }

        for (; j < last_dim_size - 7; j += 8) {
            __m256 input_vec = _mm256_load_ps(input + input_base_idx + j);
            acc0 = _mm256_add_ps(acc0, input_vec);
        }

        acc0 = _mm256_add_ps(acc0, acc1);
        acc2 = _mm256_add_ps(acc2, acc3);
        acc0 = _mm256_add_ps(acc0, acc2);
        acc0 = _mm256_hadd_ps(acc0, acc0);

        float res = 0;
        for (; j < last_dim_size; j++) {
            res += input[input_base_idx + j];
        }
        res += acc0[0] + acc0[1] + acc0[2] + acc0[3];
        float sigmoid = 1.0f / (1.0f + expf(-res));
        j = 0;
        __m256 sigmoid_vec = _mm256_set1_ps(sigmoid);

        for (; j < last_dim_size - 31; j += 32) {
            __m256 input_vec = _mm256_load_ps(input + input_base_idx + j);
            __m256 input_vec2 = _mm256_load_ps(input + input_base_idx + j + 8);
            __m256 input_vec3 = _mm256_load_ps(input + input_base_idx + j + 16);
            __m256 input_vec4 = _mm256_load_ps(input + input_base_idx + j + 24);
            __m256 output_vec = _mm256_mul_ps(input_vec, sigmoid_vec);
            __m256 output_vec2 = _mm256_mul_ps(input_vec2, sigmoid_vec);
            __m256 output_vec3 = _mm256_mul_ps(input_vec3, sigmoid_vec);
            __m256 output_vec4 = _mm256_mul_ps(input_vec4, sigmoid_vec);
            _mm256_store_ps(output + input_base_idx + j, output_vec);
            _mm256_store_ps(output + input_base_idx + j + 8, output_vec2);
            _mm256_store_ps(output + input_base_idx + j + 16, output_vec3);
            _mm256_store_ps(output + input_base_idx + j + 24, output_vec4);
        }

        for (; j < last_dim_size - 7; j += 8) {
            __m256 input_vec = _mm256_load_ps(input + input_base_idx + j);
            __m256 output_vec = _mm256_mul_ps(input_vec, sigmoid_vec);
            _mm256_store_ps(output + input_base_idx + j, output_vec);
        }
        for (; j < last_dim_size; ++j) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
#else
    _clifford_g3_sum_vsilu_unrolling(input, output, total_elements, last_dim_size);
#endif
}

void _clifford_g3_sum_vsilu_vectorized_unrolled(const float *input, float *output,
                                                int total_elements, int last_dim_size) {
#ifdef __x86_64__
    long long outer_elements = total_elements / last_dim_size;
    __m128 zeros = _mm_setzero_ps();
    for (long long i = 0; i < outer_elements; ++i) {
        long long input_base_idx = i * last_dim_size;
        int j = 0;
        __m128 acc0 = zeros;
        __m128 acc1 = zeros;
        __m128 acc2 = zeros;
        __m128 acc3 = zeros;
        for (; j < last_dim_size - 15; j += 16) {
            __m128 input_vec = _mm_load_ps(input + input_base_idx + j);
            __m128 input_vec2 = _mm_load_ps(input + input_base_idx + j + 4);
            __m128 input_vec3 = _mm_load_ps(input + input_base_idx + j + 8);
            __m128 input_vec4 = _mm_load_ps(input + input_base_idx + j + 12);
            acc0 = _mm_add_ps(acc0, input_vec);
            acc1 = _mm_add_ps(acc1, input_vec2);
            acc2 = _mm_add_ps(acc2, input_vec3);
            acc3 = _mm_add_ps(acc3, input_vec4);
        }
        for (; j + 3 < last_dim_size - 3; j += 4) {
            __m128 input_vec = _mm_load_ps(input + input_base_idx + j);
            acc0 = _mm_add_ps(acc0, input_vec);
        }
        float res = 0;
        for (; j < last_dim_size; j++) {
            res += input[input_base_idx + j];
        }

        acc0 = _mm_add_ps(acc0, acc1);
        acc2 = _mm_add_ps(acc2, acc3);
        acc0 = _mm_add_ps(acc0, acc2);
        acc0 = _mm_hadd_ps(acc0, acc0);
        res += acc0[0] + acc0[1];
        float sigmoid = 1.0f / (1.0f + expf(-res));
        j = 0;
        __m128 sigmoid_vec = _mm_set1_ps(sigmoid);
        for (; j < last_dim_size - 15; j += 16) {
            __m128 input_vec = _mm_load_ps(input + input_base_idx + j);
            __m128 input_vec2 = _mm_load_ps(input + input_base_idx + j + 4);
            __m128 input_vec3 = _mm_load_ps(input + input_base_idx + j + 8);
            __m128 input_vec4 = _mm_load_ps(input + input_base_idx + j + 12);
            __m128 output_vec = _mm_mul_ps(input_vec, sigmoid_vec);
            __m128 output_vec2 = _mm_mul_ps(input_vec2, sigmoid_vec);
            __m128 output_vec3 = _mm_mul_ps(input_vec3, sigmoid_vec);
            __m128 output_vec4 = _mm_mul_ps(input_vec4, sigmoid_vec);
            _mm_store_ps(output + input_base_idx + j, output_vec);
            _mm_store_ps(output + input_base_idx + j + 4, output_vec2);
            _mm_store_ps(output + input_base_idx + j + 8, output_vec3);
            _mm_store_ps(output + input_base_idx + j + 12, output_vec4);
        }
        for (; j + 3 < last_dim_size; j += 4) {
            __m128 input_vec = _mm_load_ps(input + input_base_idx + j);
            __m128 output_vec = _mm_mul_ps(input_vec, sigmoid_vec);
            _mm_store_ps(output + input_base_idx + j, output_vec);
        }
        for (; j < last_dim_size; ++j) {
            output[input_base_idx + j] = sigmoid * input[input_base_idx + j];
        }
    }
#else
    _clifford_g3_sum_vsilu_unrolling(input, output, total_elements, last_dim_size);
#endif
}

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
        for (int j = 0; j < last_dim_size; ++j) {  // last_dim_size * outer_elements flops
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
    _clifford_g3_sum_vsilu_vectorized_8_unrolled(input, output, total_elements, last_dim_size);
}

std::map<std::string, f_activation> map_clifford_g3_sum_vsilu = {
    {"baseline", _clifford_g3_sum_vsilu_baseline},
    {"first optimization", _clifford_g3_sum_vsilu_first_optimization},
    // {"unrolling", _clifford_g3_sum_vsilu_unrolling},
    // {"vectorized", _clifford_g3_sum_vsilu_vectorized},
    {"vectorized_unrolled", _clifford_g3_sum_vsilu_vectorized_unrolled},
    // {"vectorized_8", _clifford_g3_sum_vsilu_vectorized_8},
    {"vectorized_unrolled_8", _clifford_g3_sum_vsilu_vectorized_8_unrolled},
    // {"vectorized_16", _clifford_g3_sum_vsilu_vectorized_16},ss
};
