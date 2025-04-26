#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

inline void sigmoid_elementwise(const float *input, float *const output,
                                const int length) {
    for (long long i = 0; i < length; ++i) {
        output[i] = sigmoid(input[i]);
    }
}

float *sum_last_dim_keepdim(const float *input, int total_elements,
                            int last_dim_size) {
    float *output = (float *)aligned_alloc(64, total_elements * sizeof(float));
    if (!output)
        return 0;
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
bool _clifford_g3_sum_vsilu(const float *input, float *output,
                            int total_elements, int last_dim_size) {

    float *sum = sum_last_dim_keepdim(input, total_elements, last_dim_size);
    if (!sum)
        return false;

    sigmoid_elementwise(sum, sum, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] = input[i] * sum[i];
    }

    free(sum);

    return true;
}

torch::Tensor clifford_g3_sum_vsilu(torch::Tensor x) {
    TORCH_CHECK(!x.is_cuda(),
                "x must be a CPU tensor: the efficient computation should only "
                "be done for CPU tensors");

    const float *x_ptr = x.const_data_ptr<float>();
    auto output = torch::empty_like(x);
    float *output_ptr = output.mutable_data_ptr<float>();
    int total_elements = 1;
    for (int i = 0; i < x.dim(); ++i) {
        total_elements *= x.size(i);
    }

    int last_dim_size = x.size(x.dim() - 1);
    _clifford_g3_sum_vsilu(x_ptr, output_ptr, total_elements, last_dim_size);
    return output;
}

float *mean_last_dim_keepdim(const float *input, int total_elements,
                             int last_dim_size) {
    float *output = (float *)aligned_alloc(64, total_elements * sizeof(float));
    if (!output)
        return 0;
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

bool _clifford_g3_mean_vsilu(const float *input, float *output,
                             int total_elements, int last_dim_size) {
    float *mean = mean_last_dim_keepdim(input, total_elements, last_dim_size);
    if (!mean)
        return false;

    sigmoid_elementwise(mean, mean, total_elements);
    for (int i = 0; i < total_elements; ++i) {
        output[i] = input[i] * mean[i];
    }

    free(mean);

    return true;
}

torch::Tensor clifford_g3_mean_vsilu(torch::Tensor x) {
    TORCH_CHECK(!x.is_cuda(),
                "x must be a CPU tensor: the efficient computation should only "
                "be done for CPU tensors");

    const float *x_ptr = x.const_data_ptr<float>();
    auto output = torch::empty_like(x);
    float *output_ptr = output.mutable_data_ptr<float>();
    int total_elements = 1;
    for (int i = 0; i < x.dim(); ++i) {
        total_elements *= x.size(i);
    }

    int last_dim_size = x.size(x.dim() - 1);
    _clifford_g3_mean_vsilu(x_ptr, output_ptr, total_elements, last_dim_size);
    return output;
}

bool _clifford_g3_linear_vsilu(const float *input, const float *conv_weights,
                               const float *conv_bias, float *output,
                               int batch_size, int channel_size, int D, int H) {
    const int C = 3; // hardcoded in linear vsilu

    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < channel_size; ++j) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    float sum = 0.0f;
                    int idx = i * channel_size * D * H * C + j * D * H * C +
                              d * H * C + h * C;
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

    return true;
}

torch::Tensor clifford_g3_linear_vsilu(torch::Tensor x,
                                       torch::Tensor conv_weights,
                                       torch::Tensor conv_bias) {
    TORCH_CHECK(!x.is_cuda(),
                "x must be a CPU tensor: the efficient computation should only "
                "be done for CPU tensors");

    const float *x_ptr = x.const_data_ptr<float>();
    const float *conv_weights_ptr = conv_weights.const_data_ptr<float>();
    const float *conv_bias_ptr =
        conv_bias.defined() ? conv_bias.const_data_ptr<float>() : nullptr;
    auto output = torch::empty_like(x);
    auto output_ptr = output.mutable_data_ptr<float>();
    int batch_size = x.size(0);
    int channels = x.size(1); // we also assume kernel is (1, 1, 3)
    int D = x.size(2);
    int H = x.size(3);
    _clifford_g3_linear_vsilu(x_ptr, conv_weights_ptr, conv_bias_ptr,
                              output_ptr, batch_size, channels, D, H);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_sum_vsilu", &clifford_g3_sum_vsilu,
          "Compute the g3 sum vsilu function");
    m.def("_clifford_g3_mean_vsilu", &clifford_g3_mean_vsilu,
          "Compute the g3 mean vsilu function");
    m.def("_clifford_g3_linear_vsilu", &clifford_g3_linear_vsilu,
          "Compute the g3 linear vsilu function");
}
