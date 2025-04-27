#include "cliffordactivations.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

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

torch::Tensor clifford_g3_linear_vsilu(torch::Tensor x, torch::Tensor conv_weights,
                                       torch::Tensor conv_bias) {
    TORCH_CHECK(!x.is_cuda(),
                "x must be a CPU tensor: the efficient computation should only "
                "be done for CPU tensors");

    const float *x_ptr = x.const_data_ptr<float>();
    const float *conv_weights_ptr = conv_weights.const_data_ptr<float>();
    const float *conv_bias_ptr = conv_bias.defined() ? conv_bias.const_data_ptr<float>() : nullptr;
    auto output = torch::empty_like(x);
    auto output_ptr = output.mutable_data_ptr<float>();
    int batch_size = x.size(0);
    int channels = x.size(1);  // we also assume kernel is (1, 1, 3)
    int D = x.size(2);
    int H = x.size(3);
    _clifford_g3_linear_vsilu(x_ptr, conv_weights_ptr, conv_bias_ptr, output_ptr, batch_size,
                              channels, D, H);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_sum_vsilu", &clifford_g3_sum_vsilu, "Clifford g3 sum vsilu function");
    m.def("_clifford_g3_mean_vsilu", &clifford_g3_mean_vsilu, "Clifford g3 mean vsilu function");
    m.def("_clifford_g3_linear_vsilu", &clifford_g3_linear_vsilu,
          "Clifford g3 linear vsilu function");
}
