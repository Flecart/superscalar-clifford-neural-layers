#include "cliffordconv.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "utils.h"

namespace py = pybind11;

torch::Tensor clifford_conv_1d_forward(torch::Tensor x, torch::Tensor kernel,
                                       torch::Tensor bias = {}, int stride = 1, int padding = 0,
                                       int dilation = 1, int groups = 1) {
    enforce_cpu_and_contiguous(x, kernel, bias);
    torch::nn::functional::Conv1dFuncOptions options = torch::nn::functional::Conv1dFuncOptions()
                                                           .bias(bias)
                                                           .stride(stride)
                                                           .padding(padding)
                                                           .dilation(dilation)
                                                           .groups(groups);
    return torch::nn::functional::conv1d(x, kernel, options);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_conv_1d_forward", &clifford_conv_1d_forward,
          "Clifford lienar layer forward function");
}
