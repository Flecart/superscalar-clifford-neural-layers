#include "cliffordlinear.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "utils.h"

namespace py = pybind11;

torch::Tensor clifford_linear_forward(torch::Tensor x, torch::Tensor kernel,
                                      torch::Tensor bias = {}) {
    enforce_cpu_and_contiguous(x, kernel, bias);

    const int B = x.size(0);
    const int I = x.size(1);
    const int n_blades = x.size(2);
    const int O = kernel.size(0);

    const float *x_ptr = x.const_data_ptr<float>();

    auto output = torch::empty({B, O}, x.options());
    const float *kernel_ptr = kernel.const_data_ptr<float>();
    const float *bias_ptr = bias.const_data_ptr<float>();
    if (!bias.defined()) bias_ptr = nullptr;
    float *out_ptr = output.mutable_data_ptr<float>();

    _clifford_linear_forward(x_ptr, kernel_ptr, out_ptr, I, O, B, n_blades, bias_ptr);

    output = output.reshape({B, n_blades, -1});
    output = output.permute({0, 2, 1});

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_linear_forward", &clifford_linear_forward,
          "Clifford lienar layer forward function");
}
