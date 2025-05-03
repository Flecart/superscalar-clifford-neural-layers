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

torch::Tensor clifford_linear_1d_forward(torch::Tensor x, torch::Tensor w, torch::Tensor g,
                                         torch::Tensor bias = {}) {
    enforce_cpu_and_contiguous(x, w, g, bias);

    const int B = x.size(0);
    const int I = x.size(1);
    const int N = x.size(2);  // this is always 2 for 1D
    const int O = w.size(1);
    const int kernel_size = N * O * N * I;

    auto output = torch::empty({B, O, N}, x.options());
    const float *x_ptr = x.const_data_ptr<float>();
    const float *w_ptr = w.data_ptr<float>();
    const float *g_ptr = g.data_ptr<float>();
    float *kernel_ptr = (float *)malloc(kernel_size * sizeof(float));
    const float *bias_ptr = bias.const_data_ptr<float>();
    if (!bias.defined()) bias_ptr = nullptr;
    float *out_ptr = output.mutable_data_ptr<float>();

    _clifford_linear_1d_forward(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);

    free(kernel_ptr);
    return output;
}

torch::Tensor clifford_linear_2d_forward(torch::Tensor x, torch::Tensor w, torch::Tensor g,
                                         torch::Tensor bias = {}) {
    enforce_cpu_and_contiguous(x, w, g, bias);

    const int B = x.size(0);
    const int I = x.size(1);
    const int N = x.size(2);  // this is always 4 for 2D
    const int O = w.size(1);
    const int kernel_size = N * O * N * I;

    auto output = torch::empty({B, O, N}, x.options());
    const float *x_ptr = x.const_data_ptr<float>();
    const float *w_ptr = w.data_ptr<float>();
    const float *g_ptr = g.data_ptr<float>();
    float *kernel_ptr = (float *)malloc(kernel_size * sizeof(float));
    const float *bias_ptr = bias.const_data_ptr<float>();
    if (!bias.defined()) bias_ptr = nullptr;
    float *out_ptr = output.mutable_data_ptr<float>();

    _clifford_linear_2d_forward(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);

    free(kernel_ptr);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_linear_forward", &clifford_linear_forward,
          "Clifford linear layer forward function");
    m.def("_clifford_linear_1d_forward", &clifford_linear_1d_forward,
          "Clifford linear 1D layer forward function");
    m.def("_clifford_linear_2d_forward", &clifford_linear_2d_forward,
          "Clifford linear 2D layer forward function");
}
