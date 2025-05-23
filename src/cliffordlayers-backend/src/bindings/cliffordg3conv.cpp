#include "cliffordg3conv.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "utils.h"

namespace py = pybind11;

torch::Tensor clifford_g3_conv_2d_forward(torch::Tensor x, torch::Tensor w, torch::Tensor bias = {},
                                          std::tuple<int, int> stride = {1, 1},
                                          std::tuple<int, int> padding = {0, 0},
                                          std::tuple<int, int> dilation = {1, 1}, int groups = 1) {
    enforce_cpu_and_contiguous(x, w, bias);
    const int B = x.size(0);
    const int CI = x.size(1);
    const int LI1 = x.size(2);
    const int LI2 = x.size(3);
    const int N = x.size(4);  // This is always 3 for g3
    const int CO = w.size(1);
    const int K1 = w.size(3);
    const int K2 = w.size(4);

    const int stride1 = std::get<0>(stride);
    const int stride2 = std::get<1>(stride);
    const int padding1 = std::get<0>(padding);
    const int padding2 = std::get<1>(padding);
    const int dilation1 = std::get<0>(dilation);
    const int dilation2 = std::get<1>(dilation);

    const int LO1 = ((LI1 + 2 * padding1 - (dilation1 * (K1 - 1) + 1)) / stride1 + 1);
    const int LO2 = ((LI2 + 2 * padding2 - (dilation2 * (K2 - 1) + 1)) / stride2 + 1);
    const int kernel_size = N * CO * N * (CI / groups) * K1 * K2;

    auto output = torch::empty({B, CO, LO1, LO2, N}, x.options());
    const float *x_ptr = x.data_ptr<float>();
    const float *w_ptr = w.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;
    float *kernel_ptr = nullptr;  //(float *)malloc(kernel_size * sizeof(float));
    float *out_ptr = output.data_ptr<float>();

    _clifford_g3_conv_2d_forward(B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2,
                                 padding1, padding2, dilation1, dilation2, groups, x_ptr, w_ptr,
                                 bias_ptr, kernel_ptr, out_ptr);

    return output;
}

torch::Tensor clifford_g3_conv_2d_trans_forward(
    torch::Tensor x, torch::Tensor w, torch::Tensor bias = {}, std::tuple<int, int> stride = {1, 1},
    std::tuple<int, int> padding = {0, 0}, std::tuple<int, int> dilation = {1, 1}, int groups = 1) {
    enforce_cpu_and_contiguous(x, w, bias);
    const int B = x.size(0);
    const int CI = x.size(1);
    const int LI1 = x.size(2);
    const int LI2 = x.size(3);
    const int N = x.size(4);  // this is always 3 for g3
    const int CO = w.size(1);
    const int K1 = w.size(3);
    const int K2 = w.size(4);

    const int stride1 = std::get<0>(stride);
    const int stride2 = std::get<1>(stride);
    const int padding1 = std::get<0>(padding);
    const int padding2 = std::get<1>(padding);
    const int dilation1 = std::get<0>(dilation);
    const int dilation2 = std::get<1>(dilation);

    const int LO1 = (LI1 - 1) * stride1 - 2 * padding1 + dilation1 * (K1 - 1) + 1;
    const int LO2 = (LI2 - 1) * stride2 - 2 * padding2 + dilation2 * (K2 - 1) + 1;
    const int kernel_size = N * CO * N * (CI / groups) * K1 * K2;

    auto output = torch::empty({B, CO, LO1, LO2, N}, x.options());
    const float *x_ptr = x.data_ptr<float>();
    const float *w_ptr = w.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;
    float *kernel_ptr = nullptr;  //(float *)malloc(kernel_size * sizeof(float));
    float *out_ptr = output.data_ptr<float>();

    _clifford_g3_conv_2d_trans_forward(B, CI, LI1, LI2, N, CO, LO1, LO2, K1, K2, stride1, stride2,
                                       padding1, padding2, dilation1, dilation2, groups, x_ptr,
                                       w_ptr, bias_ptr, kernel_ptr, out_ptr);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_conv_2d_forward", &clifford_g3_conv_2d_forward,
          "Clifford G3 convolutional 2D layer forward function");
    m.def("_clifford_g3_conv_2d_trans_forward", &clifford_g3_conv_2d_trans_forward,
          "Clifford G3 convolutional transpose 2D layer forward function");
}
