#include "cliffordconv.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "utils.h"

namespace py = pybind11;

torch::Tensor clifford_conv_1d_forward(torch::Tensor x, torch::Tensor kernel,
                                       torch::Tensor bias = {}, int stride = 1, int padding = 0,
                                       int dilation = 1, int groups = 1) {
    enforce_cpu_and_contiguous(x, kernel, bias);
    // we use the naming convention in
    // https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html LI stands for L-input, LO
    // stands for L-output, CI stands for C-input, CO stands for C-output
    int B = x.size(0);
    int CI = x.size(1);
    int LI = x.size(2);
    int CO = kernel.size(0);
    int K = kernel.size(2);
    int LO = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;

    auto output = torch::empty({B, CO, LO}, x.options());
    const float *input = x.data_ptr<float>();
    const float *kernel_ptr = kernel.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    float *output_ptr = output.data_ptr<float>();

    _clifford_conv_1d_forward(input, kernel_ptr, bias_ptr, stride, padding, dilation, groups, CI,
                              CO, LO, LI, K, B, output_ptr);

    return output;
}

torch::Tensor clifford_conv_2d_forward(torch::Tensor x, torch::Tensor kernel,
                                       torch::Tensor bias = {},
                                       std::tuple<int, int> stride = {1, 1},
                                       std::tuple<int, int> padding = {0, 0},
                                       std::tuple<int, int> dilation = {1, 1}, int groups = 1) {
    enforce_cpu_and_contiguous(x, kernel, bias);
    int B = x.size(0);
    int CI = x.size(1);
    int LI1 = x.size(2);
    int LI2 = x.size(3);
    int CO = kernel.size(0);
    int K0 = kernel.size(2);
    int K1 = kernel.size(3);
    // int LO1 = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;
    int LO1 = ((LI1 + 2 * std::get<0>(padding) - (std::get<0>(dilation) * (K0 - 1) + 1)) /
                   std::get<0>(stride) +
               1);
    int LO2 = ((LI2 + 2 * std::get<1>(padding) - (std::get<1>(dilation) * (K1 - 1) + 1)) /
                   std::get<1>(stride) +
               1);

    auto output = torch::empty({B, CO, LO1, LO2}, x.options());
    const float *input = x.data_ptr<float>();
    const float *kernel_ptr = kernel.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    float *output_ptr = output.data_ptr<float>();

    _clifford_conv_2d_forward(input, kernel_ptr, bias_ptr, std::get<0>(stride), std::get<1>(stride),
                              std::get<0>(padding), std::get<1>(padding), std::get<0>(dilation),
                              std::get<1>(dilation), groups, CI, CO, LO1, LO2, LI1, LI2, K0, K1, B,
                              output_ptr);

    return output;
}

torch::Tensor clifford_conv_2d_trans_forward(torch::Tensor x, torch::Tensor kernel,
                                             torch::Tensor bias = {},
                                             std::tuple<int, int> stride = {1, 1},
                                             std::tuple<int, int> padding = {0, 0},
                                             std::tuple<int, int> dilation = {1, 1},
                                             int groups = 1) {
    enforce_cpu_and_contiguous(x, kernel, bias);

    int N = x.size(0);
    int C_in = x.size(1);
    int H_in = x.size(2);
    int W_in = x.size(3);

    // For transposed conv the weight layout is: (in_channels,
    // out_channels/groups, K0, K1)
    int C_in_w = kernel.size(0);
    int C_out_per_g = kernel.size(1);
    int kH = kernel.size(2);
    int kW = kernel.size(3);

    int C_out = C_out_per_g * groups;

    TORCH_CHECK(C_in == C_in_w, "Input channels and kernel channels do not match");
    TORCH_CHECK(C_in % groups == 0, "input channels must be divisible by groups");
    TORCH_CHECK(C_out_per_g * groups > 0, "invalid groups/output configuration");

    int sH = std::get<0>(stride);
    int sW = std::get<1>(stride);
    int pH = std::get<0>(padding);
    int pW = std::get<1>(padding);
    int dH = std::get<0>(dilation);
    int dW = std::get<1>(dilation);

    // compute output (LO) dims for transpose
    int H_out = (H_in - 1) * sH - 2 * pH + dH * (kH - 1) + 1;
    int W_out = (W_in - 1) * sW - 2 * pW + dW * (kW - 1) + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, x.options());

    const float *input_ptr = x.data_ptr<float>();
    const float *kernel_ptr = kernel.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;
    float *output_ptr = output.data_ptr<float>();

    // call your C‐function for transposed conv:
    _clifford_conv_2d_trans_forward(input_ptr, kernel_ptr, bias_ptr, sH, sW, pH, pW, dH, dW, groups,
                                    C_in, C_out, H_out, H_in, W_out, W_in, kH, kW, N, output_ptr);

    return output;
}

torch::Tensor clifford_conv3d_forward(torch::Tensor x, torch::Tensor kernel,
                                      torch::Tensor bias = {},
                                      std::tuple<int, int, int> stride = {1, 1, 1},
                                      std::tuple<int, int, int> padding = {0, 0, 0},
                                      std::tuple<int, int, int> dilation = {1, 1, 1},
                                      int groups = 1) {
    enforce_cpu_and_contiguous(x, kernel, bias);
    int B = x.size(0);
    int CI = x.size(1);
    int LI1 = x.size(2);
    int LI2 = x.size(3);
    int LI3 = x.size(4);
    int CO = kernel.size(0);
    int K0 = kernel.size(2);
    int K1 = kernel.size(3);
    int K2 = kernel.size(4);

    int LO1 = ((LI1 + 2 * std::get<0>(padding) - (std::get<0>(dilation) * (K0 - 1) + 1)) /
                   std::get<0>(stride) +
               1);
    int LO2 = ((LI2 + 2 * std::get<1>(padding) - (std::get<1>(dilation) * (K1 - 1) + 1)) /
                   std::get<1>(stride) +
               1);
    int LO3 = ((LI3 + 2 * std::get<2>(padding) - (std::get<2>(dilation) * (K2 - 1) + 1)) /
                   std::get<2>(stride) +
               1);

    auto output = torch::empty({B, CO, LO1, LO2, LO3}, x.options());
    const float *input = x.data_ptr<float>();
    const float *kernel_ptr = kernel.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;
    float *output_ptr = output.data_ptr<float>();

    _clifford_conv_3d_forward(input, kernel_ptr, bias_ptr, std::get<0>(stride), std::get<1>(stride),
                              std::get<2>(stride), std::get<0>(padding), std::get<1>(padding),
                              std::get<2>(padding), std::get<0>(dilation), std::get<1>(dilation),
                              std::get<2>(dilation), groups, CI, CO, LO1, LO2, LO3, LI1, LI2, LI3,
                              K0, K1, K2, B, output_ptr);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_conv_1d_forward", &clifford_conv_1d_forward,
          "Clifford convolutional 1D layer forward function");
    m.def("_clifford_conv_2d_forward", &clifford_conv_2d_forward,
          "Clifford convolutional 2D layer forward function");
    m.def("_clifford_conv_2d_trans_forward", &clifford_conv_2d_trans_forward,
          "Clifford convolutional transpose 2D layer forward function");
    m.def("_clifford_conv_3d_forward", &clifford_conv3d_forward,
          "Clifford convolutional 3D layer forward function");
}
