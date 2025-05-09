#include "cliffordg3conv.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "cliffordkernels.h"
#include "utils.h"

namespace py = pybind11;

torch::Tensor clifford_g3_conv_2d_forward(torch::Tensor x, torch::Tensor w, torch::Tensor bias = {},
                                          std::tuple<int, int> stride = {1, 1},
                                          std::tuple<int, int> padding = {0, 0},
                                          std::tuple<int, int> dilation = {1, 1}, int groups = 1) {
    enforce_cpu_and_contiguous(x, w, bias);

    int kernel_dim = w.dim() - 1;
    int64_t dims[kernel_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 3 * O;
    dims[1] = 3 * I;

    int N = x.size(3);  // this is always 3 for 2D
    int K1 = w.size(2);
    int K2 = w.size(3);

    for (int d = 2; d < kernel_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d];  // Accumulate the product of dimensions
    }

    auto dim_ref = torch::IntArrayRef(dims, kernel_dim);
    auto kernel = torch::empty(dim_ref, w.options());

    const float *w_ptr = w.data_ptr<float>();
    float *kernel_ptr = kernel.data_ptr<float>();

    // _get_clifford_g3_kernel(I, O, w_ptr, kernel_ptr);

    int B = x.size(0);
    int CI = x.size(1);
    int LI1 = x.size(2);
    int LI2 = x.size(3);

    int CO = kernel.size(0);
    // int K1 = kernel.size(2);
    // int K2 = kernel.size(3);

    int s1 = std::get<0>(stride);
    int s2 = std::get<1>(stride);
    int p1 = std::get<0>(padding);
    int p2 = std::get<1>(padding);
    int d1 = std::get<0>(dilation);
    int d2 = std::get<1>(dilation);

    // int LO1 = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;
    int LO1 = (LI1 + 2 * p1 - (d1 * (K1 - 1) + 1)) / s1 + 1;
    int LO2 = (LI2 + 2 * p2 - (d2 * (K2 - 1) + 1)) / s2 + 1;

    auto output = torch::empty({B, CO, LO1, LO2}, x.options());
    const float *input = x.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    float *output_ptr = output.data_ptr<float>();

    _get_clifford_g3_kernel(I, O, w_ptr, kernel_ptr);
    _clifford_g3_conv_2d_forward(input, kernel_ptr, w_ptr, bias_ptr, s1, s2, p1, p2, d1, d2, groups,
                                 CI, CO, LO1, LO2, LI1, LI2, K1, K2, B, output_ptr);

    return output;
}

torch::Tensor clifford_g3_conv_2d_trans_forward(
    torch::Tensor x, torch::Tensor w, torch::Tensor bias = {}, std::tuple<int, int> stride = {1, 1},
    std::tuple<int, int> padding = {0, 0}, std::tuple<int, int> dilation = {1, 1}, int groups = 1) {
    enforce_cpu_and_contiguous(x, w, bias);

    int kernel_dim = w.dim() - 1;
    int64_t dims[kernel_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 3 * O;
    dims[1] = 3 * I;

    for (int d = 2; d < kernel_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d];  // Accumulate the product of dimensions
    }

    auto dim_ref = torch::IntArrayRef(dims, kernel_dim);
    auto kernel = torch::empty(dim_ref, w.options());

    const float *w_ptr = w.data_ptr<float>();
    float *kernel_ptr = kernel.data_ptr<float>();

    // _get_clifford_g3_kernel(I, O, w_ptr, kernel_ptr);

    int B = x.size(0);
    int CI = x.size(1);
    int LI1 = x.size(2);
    int LI2 = x.size(3);

    // For transposed conv the weight layout is: (in_channels,
    // out_channels/groups, K0, K1)
    int C_in_w = kernel.size(0);
    int C_out_per_g = kernel.size(1);
    int k1 = kernel.size(2);
    int k2 = kernel.size(3);

    int CO = C_out_per_g * groups;

    TORCH_CHECK(CI == C_in_w, "Input channels and kernel channels do not match");
    TORCH_CHECK(CI % groups == 0, "input channels must be divisible by groups");
    TORCH_CHECK(C_out_per_g * groups > 0, "invalid groups/output configuration");

    int s1 = std::get<0>(stride);
    int s2 = std::get<1>(stride);
    int p1 = std::get<0>(padding);
    int p2 = std::get<1>(padding);
    int d1 = std::get<0>(dilation);
    int d2 = std::get<1>(dilation);

    // compute LO1 and LO2 dims for transposed conv, this is different from
    // the normal conv
    int LO1 = (LI1 - 1) * s1 - 2 * p1 + d1 * (k1 - 1) + 1;
    int LO2 = (LI2 - 1) * s2 - 2 * p2 + d2 * (k2 - 1) + 1;

    auto output = torch::empty({B, CO, LO1, LO2}, x.options());

    const float *x_ptr = x.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;
    float *output_ptr = output.data_ptr<float>();

    _get_clifford_g3_kernel(I, O, w_ptr, kernel_ptr);
    _clifford_g3_conv_2d_trans_forward(x_ptr, kernel_ptr, w_ptr, bias_ptr, s1, s2, p1, p2, d1, d2,
                                       groups, CI, CO, LO1, LI1, LO2, LI2, k1, k2, B, output_ptr);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_conv_2d_forward", &clifford_g3_conv_2d_forward,
          "Clifford G3 convolutional 2D layer forward function");
    m.def("_clifford_g3_conv_2d_trans_forward", &clifford_g3_conv_2d_trans_forward,
          "Clifford G3 convolutional transpose 2D layer forward function");
}
