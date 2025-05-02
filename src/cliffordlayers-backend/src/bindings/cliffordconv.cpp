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
    int LI = x.size(2);
    int K = kernel.size(2);
    int CO = kernel.size(0);
    int LO = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;

    auto output = torch::empty({x.size(0), CO, LO}, x.options());
    const float *input = x.data_ptr<float>();
    const float *kernel_ptr = kernel.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    float *output_ptr = output.data_ptr<float>();
    int CI = x.size(1);
    int B = x.size(0);

    _clifford_conv_1d_forward(input, kernel_ptr, bias_ptr, stride, padding, dilation, groups, CI,
                              CO, LO, LI, K, B, output_ptr);

    return output;
}

void _clifford_conv_2d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride1, int stride2, int padding1, int padding2, int dilation1,
                               int dilation2, int CI, int CO, int LO1, int LO2, int LI1, int LI2,
                               int K1, int K2, int B, float *output_ptr) {
    for (int b = 0; b < B; b++) {
        for (int co = 0; co < CO; co++) {
            float bias = 0;
            if (bias_ptr != nullptr) {
                bias = bias_ptr[co];
            }
            for (int lo1 = 0; lo1 < LO1; lo1++) {
                for (int lo2 = 0; lo2 < LO2; lo2++) {
                    float sum = 0;
                    for (int ci = 0; ci < CI; ci++) {
                        for (int k1 = 0; k1 < K1; k1++) {
                            for (int k2 = 0; k2 < K2; k2++) {
                                int li1 = lo1 * stride1 + k1 * dilation1 - padding1;
                                int li2 = lo2 * stride2 + k2 * dilation2 - padding2;
                                if (li1 >= 0 && li1 < LI1 && li2 >= 0 && li2 < LI2) {
                                    sum +=
                                        input[b * CI * LI1 * LI2 + ci * LI1 * LI2 + li1 * LI2 +
                                              li2] *
                                        kernel_ptr[co * CI * K1 * K2 + ci * K1 * K2 + k1 * K2 + k2];
                                }
                            }
                        }
                    }
                    int write_idx = b * CO * LO1 * LO2 + co * LO1 * LO2 + lo1 * LO2 + lo2;
                    output_ptr[write_idx] = sum + bias;
                }
            }
        }
    }
}

torch::Tensor clifford_conv_2d_forward(torch::Tensor x, torch::Tensor kernel,
                                       torch::Tensor bias = {},
                                       std::tuple<int, int> stride = {1, 1},
                                       std::tuple<int, int> padding = {0, 0},
                                       std::tuple<int, int> dilation = {1, 1}, int groups = 1) {
    enforce_cpu_and_contiguous(x, kernel, bias);
    // we use the naming convention in
    // https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html LI stands for L-input, LO
    // stands for L-output, CI stands for C-input, CO stands for C-output
    // torch::nn::functional::Conv2dFuncOptions options = torch::nn::functional::Conv2dFuncOptions()
    //                                                    .bias(bias)
    //                                                    .stride(stride)
    //                                                    .padding(padding)
    //                                                    .dilation(dilation)
    //                                                    .groups(groups);
    std::cout << "stride: " << std::get<0>(stride) << ", " << std::get<1>(stride) << std::endl;
    int K0 = kernel.size(2);
    int K1 = kernel.size(3);
    int LI1 = x.size(2);
    int LI2 = x.size(3);
    int CO = kernel.size(0);
    int CI = x.size(1);
    int B = x.size(0);
    std::cout << "CO: ------------ " << CO << std::endl;
    // int LO1 = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;
    int LO1 = ((LI1 + 2 * std::get<0>(padding) - (std::get<0>(dilation) * (K0 - 1) + 1)) /
                   std::get<0>(stride) +
               1);
    int LO2 = ((LI2 + 2 * std::get<1>(padding) - (std::get<1>(dilation) * (K1 - 1) + 1)) /
                   std::get<1>(stride) +
               1);

    auto output = torch::empty({B, CO, LO1, LO2}, x.options());
    std::cout << "output size: " << output.sizes() << std::endl;
    const float *input = x.data_ptr<float>();
    const float *kernel_ptr = kernel.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    float *output_ptr = output.data_ptr<float>();

    _clifford_conv_2d_forward(input, kernel_ptr, bias_ptr, std::get<0>(stride), std::get<1>(stride),
                              std::get<0>(padding), std::get<1>(padding), std::get<0>(dilation),
                              std::get<1>(dilation), CI, CO, LO1, LO2, LI1, LI2, K0, K1, B,
                              output_ptr);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_conv_1d_forward", &clifford_conv_1d_forward,
          "Clifford lienar layer forward function");
    m.def("_clifford_conv_2d_forward", &clifford_conv_2d_forward,
          "Clifford conv 2d forward function");
}
