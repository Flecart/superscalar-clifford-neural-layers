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
    // we use the naming convention in
    // https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html LI stands for L-input, LO
    // stands for L-output, CI stands for C-input, CO stands for C-output
    int LI = x.size(2);
    int K = kernel.size(2);
    int CO = kernel.size(0);
    int LO = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;
    std::cout << "LI " << LI << std::endl;
    std::cout << "K " << K << std::endl;
    std::cout << "CO " << CO << std::endl;
    std::cout << "stride " << stride << std::endl;
    std::cout << "padding " << padding << std::endl;
    std::cout << "L OOOO " << (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride << std::endl;
    if (dilation != 1) {
        return torch::nn::functional::conv1d(x, kernel, options);
    }

    auto output = torch::empty({x.size(0), CO, LO}, x.options());
    const float *input = x.data_ptr<float>();
    const float *kernel_ptr = kernel.data_ptr<float>();
    const float *bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    float *output_ptr = output.data_ptr<float>();
    int CI = x.size(1);
    int B = x.size(0);

    for (int b = 0; b < B; b++) {
        for (int co = 0; co < CO; co++) {
            float bias = 0;
            if (bias_ptr != nullptr) {
                bias = bias_ptr[co];
            }
            for (int lo = 0; lo < LO; lo++) {
                float sum = 0;
                for (int ci = 0; ci < CI; ci++) {
                    for (int k = 0; k < K; k++) {
                        int li = lo * stride + k - padding * dilation;
                        if (li >= 0 && li < LI) {  // 0 padding
                            sum += input[b * CI * LI + ci * LI + li] *
                                   kernel_ptr[co * CI * K + ci * K + k];
                        }
                    }
                }
                int write_idx = b * CO * LO + co * LO + lo;
                output_ptr[write_idx] = sum + bias;
            }
        }
    }

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_conv_1d_forward", &clifford_conv_1d_forward,
          "Clifford lienar layer forward function");
}
