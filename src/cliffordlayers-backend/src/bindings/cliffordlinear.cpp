#include "cliffordlinear.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

torch::Tensor clifford_linear_forward(torch::Tensor x, torch::Tensor kernel,
                                      torch::Tensor bias = {}) {
    const int B = x.size(0);
    const int I = x.size(1);
    const int n_blades = x.size(2);
    const int O = kernel.size(0);

    TORCH_CHECK(!x.is_cuda(),
                "x must be a CPU tensor: clifford linear was called with cuda tensors, "
                "the efficient computation should only be done for CPU tensors");
    const float *x_ptr = x.const_data_ptr<float>();
    // permute does not change the actual data disposition.
    // x = x.permute({0, 2, 1});
    // x = x.reshape({B, -1});
    // x = x.flatten().contiguous();  // very slow, copies everything, but keeps
    // it row majored with current format if not correct format, if you
    // uncomment this, you would need to change the access pattern to [k] inside
    // the function.

    // Here is some debugging prints for data layout.
    // x_ptr = x.const_data_ptr<float>();
    // std::cout << x[0][0][1] << std::endl;
    // std::cout << *(x_ptr + 1) << std::endl;
    // std::cout << *(x_ptr + n_blades) << std::endl;
    // std::cout << x[1] << std::endl;
    // std::cout << *(x_ptr + 1) << std::endl;
    // std::cout << *(x_ptr + n_blades) << std::endl;

    auto output = torch::empty({B, O}, x.options());
    const float *kernel_ptr = kernel.const_data_ptr<float>();
    const float *bias_ptr = bias.const_data_ptr<float>();
    if (!bias.defined()) bias_ptr = nullptr;
    float *out_ptr = output.mutable_data_ptr<float>();

    _clifford_linear_forward(x_ptr, kernel_ptr, out_ptr, I, O, B, n_blades, bias_ptr);

    // std::cout << xout[0][0][0] << " " << *out_ptr << std::endl;
    output = output.reshape({B, n_blades, -1});
    output = output.permute({0, 2, 1});

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_linear_forward", &clifford_linear_forward,
          "Clifford lienar layer forward function");
}
