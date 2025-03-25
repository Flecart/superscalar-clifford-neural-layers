#include <torch/torch.h>
#include <torch/nn/functional/linear.h>
#include "./source/clifford-linear.hpp"

namespace F = torch::nn::functional;

int main() {
    int in_channels = 8;
    int out_channels = 16;
    CliffordLinearImpl model(in_channels, out_channels, {-1}, true);

    torch::Tensor input = torch::randn({4, in_channels, 2});
    torch::Tensor output = model._forward(input);
    std::cout << "output " << output.sizes() << std::endl;

    auto w_c = model.weight_;
    w_c = torch::view_as_complex(w_c.permute({1, 2, 0}).contiguous());
    std::cout << "w_c" << w_c.sizes() << std::endl;
    auto b_c = model.bias_;
    b_c = torch::view_as_complex(b_c.permute({1, 0}).contiguous());
    std::cout << "b_c " << b_c.sizes() << std::endl;
    auto input_complex = torch::view_as_complex(input);
    std::cout << input_complex.sizes() << std::endl;

    auto output_complex = F::linear(input_complex, w_c, b_c);
    auto output_real = torch::view_as_real(output_complex);
    std::cout << "output_real " << output_real.sizes() << std::endl;

    // loop over all and test they are all close
    auto diff = output - output_real;
    std::cout << diff << std::endl;

    return 0;
}