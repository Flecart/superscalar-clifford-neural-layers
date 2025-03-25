#include <torch/torch.h>
#include <torch/nn/functional/linear.h>
#include <vector>
#include <iostream>
#include <stdexcept>

#include "./source/clifford-linear.hpp"

namespace F = torch::nn::functional;

/**
 * @brief Computes the 1D Clifford kernel
 * @param w Weight tensor
 * @param g Signature tensor
 * @return Pair of (number of blades, kernel tensor)
 */
std::pair<int, torch::Tensor> get_1d_clifford_kernel(const torch::Tensor& w, const torch::Tensor& g) {
    torch::Tensor k0 = torch::cat({w[0], g[0] * w[1]}, 1);
    torch::Tensor k1 = torch::cat({w[1], w[0]}, 1);
    torch::Tensor k = torch::cat({k0, k1}, 0);
    return {2, k};
}

/**
 * @brief Computes the 2D Clifford kernel
 * @param w Weight tensor
 * @param g Signature tensor
 * @return Pair of (number of blades, kernel tensor)
 */
std::pair<int, torch::Tensor> get_2d_clifford_kernel(const torch::Tensor& w, const torch::Tensor& g) {
    torch::Tensor k0 = torch::cat({w[0], g[0] * w[1], g[1] * w[2], -g[0] * g[1] * w[3]}, 1);
    torch::Tensor k1 = torch::cat({w[1], w[0], -g[1] * w[3], g[1] * w[2]}, 1);
    torch::Tensor k2 = torch::cat({w[2], g[0] * w[3], w[0], -g[0] * w[1]}, 1);
    torch::Tensor k3 = torch::cat({w[3], w[2], -w[1], w[0]}, 1);
    torch::Tensor k = torch::cat({k0, k1, k2, k3}, 0);
    return {4, k};
}

/**
 * @brief Computes the 3D Clifford kernel
 * @param w Weight tensor
 * @param g Signature tensor
 * @return Pair of (number of blades, kernel tensor)
 */
std::pair<int, torch::Tensor> get_3d_clifford_kernel(const torch::Tensor& w, const torch::Tensor& g) {
    torch::Tensor k0 = torch::cat(
        {
            w[0],
            w[1] * g[0],
            w[2] * g[1],
            w[3] * g[2],
            -w[4] * g[0] * g[1],
            -w[5] * g[0] * g[2],
            -w[6] * g[1] * g[2],
            -w[7] * g[0] * g[1] * g[2],
        },
        1
    );

    torch::Tensor k1 = torch::cat(
        {w[1], w[0], -w[4] * g[1], -w[5] * g[2], w[2] * g[1], w[3] * g[2], -w[7] * g[1] * g[2], -w[6] * g[2] * g[1]},
        1
    );

    torch::Tensor k2 = torch::cat(
        {w[2], w[4] * g[0], w[0], -w[6] * g[2], -w[1] * g[0], w[7] * g[0] * g[2], w[3] * g[2], w[5] * g[2] * g[0]},
        1
    );

    torch::Tensor k3 = torch::cat(
        {w[3], w[5] * g[0], w[6] * g[1], w[0], -w[7] * g[0] * g[1], -w[1] * g[0], -w[2] * g[1], -w[4] * g[0] * g[1]},
        1
    );

    torch::Tensor k4 = torch::cat({w[4], w[2], -w[1], g[2] * w[7], w[0], -w[6] * g[2], w[5] * g[2], w[3] * g[2]}, 1);
    torch::Tensor k5 = torch::cat({w[5], w[3], -w[7] * g[1], -w[1], w[6] * g[1], w[0], -w[4] * g[1], -w[2] * g[1]}, 1);
    torch::Tensor k6 = torch::cat({w[6], w[7] * g[0], w[3], -w[2], -w[5] * g[0], w[4] * g[0], w[0], w[1] * g[0]}, 1);
    torch::Tensor k7 = torch::cat({w[7], w[6], -w[5], w[4], w[3], -w[2], w[1], w[0]}, 1);

    torch::Tensor k = torch::cat({k0, k1, k2, k3, k4, k5, k6, k7}, 0);
    return {8, k};
}

CliffordLinearImpl::CliffordLinearImpl(int in_channels, int out_channels, std::vector<float> g, bool bias)
    : in_channels_(in_channels)
    , out_channels_(out_channels)
    , has_bias_(bias)
    , dim_(g.size())
{
    if (in_channels <= 0 || out_channels <= 0) {
        throw std::invalid_argument("Input and output channels must be positive");
    }

    // Initialize signature
    std::cout << "Signature:" << std::endl;
    switch (dim_) {
        case 1:
            std::cout << "1D Clifford algebra" << std::endl;
            n_blades_ = 2;
            get_kernel_ = get_1d_clifford_kernel;
            break;
        case 2:
            std::cout << "2D Clifford algebra" << std::endl;
            n_blades_ = 4;
            get_kernel_ = get_2d_clifford_kernel;
            break;
        case 3:
            std::cout << "3D Clifford algebra" << std::endl;
            n_blades_ = 8;
            get_kernel_ = get_3d_clifford_kernel;
            break;
        default:
            throw std::invalid_argument("Unsupported Clifford algebra: Wrong Clifford signature");
    }

    // Initialize g
    g_ = torch::from_blob(g.data(), {dim_});

    // Initialize weight
    weight_ = register_parameter("weights", torch::empty({n_blades_, out_channels, in_channels}, torch::requires_grad(false)));

    bias_ = register_parameter("bias", torch::empty({n_blades_, out_channels}, torch::requires_grad(false)));
    

    reset_parameters();
}

void CliffordLinearImpl::reset_parameters() {
    torch::nn::init::kaiming_uniform_(weight_, std::sqrt(5));
    if (has_bias_) {
        auto fans = torch::nn::init::_calculate_fan_in_and_fan_out(weight_);
        auto fan_in = std::get<0>(fans);
        auto bound = 1 / std::sqrt(fan_in);
        torch::nn::init::uniform_(bias_, -bound, bound);
    }
}

torch::Tensor CliffordLinearImpl::_forward(torch::Tensor input) {
    auto B = input.size(0);
    auto I = input.size(2);
    if (I != n_blades_) {
        throw std::invalid_argument("Input size does not match expected dimensions");
    }
    input = input.permute({0, -1, 1});
    input = input.reshape({B, -1});
    torch::Tensor kernel = get_kernel_(weight_, g_).second;
    torch::Tensor output;
    
    if (has_bias_) {
        output = F::linear(input, kernel, bias_.view({-1}));
    } else {
        output = F::linear(input, kernel);
    }
    
    output = output.view({B, I, -1});
    output = output.permute({0, 2, 1});
    return output;
}

std::vector<float> CliffordLinearImpl::forward(std::vector<float>& input, int batch) {
    if (input.size() != static_cast<size_t>(batch * in_channels_ * n_blades_)) {
        throw std::invalid_argument("Input size does not match expected dimensions");
    }
    
    torch::Tensor input_tensor = torch::from_blob(input.data(), {batch, in_channels_, n_blades_});
    input_tensor = _forward(input_tensor);
    return std::vector<float>(input_tensor.data_ptr<float>(), 
                            input_tensor.data_ptr<float>() + input_tensor.numel());
}

std::vector<std::vector<std::vector<float>>> CliffordLinearImpl::get_weight() const {
    std::vector<std::vector<std::vector<float>>> weight;
    weight.reserve(n_blades_);
    
    for (int i = 0; i < n_blades_; i++) {
        std::vector<std::vector<float>> blade;
        blade.reserve(out_channels_);
        
        for (int j = 0; j < out_channels_; j++) {
            std::vector<float> channel(weight_[i][j].data_ptr<float>(), 
                                    weight_[i][j].data_ptr<float>() + in_channels_);
            blade.push_back(std::move(channel));
        }
        weight.push_back(std::move(blade));
    }
    return weight;
}

std::vector<std::vector<float>> CliffordLinearImpl::get_bias() const {
    if (!has_bias_) {
        return {};
    }

    std::vector<std::vector<float>> bias;
    bias.reserve(n_blades_);

    for (int i = 0; i < n_blades_; i++) {
        std::vector<float> channel(bias_[i].data_ptr<float>(), 
                                 bias_[i].data_ptr<float>() + out_channels_);
        bias.push_back(std::move(channel));
    }

    return bias;
}

