#pragma once

#include <torch/torch.h>
#include <vector>
#include <iostream>

// Forward declarations of kernel functions
// std::pair<int, torch::Tensor> get_1d_clifford_kernel(torch::Tensor w, torch::Tensor g);
// std::pair<int, torch::Tensor> get_2d_clifford_kernel(torch::Tensor w, torch::Tensor g);
// std::pair<int, torch::Tensor> get_3d_clifford_kernel(torch::Tensor w, torch::Tensor g);

struct CliffordLinearImpl : torch::nn::Module {
    int in_channels_;
    int out_channels_;
    int dim_;
    int n_blades_;
    bool has_bias_;
    torch::Tensor g_;
    torch::Tensor weight_;
    torch::Tensor bias_;
    std::pair<int, torch::Tensor> (*get_kernel_)(const torch::Tensor&, const torch::Tensor&);

    CliffordLinearImpl(int in_channels, int out_channels, std::vector<float> g, bool bias = true);
    void reset_parameters();
    torch::Tensor _forward(torch::Tensor input);
    std::vector<float> forward(std::vector<float> &input, int batch);
    std::vector<std::vector<std::vector<float>>> get_weight() const;
    std::vector<std::vector<float>> get_bias() const;
};

// TORCH_MODULE(CliffordLinear);
