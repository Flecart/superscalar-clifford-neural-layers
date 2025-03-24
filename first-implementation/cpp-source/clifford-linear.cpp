// #include <pybind11/pybind11.h>
// #include <pybind11/stl.h>
#include <torch/torch.h>
#include <vector>
#include <iostream>

// .namespace py = pybind11;
std::pair<int, torch::Tensor> get_1d_clifford_kernel(torch::Tensor w, torch::Tensor g) {

    // k0 = torch.cat([w[0], g[0] * w[1]], dim=1)
    // k1 = torch.cat([w[1], w[0]], dim=1)
    // k = torch.cat([k0, k1], dim=0)
    // weight output of shape `(d~output~ * 2, d~input~ * 2, ...)

    torch::Tensor k0 = torch::cat({w[0], g[0] * w[1]}, 1);
    torch::Tensor k1 = torch::cat({w[1], w[0]}, 1);
    torch::Tensor k = torch::cat({k0, k1}, 0);

    return {1, k};
}

std::pair<int, torch::Tensor> get_2d_clifford_kernel(torch::Tensor w, torch::Tensor g) {

// k0 = torch.cat([w[0], g[0] * w[1], g[1] * w[2], -g[0] * g[1] * w[3]], dim=1)
// k1 = torch.cat([w[1], w[0], -g[1] * w[3], g[1] * w[2]], dim=1)
// k2 = torch.cat([w[2], g[0] * w[3], w[0], -g[0] * w[1]], dim=1)
// k3 = torch.cat([w[3], w[2], -w[1], w[0]], dim=1)
// k = torch.cat([k0, k1, k2, k3], dim=0)

    torch::Tensor k0 = torch::cat({w[0], g[0] * w[1], g[1] * w[2], -g[0] * g[1] * w[3]}, 1);
    torch::Tensor k1 = torch::cat({w[1], w[0], -g[1] * w[3], g[1] * w[2]}, 1);
    torch::Tensor k2 = torch::cat({w[2], g[0] * w[3], w[0], -g[0] * w[1]}, 1);
    torch::Tensor k3 = torch::cat({w[3], w[2], -w[1], w[0]}, 1);
    torch::Tensor k = torch::cat({k0, k1, k2, k3}, 0);


    return {4, k};
}

std::pair<int, torch::Tensor> get_3d_clifford_kernel(torch::Tensor w, torch::Tensor g) {

/*

k0 = torch.cat(
    [
        w[0],
        w[1] * g[0],
        w[2] * g[1],
        w[3] * g[2],
        -w[4] * g[0] * g[1],
        -w[5] * g[0] * g[2],
        -w[6] * g[1] * g[2],
        -w[7] * g[0] * g[1] * g[2],
    ],
    dim=1,
)
k1 = torch.cat(
    [w[1], w[0], -w[4] * g[1], -w[5] * g[2], w[2] * g[1], w[3] * g[2], -w[7] * g[1] * g[2], -w[6] * g[2] * g[1]],
    dim=1,
)
k2 = torch.cat(
    [w[2], w[4] * g[0], w[0], -w[6] * g[2], -w[1] * g[0], w[7] * g[0] * g[2], w[3] * g[2], w[5] * g[2] * g[0]],
    dim=1,
)
k3 = torch.cat(
    [w[3], w[5] * g[0], w[6] * g[1], w[0], -w[7] * g[0] * g[1], -w[1] * g[0], -w[2] * g[1], -w[4] * g[0] * g[1]],
    dim=1,
)
k4 = torch.cat([w[4], w[2], -w[1], g[2] * w[7], w[0], -w[6] * g[2], w[5] * g[2], w[3] * g[2]], dim=1)
k5 = torch.cat([w[5], w[3], -w[7] * g[1], -w[1], w[6] * g[1], w[0], -w[4] * g[1], -w[2] * g[1]], dim=1)
k6 = torch.cat([w[6], w[7] * g[0], w[3], -w[2], -w[5] * g[0], w[4] * g[0], w[0], w[1] * g[0]], dim=1)
k7 = torch.cat([w[7], w[6], -w[5], w[4], w[3], -w[2], w[1], w[0]], dim=1)
k = torch.cat([k0, k1, k2, k3, k4, k5, k6, k7], dim=0)
*/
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

struct CliffordLinearImpl : torch::nn::Module {
private:
        int in_channels_;
        int out_channels_;
        int dim_;
        int n_blades_;
        bool has_bias_;
        torch::Tensor g_;
        torch::Tensor weight_;
        torch::Tensor bias_;

        std::pair<int, torch::Tensor> (*get_kernel_)(torch::Tensor, torch::Tensor);


public:
    CliffordLinearImpl(int in_channels, int out_channels, std::vector<float> g, bool bias = true) 
        : in_channels_(in_channels), out_channels_(out_channels), has_bias_(bias) {

        // Initialize signature
        std::cout << "Signature:" << std::endl;
        dim_ = g.size();
        switch (dim_)
        {
        case 1:
            std::cout << "1D Clifford algebra" << std::endl;
            n_blades_ = 2;
            this->get_kernel_ = get_1d_clifford_kernel;
            break;
        case 2:
            std::cout << "2D Clifford algebra" << std::endl;
            n_blades_ = 4;
            this->get_kernel_ = get_2d_clifford_kernel;
            break;
        case 3:
            std::cout << "3D Clifford algebra" << std::endl;
            n_blades_ = 8;
            this->get_kernel_ = get_3d_clifford_kernel;
            break;
        default:
            std::cout << "Unsupported Clifford algebra: Wrong Clifford signature" << std::endl;
            break;
        }

        // Initialize g
        g_ = torch::from_blob(g.data(), {dim_});

        // initialize weight
        weight_ = register_parameter("weights", torch::empty({n_blades_, out_channels, in_channels}, torch::requires_grad(false)));

        if (bias) {
            this->bias_ = register_parameter("bias", torch::empty({n_blades_, out_channels}, torch::requires_grad(false)));
        } else {
            this->bias_ = torch::Tensor();
        }

        this->reset_parameters();
    }

    void reset_parameters() {
        torch::nn::init::kaiming_uniform_(weight_, std::sqrt(5));
        if (has_bias_) {
            auto fans = torch::nn::init::_calculate_fan_in_and_fan_out(weight_);
            auto fan_in = std::get<0>(fans);
            auto bound = 1 / std::sqrt(fan_in);
            torch::nn::init::uniform_(bias_, -bound, bound);
        }
    }

    torch::Tensor _forward(torch::Tensor input) {
        input = input.permute({0, 2, 1});
        input = input.reshape({input.size(0), -1});
        torch::Tensor kernel = get_kernel_(weight_, g_).second;
        // take transpose of kernel
        kernel = kernel.permute({1, 0});
        torch::Tensor output = torch::matmul(input, kernel);
        if (has_bias_) {
            torch::Tensor bias = bias_.reshape({-1});
            output += bias;
        }
        output = output.reshape({input.size(0), n_blades_, out_channels_});
        output = output.permute({0, 2, 1});
        return output;
    }

    std::vector<float> forward(std::vector<float> input, int batch) {
        torch::Tensor input_tensor = torch::from_blob(input.data(), {batch, in_channels_, n_blades_});
        input_tensor = _forward(input_tensor);
        std::vector<float> output(input_tensor.data_ptr<float>(), input_tensor.data_ptr<float>() + input_tensor.numel());
        return output;
    }

    // add weight and bias getters
    std::vector<float> get_weight() {
        return std::vector<float>(weight_.data_ptr<float>(), weight_.data_ptr<float>() + weight_.numel());
    }

    std::vector<float> get_bias() {
        if (!has_bias_) {
            return std::vector<float>();
        }
        return std::vector<float>(bias_.data_ptr<float>(), bias_.data_ptr<float>() + bias_.numel());
    }
};

int main() {
    int in_channels = 8;
    int out_channels = 16;
    CliffordLinearImpl model(in_channels, out_channels, {-1}, true);

    torch::Tensor input = torch::randn({4, in_channels, 2});
    auto output = model._forward(input);
    std::cout << output.sizes() << std::endl;
    std::cout << std::endl;
    return 0;
}

// TORCH_MODULE(CliffordLinear);

// PYBIND11_MODULE(clifford_linear, m) {
//     m.doc() = "pybind11 clifford linear plugin";
    
//     py::class_<CliffordLinearImpl, std::shared_ptr<CliffordLinearImpl>>(m, "CliffordLinear")
//         .def(py::init<int, int, std::vector<float>, bool>())
//         .def("forward", &CliffordLinearImpl::forward)
//         .def("get_weight", &CliffordLinearImpl::get_weight)
//         .def("get_bias", &CliffordLinearImpl::get_bias);
// }