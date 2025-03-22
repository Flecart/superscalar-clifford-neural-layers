#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>
#include <vector>
#include <iostream>

namespace py = pybind11;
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
        int in_features_;
        int out_features_;
        int dim_;
        int n_blades_;
        torch::Tensor g_;
        torch::Tensor weight_;
        torch::Tensor bias_;

        std::pair<int, torch::Tensor> (*get_kernel_)(torch::Tensor, torch::Tensor);

    torch::Tensor _forward(torch::Tensor input) {
        try {
            std::cout << "Input tensor info in C++:" << std::endl;
            std::cout << "- Dimensions: " << input.dim() << std::endl;
            std::cout << "- Shape: [";
            for (size_t i = 0; i < input.dim(); ++i) {
                std::cout << input.size(i) << (i < input.dim()-1 ? ", " : "");
            }
            std::cout << "]" << std::endl;
            
            // Add batch dimension if needed
            if (input.dim() == 1) {
                input = input.unsqueeze(0);
            }
            
            // Ensure input is float32 and contiguous
            input = input.to(torch::kFloat32).contiguous();
            
            // For now, just return the input tensor
            return input;
        } catch (const std::exception& e) {
            std::cerr << "Error in forward pass: " << e.what() << std::endl;
            throw;
        }
    }




public:
    CliffordLinearImpl(int in_features, int out_features, int n_blades, std::vector<float> g) 
        : in_features_(in_features), out_features_(out_features), n_blades_(n_blades) {
        std::cout << "Constructor called with in_features=" << in_features 
                  << ", out_features=" << out_features 
                  << ", n_blades=" << n_blades << std::endl;

        // Initialize signature
        std::cout << "Signature:" << std::endl;
        dim_ = g.size();
        switch (dim_)
        {
        case 1:
            std::cout << "1D Clifford algebra" << std::endl;
            n_blades_ = 1;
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
        // initialize bias
    }

    std::vector<float> forward(std::vector<float> input) {
        torch::Tensor input_tensor = torch::from_blob(input.data(), {1, in_features_});
        input_tensor = _forward(input_tensor);
        std::vector<float> output(input_tensor.data_ptr<float>(), input_tensor.data_ptr<float>() + input_tensor.numel());
        return output;
    }
};

TORCH_MODULE(CliffordLinear);

PYBIND11_MODULE(clifford_linear, m) {
    m.doc() = "pybind11 clifford linear plugin";
    
    py::class_<CliffordLinearImpl, std::shared_ptr<CliffordLinearImpl>>(m, "CliffordLinear")
        .def(py::init<int, int, int>())
        .def("forward", &CliffordLinearImpl::forward, py::arg("input"));
}