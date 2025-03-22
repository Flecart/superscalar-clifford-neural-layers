#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>
#include <vector>
#include <iostream>

namespace py = pybind11;

struct CliffordLinearImpl : torch::nn::Module {
private:
        int in_features_;
        int out_features_;
        int n_blades_;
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
    CliffordLinearImpl(int in_features, int out_features, int n_blades) 
        : in_features_(in_features), out_features_(out_features), n_blades_(n_blades) {
        std::cout << "Constructor called with in_features=" << in_features 
                  << ", out_features=" << out_features 
                  << ", n_blades=" << n_blades << std::endl;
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