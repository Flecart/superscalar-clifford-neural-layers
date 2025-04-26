#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;
void _clifford_g3_group_norm(const float *x, const float *weight,
                             const float *bias, const int num_features,
                             const int N, const int G, const int D, const int I,
                             float *output) {
    // Implementation of the Clifford g3 group norm
    // This is a placeholder for the actual implementation

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < G; ++g) {
            for (int i = 0; i < I; ++i) {
                int idx = n * G * D * I + g * D * I + i;
                float mean = 0.0f;
                for (int j = 0; j < D; ++j) {
                    mean += x[idx + j * I];
                }
                mean /= D;
                for (int j = 0; j < D; ++j) {
                    int idx_j = idx + j * I;
                    output[idx_j] = (x[idx_j] - mean);
                }
            }
        }
    }

    const int new_D = G * D / num_features;

    for (int n = 0; n < N; ++n) {
        for (int d = 0; d < new_D; ++d) {
            for (int i = 0; i < I; ++i) {
                int idx = n * num_features * new_D * I + d * I + i;
                for (int g = 0; g < num_features; ++g) {
                    int idx_j = idx + g * new_D * I;
                    output[idx_j] =
                        (output[idx_j] * weight[g]) + bias[g * I + i];
                }
            }
        }
    }
}

void debug_tensor(torch::Tensor &x, const std::string &name = "x") {
    std::cout << "Tensor: " << name << std::endl;
    std::cout << "size: " << x.sizes() << std::endl;
    std::cout << "dtype: " << x.dtype() << std::endl;
    std::cout << "device: " << x.device() << std::endl;
    std::cout << "numel: " << x.numel() << std::endl;
    std::cout << "is contiguous: " << x.is_contiguous() << std::endl;
    std::cout << "is_cuda: " << x.is_cuda() << std::endl;
    std::cout << "is_mkldnn: " << x.is_mkldnn() << std::endl;
    std::cout << "is_sparse: " << x.is_sparse() << std::endl;
    std::cout << "is_quantized: " << x.is_quantized() << std::endl;
    std::cout << "is_pinned: " << x.is_pinned() << std::endl;
}

torch::Tensor clifford_g3_group_norm(torch::Tensor x, torch::Tensor weight,
                                     torch::Tensor bias,
                                     const int num_features) {
    const int N = x.size(0);
    const int G = x.size(1);
    const int D = x.size(2);
    const int I = x.size(3);

    TORCH_CHECK(
        !x.is_cuda(),
        "x must be a CPU tensor: group norm was called with cuda tensors, the "
        "efficient computation should only be done for CPU tensors");
    auto output = torch::empty_like(x);
    const float *x_ptr = x.const_data_ptr<float>();
    const float *w_ptr = weight.const_data_ptr<float>();
    const float *b_ptr = bias.const_data_ptr<float>();
    float *output_ptr = output.mutable_data_ptr<float>();

    _clifford_g3_group_norm(x_ptr, w_ptr, b_ptr, num_features, N, G, D, I,
                            output_ptr);

    return output;
}

void _whiten_data();

torch::Tensor whiten_data(
    torch::Tensor x, bool training = true,
    // Use py::object to accept None, then convert to tensor or undefined
    py::object py_running_mean = py::none(),
    py::object py_running_cov = py::none(), double momentum = 0.1,
    double eps = 1e-5) {

    torch::Tensor running_mean = torch::Tensor();
    torch::Tensor running_cov = torch::Tensor();

    const float *x_ptr = x.const_data_ptr<float>();
    const float *running_mean_ptr = nullptr;
    const float *running_cov_ptr = nullptr;
    auto output = torch::empty_like(x);
    float *output_ptr = output.mutable_data_ptr<float>();
    if (!py_running_mean.is_none()) {
        try {
            running_mean = py_running_mean.cast<torch::Tensor>();
            running_mean_ptr = running_mean.const_data_ptr<float>();
        } catch (const py::cast_error &e) {
            throw std::runtime_error(
                "Argument 'running_mean' must be a torch.Tensor or None.");
        }
    }
    if (!py_running_cov.is_none()) {
        try {
            running_cov = py_running_cov.cast<torch::Tensor>();
            running_cov_ptr = running_cov.const_data_ptr<float>();
        } catch (const py::cast_error &e) {
            throw std::runtime_error(
                "Argument 'running_cov' must be a torch.Tensor or None.");
        }
    }

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_group_norm", &clifford_g3_group_norm,
          "Generate the Clifford g3 group norm (C++ version)");
    m.def("_whiten_data", &whiten_data, "Whiten data (C++ version)");
}
