#include "cliffordnorms.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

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

torch::Tensor clifford_g3_group_norm(torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
                                     const int num_features) {
    const int N = x.size(0);
    const int G = x.size(1);
    const int D = x.size(2);
    const int I = x.size(3);

    TORCH_CHECK(!x.is_cuda(),
                "x must be a CPU tensor: group norm was called with cuda tensors, the "
                "efficient computation should only be done for CPU tensors");
    auto output = torch::empty_like(x);
    const float *x_ptr = x.const_data_ptr<float>();
    const float *w_ptr = weight.const_data_ptr<float>();
    const float *b_ptr = bias.const_data_ptr<float>();
    float *output_ptr = output.mutable_data_ptr<float>();

    _clifford_g3_group_norm(x_ptr, w_ptr, b_ptr, num_features, N, G, D, I, output_ptr);

    return output;
}

torch::Tensor whiten_data(torch::Tensor x, bool training = true,
                          // Use py::object to accept None, then convert to tensor or undefined
                          py::object py_running_mean = py::none(),
                          py::object py_running_cov = py::none(), double momentum = 0.1,
                          double eps = 1e-5) {
    torch::Tensor running_mean = torch::Tensor();
    torch::Tensor running_cov = torch::Tensor();

    const float *x_ptr = x.const_data_ptr<float>();
    float *running_mean_ptr = nullptr;
    float *running_cov_ptr = nullptr;
    auto output = torch::empty_like(x);
    float *output_ptr = output.mutable_data_ptr<float>();
    if (!py_running_mean.is_none()) {
        try {
            running_mean = py_running_mean.cast<torch::Tensor>();
            running_mean_ptr = running_mean.mutable_data_ptr<float>();
        } catch (const py::cast_error &e) {
            throw std::runtime_error("Argument 'running_mean' must be a torch.Tensor or None.");
        }
    }
    if (!py_running_cov.is_none()) {
        try {
            running_cov = py_running_cov.cast<torch::Tensor>();
            running_cov_ptr = running_cov.mutable_data_ptr<float>();
        } catch (const py::cast_error &e) {
            throw std::runtime_error("Argument 'running_cov' must be a torch.Tensor or None.");
        }
    }

    auto x_sizes = x.sizes();
    auto B = x_sizes[0];
    auto C = x_sizes[1];
    auto D = 1;
    for (int i = 2; i < x.dim() - 1; i++) {
        D *= x_sizes[i];
    }
    auto I = x.size(-1);

    // std::cout << "is defined " << running_mean.defined() << std::endl;

    auto mean = torch::empty({C, I}, x.options());
    float *mean_ptr = mean.mutable_data_ptr<float>();
    if (training || running_mean_ptr == nullptr) {
        const float num_elements = D * B;
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < I; i++) {
                float curr_mean = 0.0f;
                for (int b = 0; b < B; b++) {
                    for (int d = 0; d < D; d++) {
                        int idx = b * C * D * I + c * D * I + d * I + i;
                        curr_mean += x_ptr[idx];
                    }
                }
                mean_ptr[c * I + i] = curr_mean / num_elements;
            }
        }
        if (running_mean_ptr != nullptr) {
            // running_mean += momentum * (mean.permute({1, 0}) - running_mean);
            for (int i = 0; i < I; i++) {
                for (int c = 0; c < C; c++) {
                    float tmp = running_mean_ptr[i * C + c];
                    running_mean_ptr[i * C + c] = tmp + momentum * (mean_ptr[c * I + i] - tmp);
                }
            }
        }
    } else {
        // explicitly computing: mean = running_mean.permute({1, 0});
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < I; i++) {
                mean_ptr[c * I + i] = running_mean_ptr[i * C + c];
            }
        }
    }

    for (int c = 0; c < C; c++) {
        for (int i = 0; i < I; i++) {
            for (int b = 0; b < B; b++) {
                for (int d = 0; d < D; d++) {
                    int idx = b * C * D * I + c * D * I + d * I + i;
                    output_ptr[idx] = x_ptr[idx] - mean_ptr[c * I + i];
                }
            }
        }
    }

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_group_norm", &clifford_g3_group_norm, "Clifford g3 group normalization");
    m.def("_whiten_data", &whiten_data, "Data whitening utility");
}
