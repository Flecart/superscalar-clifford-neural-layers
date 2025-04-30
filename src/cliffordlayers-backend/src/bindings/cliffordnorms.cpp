#include "cliffordnorms.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>
// #include <torch/linalg.h>

#include <climits>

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

torch::Tensor get_feature_mean(torch::Tensor x, bool training = true,
                               // Use py::object to accept None, then convert to tensor or undefined
                               py::object py_running_mean = py::none(), double momentum = 0.1) {
    torch::Tensor running_mean = torch::Tensor();

    const float *x_ptr = x.const_data_ptr<float>();
    float *running_mean_ptr = nullptr;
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

    auto x_sizes = x.sizes();
    auto B = x_sizes[0];
    auto C = x_sizes[1];
    auto D = 1;
    for (int i = 2; i < x.dim() - 1; i++) {
        D *= x_sizes[i];
    }
    auto I = x.size(-1);

    // std::cout << "is defined " << running_mean.defined() << std::endl;
    _get_feature_mean(x_ptr, running_mean_ptr, B, C, D, I, training, momentum, output_ptr);

    return output;
}

/**
 * @brief Computes the covariance matrix used for whitening.
 *
 * Computes:
 *     # if training or running_cov is None:
 *     #     # B, C, *D, I -> C, I, B, *D
 *     #     X = x.permute(C_dim, I_dim, B_dim, *D_dims).flatten(2, -1)
 *     #     # Covariance XX^T matrix of shape C x I x I
 *     #     cov = torch.matmul(X, X.transpose(-1, -2)) / X.shape[-1]
 *     #     if running_cov is not None:
 *     #         running_cov += momentum * (cov.data.permute(1, 2, 0) - running_cov)
 *
 *     # else:
 *     #     cov = running_cov.permute(2, 0, 1)
 */
torch::Tensor get_feature_cov(torch::Tensor x, bool training = true,
                              py::object py_running_cov = py::none(), double momentum = 0.1) {
    torch::Tensor running_cov = torch::Tensor();

    float *running_cov_ptr = nullptr;
    auto cov = torch::empty({x.size(1), x.size(-1), x.size(-1)}, x.options());
    float *cov_ptr = cov.mutable_data_ptr<float>();
    auto x_sizes = x.sizes();
    auto B = x_sizes[0];
    auto C = x_sizes[1];
    auto D = 1;
    auto I = x.size(-1);

    // compute correct permutation as in python code.
    std::vector<int64_t> x_perm(x.dim());
    x_perm[0] = 1;
    x_perm[1] = x.dim() - 1;
    x_perm[2] = 0;
    for (int i = 2; i < x.dim() - 1; i++) {
        D *= x_sizes[i];
        x_perm[i + 1] = i;
    }
    // I don't know if we should put this into C code...

    auto X = x.permute(x_perm).contiguous().flatten(
        2, -1);  // contiguous + flatten should copy data around if not correct row order.

    const float *x_ptr = X.const_data_ptr<float>();
    // std::cout << "val2 " << X[0][1][0] << std::endl;
    // std::cout << "cc " << xx[0 + B * D] << std::endl;
    // std::cout << "ccx " << xx[0 + 1] << std::endl;
    // std::cout << "cc2 " << x_ptr[0 + B * D] << std::endl;

    if (!py_running_cov.is_none()) {
        try {
            running_cov = py_running_cov.cast<torch::Tensor>();
            running_cov_ptr = running_cov.mutable_data_ptr<float>();
        } catch (const py::cast_error &e) {
            throw std::runtime_error("Argument 'running_cov' must be a torch.Tensor or None.");
        }
    }

    // if (training || running_cov_ptr == nullptr) {
    _get_feature_cov(x_ptr, running_cov_ptr, B, C, D, I, training, momentum, cov_ptr);
    // } else {
    //     cov = running_cov.permute({2, 0, 1});
    // }
    return cov;
}

/**
 * @brief Solves a triangular system to compute the whitened tensor.
 *
 * Computes:
 * x_whiten = torch.linalg.solve_triangular(
 *     U.reshape(*shape, I, I),
 *     x.unsqueeze(-1),
 *     upper=True,
 * ).squeeze(-1)
 */
torch::Tensor chol_solve_triangular(torch::Tensor x, torch::Tensor cov, double eps = 1e-5) {
    auto output = torch::empty_like(x);
    float *output_ptr = output.mutable_data_ptr<float>();
    const float *x_ptr = x.const_data_ptr<float>();
    const float *cov_ptr = cov.const_data_ptr<float>();
    auto x_sizes = x.sizes();
    auto B = x_sizes[0];
    auto C = x_sizes[1];
    auto D = 1;
    auto I = x.size(-1);
    auto U = torch::empty({C, I, I}, x.options());
    float *U_ptr = U.mutable_data_ptr<float>();

    _chol_solve_triangular(cov_ptr, x_ptr, B, C, D, I, U_ptr, output_ptr, eps);

    std::vector<int64_t> x_perm(x.dim() + 1);
    x_perm[0] = 1;
    x_perm[1] = C;
    for (int i = 2; i < x.dim() - 1; i++) {
        x_perm[i] = 1;
    }
    x_perm[x.dim() - 1] = I;
    x_perm[x.dim()] = I;

    // solve_triangular pytorch implementation:
    // Ask TA if we should try to implement this ourselves.
    auto x_whiten =
        torch::linalg_solve_triangular(U.reshape(x_perm), x.unsqueeze(-1), true).squeeze(-1);

    return x_whiten;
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
    auto XNEW = torch::empty_like(x);
    float *X_ptr = XNEW.mutable_data_ptr<float>();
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
    std::vector<int64_t> x_perm(x.dim());
    x_perm[0] = 1;
    x_perm[1] = x.dim() - 1;
    x_perm[2] = 0;
    for (int i = 2; i < x.dim() - 1; i++) {
        D *= x_sizes[i];
        x_perm[i + 1] = i;
    }
    auto I = x.size(-1);

    // std::cout << "is defined " << running_mean.defined() << std::endl;
    _get_feature_mean(x_ptr, running_mean_ptr, B, C, D, I, training, momentum, X_ptr);

    auto cov = torch::empty({x.size(1), x.size(-1), x.size(-1)}, x.options());
    float *cov_ptr = cov.mutable_data_ptr<float>();

    // compute correct permutation as in python code.
    // I don't know if we should put this into C code...
    auto X = XNEW.permute(x_perm).flatten(
        2, -1);  // flatten should copy data around if not correct row order.

    const float *x_ptr_new = X.const_data_ptr<float>();

    _get_feature_cov(x_ptr_new, running_cov_ptr, B, C, D, I, training, momentum, cov_ptr);

    auto output = torch::empty_like(x);
    float *output_ptr = output.mutable_data_ptr<float>();
    auto U = torch::empty({C, I, I}, x.options());
    float *U_ptr = U.mutable_data_ptr<float>();
    // part that could be optimized but we do not.
    _chol_solve_triangular(cov_ptr, x_ptr_new, B, C, D, I, U_ptr, output_ptr, eps);

    // I was trying to implement this part in CPP
    // auto eye = eps * torch::einsum("ij,k->kij", {A, max_values});
    // auto U = torch::linalg_cholesky(cov + eye).t();
    // auto x_whiten = torch::linalg::solve_triangular(
    //     U.reshape({C, I, I}), x.unsqueeze(-1), /*upper=*/true, true, false);

    return output;
}

// Optimization idea: weight is usually a sparse matrix, also bias!?!?
torch::Tensor matmul(torch::Tensor weight, torch::Tensor x, torch::Tensor bias) {
    // here weight has dimensions 1, C, 1..., I, I
    const float *x_ptr = x.const_data_ptr<float>();
    const float *w_ptr = weight.const_data_ptr<float>();
    const float *b_ptr = bias.const_data_ptr<float>();

    const int B = x.size(0);
    const int C = x.size(1);
    int _D = 1;
    for (int i = 2; i < x.dim() - 1; i++) {
        _D *= x.size(i);
    }
    const int D = _D;
    const int I = x.size(-1);

    auto output = torch::empty_like(x);
    float *output_ptr = output.mutable_data_ptr<float>();

    _matmul(x_ptr, w_ptr, b_ptr, B, C, D, I, output_ptr);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_group_norm", &clifford_g3_group_norm, "Clifford g3 group normalization");
    m.def("_whiten_data", &whiten_data, "Data whitening utility");
    m.def("_get_feature_mean", &get_feature_mean,
          "Feature mean intermediated utility for whiten_data");
    m.def("_get_feature_cov", &get_feature_cov,
          "Feature covariance intermediated utility for whiten_data");
    m.def("_chol_solve_triangular", &chol_solve_triangular,
          "Cholesky solve triangular utility for whiten_data");
    m.def("_matmul", &matmul, "Matrix multiplication utility for whiten_data");
}
