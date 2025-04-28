#include "cliffordnorms.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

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

int cholesky(double **orig, int n, double **chol, int ofs = 0)
/*
Modified from https://www.stat.uchicago.edu/~mcpeek/software/CCQLSpackage1.3/cholesky.c
   Do the augmented cholesky decomposition as described in FA Graybill
   (1976) Theory and Application of the Linear Model. The original matrix
   must be symmetric positive definite. The augmentation matrix, or
   series of column vectors, are multiplied by C^-t, where C is the
   upper triangular cholesky matrix, ie C^t * C = M and M is the original
   matrix. Returns with a value of 0 if M is a non-positive definite
   matrix. Returns with a value of 1 with succesful completion.

   Arguments:

   orig (input) double n x n array. The matrix to take the Cholesky
         decomposition of.
   n    (input) integer. Number of rows and columns in orig.
   chol (output) double n x n array. Holds the upper triangular matrix
         C on output. The lower triangular portion remains unchanged.
         This maybe the same as orig, in which case the upper triangular
         portion of orig is overwritten.
   ofs (input) integer. The index of the first element in the matrices.
        Normally this is 0, but commonly is 1 (but may be any integer).
*/
{
    int i, j, k;
    int retval = 1;

    for (i = ofs; i < n + ofs; i++) {
        chol[i][i] = orig[i][i];
        for (k = ofs; k < i; k++) chol[i][i] -= chol[k][i] * chol[k][i];
        if (chol[i][i] <= 0) {
            fprintf(stderr, "\nERROR: non-positive definite matrix!\n");
            printf("\nproblem from %d %f\n", i, chol[i][i]);
            retval = 0;
            return retval;
        }
        chol[i][i] = sqrt(chol[i][i]);

        for (j = i + 1; j < n + ofs; j++) {
            chol[i][j] = orig[i][j];
            for (k = ofs; k < i; k++) chol[i][j] -= chol[k][i] * chol[k][j];
            chol[i][j] /= chol[i][i];
        }
    }

    return retval;
}

torch::Tensor get_feature_cov(torch::Tensor x, bool training = true,
                              py::object py_running_cov = py::none(), double momentum = 0.1) {
    /**
     Computes:
        # if training or running_cov is None:
        #     # B, C, *D, I -> C, I, B, *D
        #     X = x.permute(C_dim, I_dim, B_dim, *D_dims).flatten(2, -1)
        #     # Covariance XX^T matrix of shape C x I x I
        #     cov = torch.matmul(X, X.transpose(-1, -2)) / X.shape[-1]
        #     if running_cov is not None:
        #         running_cov += momentum * (cov.data.permute(1, 2, 0) - running_cov)

        # else:
        #     cov = running_cov.permute(2, 0, 1)

     */
    torch::Tensor running_mean = torch::Tensor();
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
    auto X = x.permute(x_perm).flatten(
        2, -1);  // flatten should copy data around if not correct row order.

    const float *x_ptr = X.const_data_ptr<float>();
    if (!py_running_cov.is_none()) {
        try {
            running_cov = py_running_cov.cast<torch::Tensor>();
            running_cov_ptr = running_cov.mutable_data_ptr<float>();
        } catch (const py::cast_error &e) {
            throw std::runtime_error("Argument 'running_cov' must be a torch.Tensor or None.");
        }
    }

    _get_feature_cov(x_ptr, running_cov_ptr, B, C, D, I, training, momentum, cov_ptr);
    return cov;
}

torch::Tensor whiten_data(torch::Tensor x, bool training = true,
                          // Use py::object to accept None, then convert to tensor or undefined
                          //   py::object py_running_mean = py::none(),
                          py::object py_running_cov = py::none(), double momentum = 0.1,
                          double eps = 1e-5) {
    torch::Tensor running_mean = torch::Tensor();
    torch::Tensor running_cov = torch::Tensor();

    float *running_cov_ptr = nullptr;
    auto cov = torch::empty({x.size(1), x.size(-1), x.size(-1)}, x.options());
    float *cov_ptr = cov.mutable_data_ptr<float>();
    auto x_sizes = x.sizes();
    auto B = x_sizes[0];
    auto C = x_sizes[1];
    auto D = 1;
    auto I = x.size(-1);
    std::vector<int64_t> x_perm(x.dim());
    x_perm[0] = 1;
    x_perm[1] = x.dim() - 1;
    x_perm[2] = 0;
    for (int i = 2; i < x.dim() - 1; i++) {
        D *= x_sizes[i];
        x_perm[i + 1] = i;
    }
    auto X = x.permute(x_perm).flatten(
        2, -1);  // flatten should copy data around if not correct row order.
    const float *x_ptr = X.const_data_ptr<float>();
    if (!py_running_cov.is_none()) {
        try {
            running_cov = py_running_cov.cast<torch::Tensor>();
            running_cov_ptr = running_cov.mutable_data_ptr<float>();
        } catch (const py::cast_error &e) {
            throw std::runtime_error("Argument 'running_cov' must be a torch.Tensor or None.");
        }
    }

    _get_feature_cov(x_ptr, running_cov_ptr, B, C, D, I, training, momentum, cov_ptr);

    // Upper triangle Cholesky decomposition of covariance matrix: U^T U = Cov
    // eye = eps * torch.eye(I, device=cov.device, dtype=cov.dtype).unsqueeze(0)
    // Modified the scale of eps to help prevent the occurence of negative-definite matrices
    // 1e-5 may not fit the scale of matrices with large numbers

    // alignas(64) float eye[C * I * I];

    // for (int c = 0; c < C; c++) {
    //     float max_value = __FLT_MIN__; // Use FLT_MAX from <cfloat> for float max value
    //     for (int i = 0; i < I; i++) {
    //         for (int i2 = 0; i2 < I; i2++) {
    //             max_value = std::max(max_value, cov_ptr[c * I * I + i * I + i2]);
    //         }
    //     }
    //     for (int i = 0; i < I; i++) {
    //         for (int i2 = 0; i2 < I; i2++) {
    //             if (i == i2) {
    //                 eye[c * I * I + i * I + i2] = cov_ptr[c * I * I + i * I + i2] +
    //                 max_value*eps;
    //             } else {
    //                 eye[c * I * I + i * I + i2] = cov_ptr[c * I * I + i * I + i2];
    //             }
    //         }
    //     }
    // }

    return cov;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_g3_group_norm", &clifford_g3_group_norm, "Clifford g3 group normalization");
    m.def("_whiten_data", &whiten_data, "Data whitening utility");
    m.def("_get_feature_mean", &get_feature_mean,
          "Feature mean intermediated utility for whiten_data");
    m.def("_get_feature_cov", &get_feature_cov,
          "Feature covariance intermediated utility for whiten_data");
}
