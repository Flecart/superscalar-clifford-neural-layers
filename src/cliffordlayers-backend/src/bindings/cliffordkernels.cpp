#include "cliffordkernels.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "utils.h"

namespace py = pybind11;

torch::Tensor get_1d_clifford_kernel(torch::Tensor w, torch::Tensor g) {
    enforce_cpu_and_contiguous(w, g);

    // Get the dimensions of w
    int output_dim = w.dim() - 1;
    int64_t dims[output_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 2 * O;
    dims[1] = 2 * I;

    for (int d = 2; d < output_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d];
    }

    auto dim_ref = torch::IntArrayRef(dims, output_dim);

    auto output = torch::empty(dim_ref, w.options());
    const float *w_ptr = w.data_ptr<float>();
    const float *g_ptr = g.data_ptr<float>();
    float *out_ptr = output.data_ptr<float>();

    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, out_ptr);
    return output;
}

torch::Tensor get_2d_clifford_kernel(torch::Tensor w, torch::Tensor g) {
    enforce_cpu_and_contiguous(w, g);

    // Get the dimensions of w
    int output_dim = w.dim() - 1;
    int64_t dims[output_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 4 * O;
    dims[1] = 4 * I;

    for (int d = 2; d < output_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d];  // Accumulate the product of dimensions
    }

    auto dim_ref = torch::IntArrayRef(dims, output_dim);
    auto output = torch::empty(dim_ref, w.options());

    const float *w_ptr = w.data_ptr<float>();
    const float *g_ptr = g.data_ptr<float>();
    float *out_ptr = output.data_ptr<float>();

    _get_2d_clifford_kernel(I, O, g_ptr, w_ptr, out_ptr);
    return output;
}

torch::Tensor get_2d_clifford_rotation_kernel(torch::Tensor w, torch::Tensor g) {
    enforce_cpu_and_contiguous(w, g);

    // Get the dimensions of w
    int output_dim = w.dim() - 1;
    int64_t dims[output_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 4 * O;
    dims[1] = 4 * I;

    for (int d = 2; d < output_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d];  // Accumulate the product of dimensions
    }

    auto dim_ref = torch::IntArrayRef(dims, output_dim);
    auto output = torch::empty(dim_ref, w.options());

    const float *w_ptr = w.data_ptr<float>();
    const float *g_ptr = g.data_ptr<float>();
    float *out_ptr = output.data_ptr<float>();

    _get_2d_clifford_rotation_kernel(I, O, g_ptr, w_ptr, out_ptr);
    return output;
}

torch::Tensor get_3d_clifford_kernel(torch::Tensor w, torch::Tensor g) {
    enforce_cpu_and_contiguous(w, g);

    // Get the dimensions of w
    int output_dim = w.dim() - 1;
    int64_t dims[output_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 8 * O;
    dims[1] = 8 * I;

    for (int d = 2; d < output_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d];  // Accumulate the product of dimensions
    }

    auto dim_ref = torch::IntArrayRef(dims, output_dim);
    auto output = torch::empty(dim_ref, w.options());

    const float *w_ptr = w.data_ptr<float>();
    const float *g_ptr = g.data_ptr<float>();
    float *out_ptr = output.data_ptr<float>();

    _get_3d_clifford_kernel(I, O, g_ptr, w_ptr, out_ptr);
    return output;
}

torch::Tensor get_clifford_g3_kernel(torch::Tensor w) {
    enforce_cpu_and_contiguous(w);

    int output_dim = w.dim() - 1;
    int64_t dims[output_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 3 * O;
    dims[1] = 3 * I;

    for (int d = 2; d < output_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d];  // Accumulate the product of dimensions
    }

    auto dim_ref = torch::IntArrayRef(dims, output_dim);
    auto output = torch::empty(dim_ref, w.options());

    const float *w_ptr = w.data_ptr<float>();
    float *out_ptr = output.data_ptr<float>();

    _get_clifford_g3_kernel(I, O, w_ptr, out_ptr);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_get_1d_clifford_kernel", &get_1d_clifford_kernel,
          "Clifford kernel for 1d Clifford algebras");
    m.def("_get_2d_clifford_kernel", &get_2d_clifford_kernel,
          "Clifford kernel for 2d Clifford algebras");
    m.def("_get_2d_clifford_rotation_kernel", &get_2d_clifford_rotation_kernel,
          "Clifford rotation kernel for 2d Clifford algebras");
    m.def("_get_3d_clifford_kernel", &get_3d_clifford_kernel,
          "Clifford kernel for 3d Clifford algebras");
    m.def("_get_clifford_g3_kernel", &get_clifford_g3_kernel,
          "Clifford kernel to make features into vectors in G3 group.");
}
