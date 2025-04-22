#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

/**
 * @brief Computes the 1D Clifford kernel (manual implementation)
 * Kernel dimensions: (N*O) x (N*I) where N=n_blades, O=out_channels, I=in_channels
 * Output `kernel` must be pre-allocated with size (2*O) * (2*I)
 * 
 * @param I input channels 
 * @param O output channels
 * @param g signature dimension
 * @param w layer->weights
 * @param kernel kernel buffer for the kernel matrix
 */
void _get_1d_clifford_kernel(const int I, const int O, const float* g, const float* w, float* kernel) {
    const int N = 2;
    const int KERNEL_COLS = N * I;

    // Equivalent to:
    // k0 = torch::cat({w[0], g[0] * w[1]}, 1);
    // k1 = torch::cat({w[1], w[0]}, 1);
    // k = torch::cat({k0, k1}, 0);

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            kernel[o * KERNEL_COLS + i] = w[0 * O * I + o * I + i];
            kernel[o * KERNEL_COLS + (I + i)] = g[0] * w[1 * O * I + o * I + i];
        }

        for (int i = 0; i < I; ++i) {
            kernel[(O + o) * KERNEL_COLS + i] = w[1 * O * I + o * I + i];
            kernel[(O + o) * KERNEL_COLS + (I + i)] = w[0 * O * I + o * I + i];
        }
    }
}

torch::Tensor get_1d_clifford_kernel(torch::Tensor w, torch::Tensor g) {
    int O = w.size(1);
    int I = w.size(2);
    // TORCH_CHECK(w.dim() >= 2, "Input tensor w must be 2 or 3-dimensional");
    // TORCH_CHECK(g.dim() == 1 && g.size(0) == 1, "Input tensor g must be 1-dimensional with size 1");

    // Get the dimensions of w
    int64_t dims[w.dim()];
    for (int d = 0; d < w.dim(); ++d) {
        dims[d] = w.size(d);
    }
    dims[1] = 2 * O;
    dims[2] = 2 * I;
    auto dim_ref = torch::IntArrayRef(dims + 1, w.dim() - 1);  // we ignore first element

    auto output = torch::empty(dim_ref, w.options());
    const float* w_ptr = w.data_ptr<float>();
    const float* g_ptr = g.data_ptr<float>();
    float* out_ptr = output.data_ptr<float>();

    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, out_ptr);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_get_1d_clifford_kernel", &get_1d_clifford_kernel, "Generate the Clifford kernel for 1d Clifford algebras (C++ version)");
}
