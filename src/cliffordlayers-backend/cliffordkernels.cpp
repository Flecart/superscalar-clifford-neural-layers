#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

/**
 * @brief Computes the 1D Clifford kernel
 * Kernel dimensions: (N*O) x (N*I) where N=n_blades, O=out_channels,
 * I=in_channels Output `kernel` must be pre-allocated with size (2*O) * (2*I)
 *
 * @param I input channels
 * @param O output channels
 * @param g signature array
 * @param w weights array
 * @param kernel kernel output array
 */
void _get_1d_clifford_kernel(const int I, const int O, const float *g,
                             const float *w, float *kernel) {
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

/**
 * @brief Wrapper for _get_1d_clifford_kernel
 *
 * @param w weight tensor
 * @param g signature tensor
 * @param w weights array
 * @return kernel tensor
 */
torch::Tensor get_1d_clifford_kernel(torch::Tensor w, torch::Tensor g) {
    // Get the dimensions of w
    TORCH_CHECK(
        !w.is_cuda(),
        "w must be a CPU tensor: clifford kernel was called with cuda tensors, "
        "the efficient computation should only be done for CPU tensors");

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

/**
 * @brief Computes the 2D Clifford kernel
 * Kernel dimensions: (N*O*I)  where N=n_blades=4, O=out_channels, I=in_channels
 * Output `kernel` must be pre-allocated with size (N*O*I)
 *
 * @param I input channels
 * @param O output channels
 * @param g signature array
 * @param w weights array
 * @param kernel kernel output array
 */
void _get_2d_clifford_kernel(const int I, const int O, const float *g,
                             const float *w, float *kernel) {
    const int N = 4; // n_blades
    const int KERNEL_COLS = N * I;

    const float *w0 = w + 0 * O * I;
    const float *w1 = w + 1 * O * I;
    const float *w2 = w + 2 * O * I;
    const float *w3 = w + 3 * O * I;
    float g0 = g[0];
    float g1 = g[1];

    // Equivalent to:
    // k0 = torch.cat([w[0], g[0] * w[1], g[1] *
    //                w[2], -g[0] * g[1] * w[3]], dim=1)
    // k1 = torch.cat([w[1], w[0], -g[1] * w[3], g[1] * w[2]], dim=1)
    // k2 = torch.cat([w[2], g[0] * w[3], w[0], -g[0] * w[1]], dim=1)
    // k3 = torch.cat([w[3], w[2], -w[1], w[0]], dim=1)
    // k = torch.cat([k0, k1, k2, k3], dim=0)

    for (int o = 0; o < O; ++o) {

        int row_base0 = o * KERNEL_COLS;
        int row_base1 = (O + o) * KERNEL_COLS;
        int row_base2 = (2 * O + o) * KERNEL_COLS;
        int row_base3 = (3 * O + o) * KERNEL_COLS;

        for (int i = 0; i < I; ++i) {
            kernel[row_base0 + 0 * I + i] = w0[o * I + i];
            kernel[row_base0 + 1 * I + i] = g0 * w1[o * I + i];
            kernel[row_base0 + 2 * I + i] = g1 * w2[o * I + i];
            kernel[row_base0 + 3 * I + i] = -g0 * g1 * w3[o * I + i];

            kernel[row_base1 + 0 * I + i] = w1[o * I + i];
            kernel[row_base1 + 1 * I + i] = w0[o * I + i];
            kernel[row_base1 + 2 * I + i] = -g1 * w3[o * I + i];
            kernel[row_base1 + 3 * I + i] = g1 * w2[o * I + i];

            kernel[row_base2 + 0 * I + i] = w2[o * I + i];
            kernel[row_base2 + 1 * I + i] = g0 * w3[o * I + i];
            kernel[row_base2 + 2 * I + i] = w0[o * I + i];
            kernel[row_base2 + 3 * I + i] = -g0 * w1[o * I + i];

            kernel[row_base3 + 0 * I + i] = w3[o * I + i];
            kernel[row_base3 + 1 * I + i] = w2[o * I + i];
            kernel[row_base3 + 2 * I + i] = -w1[o * I + i];
            kernel[row_base3 + 3 * I + i] = w0[o * I + i];
        }
    }
}

/**
 * @brief Wrapper for _get_2d_clifford_kernel
 *
 * @param w weight tensor
 * @param g signature tensor
 * @param w weights array
 * @return kernel tensor
 */
torch::Tensor get_2d_clifford_kernel(torch::Tensor w, torch::Tensor g) {
    // Get the dimensions of w
    int output_dim = w.dim() - 1;
    int64_t dims[output_dim];
    int O = w.size(1);
    int I = w.size(2);
    dims[0] = 4 * O;
    dims[1] = 4 * I;

    for (int d = 2; d < output_dim; ++d) {
        dims[d] = w.size(d + 1);
        I *= dims[d]; // Accumulate the product of dimensions
    }

    auto dim_ref = torch::IntArrayRef(dims, output_dim);
    auto output = torch::empty(dim_ref, w.options());

    const float *w_ptr = w.data_ptr<float>();
    const float *g_ptr = g.data_ptr<float>();
    float *out_ptr = output.data_ptr<float>();

    _get_2d_clifford_kernel(I, O, g_ptr, w_ptr, out_ptr);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "_get_1d_clifford_kernel", &get_1d_clifford_kernel,
        "Generate the Clifford kernel for 1d Clifford algebras (C++ version)");
    m.def(
        "_get_2d_clifford_kernel", &get_2d_clifford_kernel,
        "Generate the Clifford kernel for 2d Clifford algebras (C++ version)");
}
