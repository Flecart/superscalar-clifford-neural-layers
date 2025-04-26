#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;
void _clifford_linear_forward_c(const float *input, const float *kernel,
                                float *output, int in_channels,
                                int out_channels, int batch_size, int n_blades,
                                const float *bias = nullptr) {
    const int N = n_blades; // same as n_blades.
    const int I = in_channels;

    const int FEATURES_IN = N * I;
    const int FEATURES_OUT = out_channels;

    //    Perform the matrix multiplication: output_flat = input_flat @ kernel^T
    //    + bias_flat input_flat: (B, channels, blades), but computations hould
    //    be done on the transpose kernel:     (FEATURES_OUT, FEATURES_IN)
    //    bias_flat:  (FEATURES_OUT)
    //    output_flat:(B, FEATURES_OUT)

    for (int b = 0; b < batch_size; ++b) {
        const float *current_input_batch = &input[b * FEATURES_IN];
        float *current_output_batch = &output[b * FEATURES_OUT];

        for (int j = 0; j < FEATURES_OUT; ++j) {
            float sum = 0.0f;

            for (int k = 0; k < FEATURES_IN; ++k) {
                float kernel_val = kernel[(long)j * FEATURES_IN + k];
                float input_val =
                    current_input_batch[(k % I) * N +
                                        (k / I)]; // ATTENTION: it is not rare
                                                  // that N is a power of two,
                                                  // not much cache friendly,
                                                  // optimize this later.
                sum += input_val * kernel_val;
            }

            if (bias != nullptr) {
                sum += bias[j];
            }

            current_output_batch[j] = sum;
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
torch::Tensor clifford_linear_forward_c(torch::Tensor x, torch::Tensor kernel,
                                        torch::Tensor bias = {}) {
    const int B = x.size(0);
    const int I = x.size(1);
    const int n_blades = x.size(2);
    const int O = kernel.size(0);

    TORCH_CHECK(
        !x.is_cuda(),
        "x must be a CPU tensor: clifford linear was called with cuda tensors, "
        "the efficient computation should only be done for CPU tensors");
    const float *x_ptr = x.const_data_ptr<float>();
    // permute does not change the actual data disposition.
    // x = x.permute({0, 2, 1});
    // x = x.reshape({B, -1});
    // x = x.flatten().contiguous();  // very slow, copies everything, but keeps
    // it row majored with current format if not correct format, if you
    // uncomment this, you would need to change the access pattern to [k] inside
    // the function.

    // Here is some debugging prints for data layout.
    // x_ptr = x.const_data_ptr<float>();
    // std::cout << x[0][0][1] << std::endl;
    // std::cout << *(x_ptr + 1) << std::endl;
    // std::cout << *(x_ptr + n_blades) << std::endl;
    // std::cout << x[1] << std::endl;
    // std::cout << *(x_ptr + 1) << std::endl;
    // std::cout << *(x_ptr + n_blades) << std::endl;

    auto output = torch::empty({B, O}, x.options());
    const float *kernel_ptr = kernel.const_data_ptr<float>();
    const float *bias_ptr = bias.const_data_ptr<float>();
    if (!bias.defined())
        bias_ptr = nullptr;
    float *out_ptr = output.mutable_data_ptr<float>();

    _clifford_linear_forward_c(x_ptr, kernel_ptr, out_ptr, I, O, B, n_blades,
                               bias_ptr);

    // std::cout << xout[0][0][0] << " " << *out_ptr << std::endl;
    output = output.reshape({B, n_blades, -1});
    output = output.permute({0, 2, 1});

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_linear_forward_c", &clifford_linear_forward_c,
          "Compute the clifford forward function");
}
