#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;
void _clifford_linear_forward_c(const float* input, const float* kernel, float* output, int in_channels, int out_channels, int batch_size, const float *bias=nullptr) {
    const int N = in_channels;  // same as n_blades.
    const int I = in_channels;
    const int O = out_channels;

    const int FEATURES_IN = N * I;
    const int FEATURES_OUT = N * O;

    //    Perform the matrix multiplication: output_flat = input_flat @ kernel^T + bias_flat
    //    input_flat: (B, FEATURES_IN)  (conceptually, accessed directly)
    //    kernel:     (FEATURES_OUT, FEATURES_IN) (this is Weight 'W')
    //    bias_flat:  (FEATURES_OUT) (conceptually, accessed directly)
    //    output_flat:(B, FEATURES_OUT) (conceptually, stored directly)

    for (int b = 0; b < batch_size; ++b) {
        const float* current_input_batch = &input[b * FEATURES_IN];
        float* current_output_batch = &output[b * FEATURES_OUT];

        for (int j = 0; j < FEATURES_OUT; ++j) {
            float sum = 0.0f;

            for (int k = 0; k < FEATURES_IN; ++k) {
                float kernel_val = kernel[(long)j * FEATURES_IN + k];

                // --- Optimization: Access input directly using k ---
                // Input original shape: B x I x N
                // LibTorch permutes to B x N x I then flattens to B x (N*I)
                // So input_flat[b][k] where k = n_in * I + i corresponds to
                // input_original[b][i][n_in]
                float input_val = current_input_batch[k]; //[(k % I) * N + (k / I)];
                sum += input_val * kernel_val;
            }

            if (bias != nullptr) {
                sum += bias[j];
            }

            // Index in flat output array: b * O * N + o * N + n_out
            // We need to map flat output index 'j' back to (o, n_out)
            int n_out_store = j / O;
            int o_store = j % O;
            current_output_batch[o_store * N + n_out_store] = sum;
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
torch::Tensor clifford_linear_forward_c(torch::Tensor x, torch::Tensor kernel, torch::Tensor bias, int n_blades) {
    const int B = x.size(0);
    const int I = x.size(2);
    const int O = kernel.size(0);
    TORCH_CHECK( I == n_blades, "Input tensor must have the same number of blades as the kernel");
    int B_dim = 0, I_dim = 2, C_dim = 1;
    x = x.permute({B_dim, I_dim, C_dim});
    // x = x.reshape({B, -1});

    auto output = torch::empty({B, O, n_blades}, x.options());
    const float* x_ptr = x.data_ptr<float>();
    const float* kernel_ptr = kernel.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* out_ptr = output.data_ptr<float>();

    // _clifford_linear_forward_c(x_ptr, kernel_ptr, out_ptr, I, O, B, bias_ptr);
    output = output.permute({B_dim, C_dim, I_dim});

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_linear_forward_c", &clifford_linear_forward_c, "Compute the clifford forward function");
}
