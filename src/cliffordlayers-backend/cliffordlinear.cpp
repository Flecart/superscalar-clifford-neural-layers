#include <pybind11/pybind11.h>
#include <torch/extension.h>


namespace py = pybind11;
void _clifford_linear_forward_c(const float* input, const float* kernel, float* output, int in_channels, int out_channels, int batch_size, int n_blades, const float *bias=nullptr) {
    const int N = 1;  // same as n_blades.
    const int I = in_channels;
    const int O = out_channels / n_blades;

    const int FEATURES_IN = N * I;
    const int FEATURES_OUT = out_channels;

    //    Perform the matrix multiplication: output_flat = input_flat @ kernel^T + bias_flat
    //    input_flat: (B, channels, blades), but computations hould be done on the transpose  
    //    kernel:     (FEATURES_OUT, FEATURES_IN)
    //    bias_flat:  (FEATURES_OUT)
    //    output_flat:(B, FEATURES_OUT)

    for (int b = 0; b < batch_size; ++b) {
        const float* current_input_batch = &input[b * FEATURES_IN];
        float* current_output_batch = &output[b * FEATURES_OUT];



        for (int j = 0; j < FEATURES_OUT; ++j) {
            float sum = 0.0f;

            for (int k = 0; k < FEATURES_IN; ++k) {
                float kernel_val = kernel[(long)j * FEATURES_IN + k];
                float input_val = current_input_batch[k]; //[(k % I) * N + (k / I)];
                sum += input_val * kernel_val;
            }

            // if (bias != nullptr) {
            //     sum += bias[j];
            // }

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
torch::Tensor clifford_linear_forward_c(torch::Tensor x, torch::Tensor kernel, torch::Tensor bias = {}) {
    const int B = x.size(0);
    const int I = x.size(1);
    const int n_blades = x.size(2);
    const int O = kernel.size(0);
    int B_dim = 0, I_dim = 2, C_dim = 1;
    const float* x_ptr = x.data_ptr<float>();
    // permute does not change the actual data disposition.
    std::cout << x[0][0][1] << std::endl;
    std::cout << *(x_ptr + 1) << std::endl;
    std::cout << *(x_ptr + n_blades) << std::endl;
    x = x.permute({0, 2, 1}).contiguous();
    std::cout << x.stride(1) << std::endl;
    std::cout << x[0][0][1] << std::endl;
    std::cout << *(x_ptr + 1) << std::endl;
    std::cout << *(x_ptr + n_blades) << std::endl;
    x = x.reshape({B, -1}).contiguous();

    auto output = torch::empty({B, O/n_blades, n_blades}, x.options());
    const float* kernel_ptr = kernel.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    if (!bias.defined()) bias_ptr = nullptr;
    float* out_ptr = output.data_ptr<float>();

    _clifford_linear_forward_c(x_ptr, kernel_ptr, out_ptr, I, O, B, n_blades, bias_ptr);
    
    // std::cout << xout[0][0][0] << " " << *out_ptr << std::endl;    
    // output = output.reshape({B, n_blades, -1});
    // output = output.permute({0, 2, 1});

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_clifford_linear_forward_c", &clifford_linear_forward_c, "Compute the clifford forward function");
}
