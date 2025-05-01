#include <pybind11/pybind11.h>
#include <stdlib.h>
#include <torch/extension.h>

#include <vector>
#include "cliffordactivations.h"

#include "benchmark_utils.h"



// FLOP = n*n *  16  (14 for the sig)
std::vector<long long>  perf_clifford_g3_sum_vsilu(const int runs, const int burn_in, const int n) {
    srand(0);
    const int total_elements = n * n;
    const int last_dim_size = n;
    float *input = create_rand_vector(total_elements);
    float *output = create_rand_vector(total_elements);
    auto fun = [=](){ _clifford_g3_sum_vsilu(input, output, total_elements, last_dim_size);};
    std::vector<long long> res(runs);
    burnin_loop(burn_in, fun);
    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);
    free(input);
    free(output);
    return cycles ;
}

//FLOP =  n*n  *16 +n/n
 std::vector<long long> perf_clifford_g3_mean_vsilu(const int runs, const int burn_in, const int n) {
    srand(0);
    const int total_elements = n * n;
    const int last_dim_size = n;
    float *input = create_rand_vector(total_elements);
    float *output = create_rand_vector(total_elements);
    auto fun = [=](){
        _clifford_g3_mean_vsilu(input, output, total_elements, last_dim_size);
    };
    burnin_loop(burn_in, fun);
    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);
    free(input);
    free(output);
    return cycles ;
}

// FLOP  = batch_size*channel_size*D*H *C * (3 + 14)
// FLOP = n * 10 * 10*10*3*(3+14)
std::vector<long long>perf_clifford_g3_linear_vsilu(const int runs, const int burn_in, const int n) {
    const int batch_size = n;
    const int channel_size = 10;
    const int D = 10;
    const int H = 10;
    const int C = 3;  // Hardcoded in the kernel

    srand(0);
    size_t input_size = batch_size * channel_size * D * H * C;
    size_t weights_size = channel_size * C;
    size_t bias_size = channel_size;
    size_t output_size = input_size;

    float *input = create_rand_vector(input_size);
    float *conv_weights = create_rand_vector(weights_size);
    float *conv_bias = create_rand_vector(bias_size);
    float *output = create_rand_vector(output_size);

    auto fun = [=](){
        _clifford_g3_linear_vsilu(input, conv_weights, conv_bias, output, batch_size, channel_size,
            D, H);
    };
    burnin_loop(burn_in, fun);
    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);

    free(input);
    free(conv_weights);
    free(conv_bias);
    free(output);

    return cycles ;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_clifford_g3_sum_vsilu", &perf_clifford_g3_sum_vsilu,
          "Measures number of cycles taken by _clifford_g3_sum_vsilu");
    m.def("_perf_clifford_g3_mean_vsilu", &perf_clifford_g3_mean_vsilu,
          "Measures number of cycles taken by _clifford_g3_mean_vsilu");
    m.def("_perf_clifford_g3_linear_vsilu", &perf_clifford_g3_linear_vsilu,
          "Measures number of cycles taken by _clifford_g3_linear_vsilu");
}
