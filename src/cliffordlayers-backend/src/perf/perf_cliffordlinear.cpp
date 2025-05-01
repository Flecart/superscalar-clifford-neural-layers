#include <pybind11/pybind11.h>
#include <stdlib.h>
#include <torch/extension.h>

#include "cliffordlinear.h"

#include "benchmark_utils.h"

// FLOP = bach_size * n_blades * in_channels  * out_channels * 2
// = n * 4 * 8 * 8 * 2
std::vector<long long>perf_cliffordlinear(const int runs, const int burn_in, const int n) {
    // Initialization
    const int batch_size = n;
    const int in_channels = 8;
    const int out_channels = 8;
    const int n_blades = 4;

    srand(0);
    size_t input_size = batch_size * in_channels * n_blades;
    size_t kernel_size = out_channels * in_channels;
    size_t bias_size = out_channels;
    size_t output_size = batch_size * out_channels;

    float *input = create_rand_vector(input_size);
    float *kernel = create_rand_vector(kernel_size);
    float *bias = create_rand_vector(bias_size);
    float *output = create_rand_vector(output_size);


    auto fun = [=](){
        _clifford_linear_forward(input, kernel, output, in_channels, out_channels, batch_size,
                                 n_blades, bias);
    };
    burnin_loop(burn_in, fun);
    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);

    free(input);
    free(kernel);
    free(bias);
    free(output);

    return cycles;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_cliffordlinear", &perf_cliffordlinear,
          "Measures number of cycles taken by _clifford_linear_forward");
}
