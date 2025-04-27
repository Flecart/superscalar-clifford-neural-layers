#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "cliffordlinear.h"
#include "tsc.h"

float perf_cliffordlinear(const int runs, const int burn_in, const int n) {
    const int batch_size = n;
    const int in_channels = 8;
    const int out_channels = 8;
    const int n_blades = 4;
    std::vector<float> input(batch_size * in_channels * n_blades, 1.0f);
    std::vector<float> kernel(out_channels * in_channels, 0.5f);
    std::vector<float> bias(out_channels, 0.1f);
    std::vector<float> output(batch_size * out_channels, 0.0f);
    auto input_ptr = input.data();
    auto kernel_ptr = kernel.data();
    auto output_ptr = output.data();
    auto bias_ptr = bias.data();

    // CALCULATE THE COST
    const int N = n_blades;  // same as n_blades.
    const int I = in_channels;
    const int O = out_channels / n_blades;
    const int FEATURES_IN = N * I;
    const int FEATURES_OUT = out_channels;
    for (int run = 0; run < burn_in; run++) {
        _clifford_linear_forward(input_ptr, kernel_ptr, output_ptr, in_channels, out_channels,
                                 batch_size, n_blades, bias_ptr);
    }
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _clifford_linear_forward(input_ptr, kernel_ptr, output_ptr, in_channels, out_channels,
                                 batch_size, n_blades, bias_ptr);
        cycles += stop_tsc(start);
    }
    return cycles / runs;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_cliffordlinear", &perf_cliffordlinear,
          "Measures number of cycles taken by _clifford_linear_forward");
}
