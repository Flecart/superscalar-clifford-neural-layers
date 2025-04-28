#include <pybind11/pybind11.h>
#include <stdlib.h>
#include <torch/extension.h>

#include "cliffordlinear.h"

#ifdef __x86_64__
#include "tsc.h"
#endif

#ifdef __aarch64__
#include "vct_arm.h"
#ifdef PMU
#include "kperf.h"
#endif
#endif

void fill_vector(float *x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = (float)(rand()) / ((float)RAND_MAX);
    }
}

float perf_cliffordlinear(const int runs, const int burn_in, const int n) {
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

    float *input = (float *)malloc(input_size * sizeof(float));
    float *kernel = (float *)malloc(kernel_size * sizeof(float));
    float *bias = (float *)malloc(bias_size * sizeof(float));
    float *output = (float *)malloc(output_size * sizeof(float));

    fill_vector(input, input_size);
    fill_vector(kernel, kernel_size);
    fill_vector(bias, bias_size);
    fill_vector(output, output_size);

    // Compute number of cycles
    for (int run = 0; run < burn_in; run++) {
        _clifford_linear_forward(input, kernel, output, in_channels, out_channels, batch_size,
                                 n_blades, bias);
    }

#ifdef __x86_64__
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _clifford_linear_forward(input, kernel, output, in_channels, out_channels, batch_size,
                                 n_blades, bias);
        cycles += stop_tsc(start);
    }
#endif
#ifdef __aarch64__
#ifdef PMU
    std::cout << "Timing with PMU" << std::endl;
    kperf_init();
    struct performance_counters startperf, endperf;
    long cycles = 0;
    for (int run = 0; run < runs; run++) {
        startperf = kperf_get_counters();
        _clifford_linear_forward(input, kernel, output, in_channels, out_channels, batch_size,
                                 n_blades, bias);
        endperf = kperf_get_counters();
        cycles += endperf.cycles - startperf.cycles;
    }

#else
    std::cout << "Timing with VCT" << std::endl;
    TIMESTAMP start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_vct();
        _clifford_linear_forward(input, kernel, output, in_channels, out_channels, batch_size,
                                 n_blades, bias);
        cycles += stop_vct(start);
    }
#endif
#endif

    free(input);
    free(kernel);
    free(bias);
    free(output);

    return (double)cycles / runs;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_cliffordlinear", &perf_cliffordlinear,
          "Measures number of cycles taken by _clifford_linear_forward");
}
