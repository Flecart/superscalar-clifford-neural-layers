#include <pybind11/pybind11.h>
#include <stdlib.h>
#include <torch/extension.h>

#include "cliffordactivations.h"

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

float perf_clifford_g3_sum_vsilu(const int runs, const int burn_in, const int n) {
    const int total_elements = n * n;
    const int last_dim_size = n;

    srand(0);
    float *input = (float *)malloc(total_elements * sizeof(float));
    float *output = (float *)malloc(total_elements * sizeof(float));

    fill_vector(input, total_elements);
    fill_vector(output, total_elements);

    for (int run = 0; run < burn_in; run++) {
        _clifford_g3_sum_vsilu(input, output, total_elements, last_dim_size);
    }

#ifdef __x86_64__
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _clifford_g3_sum_vsilu(input, output, total_elements, last_dim_size);
        cycles += stop_tsc(start);
    }
#endif
#ifdef __aarch64__
#ifdef PMU
    kperf_init();
    struct performance_counters startperf, endperf;
    long cycles = 0;
    for (int run = 0; run < runs; run++) {
        startperf = kperf_get_counters();
        _clifford_g3_sum_vsilu(input, output, total_elements, last_dim_size);
        endperf = kperf_get_counters();
        cycles += endperf.cycles - startperf.cycles;
    }

#else
    TIMESTAMP start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_vct();
        _clifford_g3_sum_vsilu(input, output, total_elements, last_dim_size);
        cycles += stop_vct(start);
    }
#endif
#endif

    free(input);
    free(output);

    return (double)cycles / runs;
}

float perf_clifford_g3_mean_vsilu(const int runs, const int burn_in, const int n) {
    const int total_elements = n * n;
    const int last_dim_size = n;

    srand(0);
    float *input = (float *)malloc(total_elements * sizeof(float));
    float *output = (float *)malloc(total_elements * sizeof(float));

    fill_vector(input, total_elements);
    fill_vector(output, total_elements);

    for (int run = 0; run < burn_in; run++) {
        _clifford_g3_mean_vsilu(input, output, total_elements, last_dim_size);
    }

#ifdef __x86_64__
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _clifford_g3_mean_vsilu(input, output, total_elements, last_dim_size);
        cycles += stop_tsc(start);
    }
#endif
#ifdef __aarch64__
#ifdef PMU
    kperf_init();
    struct performance_counters startperf, endperf;
    long cycles = 0;
    for (int run = 0; run < runs; run++) {
        startperf = kperf_get_counters();
        _clifford_g3_mean_vsilu(input, output, total_elements, last_dim_size);
        endperf = kperf_get_counters();
        cycles += endperf.cycles - startperf.cycles;
    }

#else
    TIMESTAMP start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_vct();
        _clifford_g3_mean_vsilu(input, output, total_elements, last_dim_size);
        cycles += stop_vct(start);
    }
#endif
#endif

    free(input);
    free(output);

    return (double)cycles / runs;
}

float perf_clifford_g3_linear_vsilu(const int runs, const int burn_in, const int n) {
    const int batch_size = n;
    const int channel_size = n;
    const int D = n;
    const int H = n;
    const int C = 3;  // Hardcoded in the kernel

    srand(0);
    size_t input_size = batch_size * channel_size * D * H * C;
    size_t weights_size = channel_size * C;
    size_t bias_size = channel_size;
    size_t output_size = input_size;

    float *input = (float *)malloc(input_size * sizeof(float));
    float *conv_weights = (float *)malloc(weights_size * sizeof(float));
    float *conv_bias = (float *)malloc(bias_size * sizeof(float));
    float *output = (float *)malloc(output_size * sizeof(float));

    fill_vector(input, input_size);
    fill_vector(conv_weights, weights_size);
    fill_vector(conv_bias, bias_size);
    fill_vector(output, output_size);

    for (int run = 0; run < burn_in; run++) {
        _clifford_g3_linear_vsilu(input, conv_weights, conv_bias, output, batch_size, channel_size,
                                  D, H);
    }

#ifdef __x86_64__
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _clifford_g3_linear_vsilu(input, conv_weights, conv_bias, output, batch_size, channel_size,
                                  D, H);
        cycles += stop_tsc(start);
    }
#endif
#ifdef __aarch64__
#ifdef PMU
    kperf_init();
    struct performance_counters startperf, endperf;
    long cycles = 0;
    for (int run = 0; run < runs; run++) {
        startperf = kperf_get_counters();
        _clifford_g3_linear_vsilu(input, conv_weights, conv_bias, output, batch_size, channel_size,
                                  D, H);
        endperf = kperf_get_counters();
        cycles += endperf.cycles - startperf.cycles;
    }

#else
    TIMESTAMP start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_vct();
        _clifford_g3_linear_vsilu(input, conv_weights, conv_bias, output, batch_size, channel_size,
                                  D, H);
        cycles += stop_vct(start);
    }
#endif
#endif

    free(input);
    free(conv_weights);
    free(conv_bias);
    free(output);

    return (double)cycles / runs;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_clifford_g3_sum_vsilu", &perf_clifford_g3_sum_vsilu,
          "Measures number of cycles taken by _clifford_g3_sum_vsilu");
    m.def("_perf_clifford_g3_mean_vsilu", &perf_clifford_g3_mean_vsilu,
          "Measures number of cycles taken by _clifford_g3_mean_vsilu");
    m.def("_perf_clifford_g3_linear_vsilu", &perf_clifford_g3_linear_vsilu,
          "Measures number of cycles taken by _clifford_g3_linear_vsilu");
}
