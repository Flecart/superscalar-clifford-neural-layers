#include <pybind11/pybind11.h>
#include <stdlib.h>
#include <torch/extension.h>

#include "cliffordkernels.h"
#include "tsc.h"

void fill_vector(float *x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = (float)(rand()) / ((float)RAND_MAX);
    }
}

float perf_get_1d_clifford_kernel(const int runs, const int burn_in, const int n) {
    const int I = n;                    // Input channels
    const int O = n;                    // Output channels
    const int g_size = 1;               // Size of g array
    const int w_size = 2 * O * I;       // Size of w array
    const int kernel_size = 4 * O * I;  // Size of kernel array

    srand(0);
    float *g = (float *)malloc(g_size * sizeof(float));
    float *kernel = (float *)malloc(kernel_size * sizeof(float));
    float *w = (float *)malloc(w_size * sizeof(float));
    if (w == NULL || g == NULL || kernel == NULL) {
        throw std::runtime_error("Memory allocation failed");
    }

    fill_vector(g, g_size);
    fill_vector(w, w_size);
    fill_vector(kernel, kernel_size);

    // Burn-in phase
    for (int run = 0; run < burn_in; run++) {
        _get_1d_clifford_kernel(I, O, g, w, kernel);
    }

    // Measure performance
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _get_1d_clifford_kernel(I, O, g, w, kernel);
        cycles += stop_tsc(start);
    }

    free(g);
    free(w);
    free(kernel);

    return cycles / runs;
}

float perf_get_2d_clifford_kernel(const int runs, const int burn_in, const int n) {
    const int I = n;                     // Input channels
    const int O = n;                     // Output channels
    const int g_size = 2;                // Size of g array
    const int w_size = 4 * O * I;        // Size of w array
    const int kernel_size = 16 * O * I;  // Size of kernel array

    srand(0);
    float *g = (float *)malloc(g_size * sizeof(float));
    float *w = (float *)malloc(w_size * sizeof(float));
    float *kernel = (float *)malloc(kernel_size * sizeof(float));

    if (w == NULL || g == NULL || kernel == NULL) {
        throw std::runtime_error("Memory allocation failed");
    }

    fill_vector(g, g_size);
    fill_vector(w, w_size);
    fill_vector(kernel, kernel_size);

    // Burn-in phase
    for (int run = 0; run < burn_in; run++) {
        _get_2d_clifford_kernel(I, O, g, w, kernel);
    }

    // Measure performance
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _get_2d_clifford_kernel(I, O, g, w, kernel);
        cycles += stop_tsc(start);
    }

    free(g);
    free(w);
    free(kernel);

    return cycles / runs;
}

float perf_get_3d_clifford_kernel(const int runs, const int burn_in, const int n) {
    const int I = n;                     // Input channels
    const int O = n;                     // Output channels
    const int g_size = 3;                // Size of g array
    const int w_size = 8 * O * I;        // Size of w array
    const int kernel_size = 64 * O * I;  // Size of kernel array

    srand(0);
    float *g = (float *)malloc(g_size * sizeof(float));
    float *w = (float *)malloc(w_size * sizeof(float));
    float *kernel = (float *)malloc(kernel_size * sizeof(float));

    if (w == NULL || g == NULL || kernel == NULL) {
        throw std::runtime_error("Memory allocation failed");
    }

    fill_vector(g, g_size);
    fill_vector(w, w_size);
    fill_vector(kernel, kernel_size);

    // Burn-in phase
    for (int run = 0; run < burn_in; run++) {
        _get_3d_clifford_kernel(I, O, g, w, kernel);
    }

    // Measure performance
    myInt64 start, cycles = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        _get_3d_clifford_kernel(I, O, g, w, kernel);
        cycles += stop_tsc(start);
    }

    free(g);
    free(w);
    free(kernel);

    return cycles / runs;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_get_1d_clifford_kernel", &perf_get_1d_clifford_kernel,
          "Measures number of cycles taken by _get_1d_clifford_kernel");
    m.def("_perf_get_2d_clifford_kernel", &perf_get_2d_clifford_kernel,
          "Measures number of cycles taken by _get_2d_clifford_kernel");
    m.def("_perf_get_3d_clifford_kernel", &perf_get_3d_clifford_kernel,
          "Measures number of cycles taken by _get_3d_clifford_kernel");
}
