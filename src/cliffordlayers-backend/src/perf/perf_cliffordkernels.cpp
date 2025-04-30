#include <pybind11/pybind11.h>
#include <stdlib.h>
#include <torch/extension.h>

#include "cliffordkernels.h"

#include "utils_benchmark.h"

// FLOP = n*n
std::vector<long long>perf_get_1d_clifford_kernel(const int runs, const int burn_in, const int n) {
    const int I = n;                    // Input channels
    const int O = n;                    // Output channels
    const int g_size = 1;               // Size of g array
    const int w_size = 2 * O * I;       // Size of w array
    const int kernel_size = 4 * O * I;  // Size of kernel array

    srand(0);
    float *g = create_rand_vector(g_size);
    float *kernel = create_rand_vector(kernel_size);
    float *w = create_rand_vector(w_size);
    if (w == NULL || g == NULL || kernel == NULL) {
        throw std::runtime_error("Memory allocation failed");
    }
    auto fun = [=](){
        _get_1d_clifford_kernel(I, O, g, w, kernel);
    };
    burnin_loop(burn_in, fun);
    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);

    free(g);
    free(w);
    free(kernel);

    return cycles;
}

// FLOP = n*n * 8
std::vector<long long>perf_get_2d_clifford_kernel(const int runs, const int burn_in, const int n) {
    const int I = n;                     // Input channels
    const int O = n;                     // Output channels
    const int g_size = 2;                // Size of g array
    const int w_size = 4 * O * I;        // Size of w array
    const int kernel_size = 16 * O * I;  // Size of kernel array

    srand(0);
    float *g = create_rand_vector(g_size);
    float *w = create_rand_vector(w_size);
    float *kernel = create_rand_vector(kernel_size);

    if (w == NULL || g == NULL || kernel == NULL) {
        throw std::runtime_error("Memory allocation failed");
    }
    // Burn-in phase
    auto fun = [=](){
        _get_2d_clifford_kernel(I, O, g, w, kernel);
    };
    burnin_loop(burn_in, fun);
    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);

    free(g);
    free(w);
    free(kernel);
    return cycles;
}

// FLOP = n*n * 37
std::vector<long long>perf_get_3d_clifford_kernel(const int runs, const int burn_in, const int n) {
    const int I = n;                     // Input channels
    const int O = n;                     // Output channels
    const int g_size = 3;                // Size of g array
    const int w_size = 8 * O * I;        // Size of w array
    const int kernel_size = 64 * O * I;  // Size of kernel array

    srand(0);
    float *g = create_rand_vector(g_size);
    float *w = create_rand_vector(w_size);
    float *kernel = create_rand_vector(kernel_size);

    if (w == NULL || g == NULL || kernel == NULL) {
        throw std::runtime_error("Memory allocation failed");
    }
    auto fun = [=](){
        _get_3d_clifford_kernel(I, O, g, w, kernel);
    };
    burnin_loop(burn_in, fun);
    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);
    free(g);
    free(w);
    free(kernel);
    return cycles ;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_get_1d_clifford_kernel", &perf_get_1d_clifford_kernel,
          "Measures number of cycles taken by _get_1d_clifford_kernel");
    m.def("_perf_get_2d_clifford_kernel", &perf_get_2d_clifford_kernel,
          "Measures number of cycles taken by _get_2d_clifford_kernel");
    m.def("_perf_get_3d_clifford_kernel", &perf_get_3d_clifford_kernel,
          "Measures number of cycles taken by _get_3d_clifford_kernel");
}
