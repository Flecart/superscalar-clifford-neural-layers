#include <pybind11/pybind11.h>
#include <stdlib.h>
#include <torch/extension.h>

#include "cliffordnorms.h"

#include "benchmark_utils.h"

// FLOP = n*10*10 (10 * 2 + 1) =  n*10*10 (10 * 2 + 1)
std::vector<long long>perf_clifford_g3_group_norm(const int runs, const int burn_in, const int n) {
    const int N=n;
    const int G= 10;
    const int D = 10;
    const int I =10 ;
    const int num_features=10;
    srand(0);
    const int total_elements = N * G * D * I;
    float* input = create_rand_vector(total_elements);
    float* weight = create_rand_vector(num_features);
    float* bias = create_rand_vector(num_features * I);
    float* output = create_rand_vector(total_elements);

    auto fun = [=]() {
        _clifford_g3_group_norm(input, weight, bias, num_features, N, G, D, I, output);
    };
    burnin_loop(burn_in, fun);

    std::vector<long long> cycles;
    benchmark(runs,fun,cycles);
    free(input);
    free(weight);
    free(bias);
    free(output);
    return cycles;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_perf_clifford_g3_group_norm", &perf_clifford_g3_group_norm,
          "Measures number of cycles taken by _clifford_g3_group_norm");
}
