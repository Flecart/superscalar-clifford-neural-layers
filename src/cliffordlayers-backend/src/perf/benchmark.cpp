#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "benchmark_utils.h"
#include "data_creation.h"

void burnin_loop(int runs, std::function<void()> fun) {
    for (int run = 0; run < runs; run++) {
        fun();
    }
}
void benchmark(int runs, std::function<void()> fun, std::vector<long long>& cycles) {
    if (cycles.size() != runs) {
        cycles.resize(runs);
    }
#ifdef __x86_64__
    myInt64 start = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        fun();
        cycles[run] = stop_tsc(start);
    }
#endif
#ifdef __aarch64__
#ifdef PMU
    kperf_init();
    struct performance_counters startperf, endperf;
    for (int run = 0; run < runs; run++) {
        startperf = kperf_get_counters();
        fun();
        endperf = kperf_get_counters();
        cycles[run] = endperf.cycles - startperf.cycles;
    }
#else
    TIMESTAMP start;
    for (int run = 0; run < runs; run++) {
        start = start_vct();
        fun();
        cycles[run] = stop_vct(start);
    }
#endif
#endif
}

const std::string ACTIVATION_SUM = "activation_sum";
const std::string ACTIVATION_MEAN = "activation_mean";
const std::string ACTIVATION_LINEAR = "activation_linear";
const std::string LINEAR_1D = "linear_1d";
const std::string LINEAR_2D = "linear_2d";
const std::string LINEAR_3D = "linear_3d";

std::vector<long long> benchmark_function(std::string function_name, std::string version,
                                          int matrix_size, int num_runs) {
    std::array<std::function<void()>, 2> packed_functions;

    if (function_name == ACTIVATION_SUM) {
        packed_functions = data_activation(matrix_size, map_clifford_g3_sum_vsilu[version]);
    } else if (function_name == ACTIVATION_MEAN) {
        packed_functions = data_activation(matrix_size, map_clifford_g3_mean_vsilu[version]);
    } else if (function_name == ACTIVATION_LINEAR) {
        packed_functions =
            data_activation_linear(matrix_size, map_clifford_g3_linear_vsilu[version]);
    } else if (function_name == LINEAR_1D) {
        packed_functions = data_linear(matrix_size, 2, map_clifford_linear_1d_forward[version]);
    } else if (function_name == LINEAR_2D) {
        packed_functions = data_linear(matrix_size, 4, map_clifford_linear_2d_forward[version]);
    } else if (function_name == LINEAR_3D) {
        packed_functions = data_linear(matrix_size, 8, map_clifford_linear_3d_forward[version]);
    } else {
        throw std::invalid_argument("Unknown function name: " + function_name);
    }

    std::function<void()> cleanup_function = packed_functions[1],
                          function_to_benchmark = packed_functions[0];
    std::vector<long long> benchmark_cycles;
    benchmark(num_runs, function_to_benchmark, benchmark_cycles);
    cleanup_function();
    return benchmark_cycles;
}

std::vector<std::string> list_functions() {
    return {ACTIVATION_SUM, ACTIVATION_MEAN, ACTIVATION_LINEAR, LINEAR_1D, LINEAR_2D, LINEAR_3D};
}

std::vector<std::string> list_function_version(std::string function) {
    if (function == ACTIVATION_SUM) {
        return keys(map_clifford_g3_sum_vsilu);
    } else if (function == ACTIVATION_MEAN) {
        return keys(map_clifford_g3_mean_vsilu);
    } else if (function == ACTIVATION_LINEAR) {
        return keys(map_clifford_g3_linear_vsilu);
    } else if (function == LINEAR_1D) {
        return keys(map_clifford_linear_1d_forward);
    } else if (function == LINEAR_2D) {
        return keys(map_clifford_linear_2d_forward);
    } else if (function == LINEAR_3D) {
        return keys(map_clifford_linear_3d_forward);
    } else {
        throw std::invalid_argument("Unknown function: " + function);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("benchmark_function", &benchmark_function,
          "Benchmarks a specific activation function version.");
    m.def("list_functions", &list_functions, "Returns a list of available activation functions.");
    m.def("list_function_versions", &list_function_version,
          "Returns a list of available versions for a given activation function.");
}
