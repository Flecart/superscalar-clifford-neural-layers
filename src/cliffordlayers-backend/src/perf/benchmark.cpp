#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "cliffordactivations.h"
#include "benchmark_utils.h"
#include "data_creation.h"

const std::string ACTIVATION_SUM = "activation_sum";
const std::string ACTIVATION_MEAN = "activation_mean";
const std::string ACTIVATION_LINEAR = "activation_linear";

std::vector<long long> benchmark_function(std::string function_name, std::string version, int matrix_size, int num_runs) {
    std::array<std::function<void()>, 2> packed_functions;

    if (function_name == ACTIVATION_SUM) {
        packed_functions = data_activation(matrix_size, map_clifford_g3_sum_vsilu[version]);
    } else if (function_name == ACTIVATION_MEAN) {
        packed_functions = data_activation(matrix_size, map_clifford_g3_mean_vsilu[version]);
    } else if (function_name == ACTIVATION_LINEAR) {
        packed_functions = data_activation_linear(matrix_size, map_clifford_g3_linear_vsilu[version]);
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

std::vector<std::string> list_functions(){
    return {ACTIVATION_SUM, ACTIVATION_MEAN, ACTIVATION_LINEAR};
}


std::vector<std::string> list_function_version(std::string function){
    if (function == ACTIVATION_SUM) {
        return keys(map_clifford_g3_sum_vsilu);
    } else if (function == ACTIVATION_MEAN) {
        return keys(map_clifford_g3_mean_vsilu);
    } else if (function == ACTIVATION_LINEAR) {
        return keys(map_clifford_g3_linear_vsilu);
    } else {
        throw std::invalid_argument("Unknown function: " + function);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("benchmark_function", &benchmark_function, "Benchmarks a specific activation function version.");
    m.def("list_functions", &list_functions, "Returns a list of available activation functions.");
    m.def("list_function_versions", &list_function_version, "Returns a list of available versions for a given activation function.");
}
