#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "cliffordactivations.h"
#include "benchmark_utils.h"

const std::string ACTIVATION_SUM = "activation_sum";
const std::string ACTIVATION_MEAN = "activation_mean";
const std::string ACTIVATION_LINEAR = "activation_linear";


std::vector<std::string> list_functions(){
    return {ACTIVATION_SUM, ACTIVATION_MEAN, ACTIVATION_LINEAR};
}

template <typename T>
std::vector<std::string> keys(const std::map<std::string, T>& m) {
    std::vector<std::string> v;
    v.reserve(m.size());
    for (const auto& [key, _] : m) {
        v.push_back(key);
    }
    return v;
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

std::array<std::function<void()>,2>  data_activation(int n,f_activation call_fun) {
    const int total_elements = n * n;
    const int last_dim_size = n;
    float *input = create_rand_vector(total_elements);
    float *output = create_rand_vector(total_elements);
    auto fun = [=](){ call_fun(input, output, total_elements, last_dim_size);};
    return {fun, [=](){
        free(input);
        free(output);
    }};
}

std::array<std::function<void()>,2>  data_activation_linear(int n,f_activation_linear call_fun) {
    const int batch_size = n;
    const int channel_size = n;
    const int D = 10;
    const int H = 10;
    const int C = 3;  // Hardcoded in the kernel
    size_t input_size = batch_size * channel_size * D * H * C;
    size_t weights_size = channel_size * C;
    size_t bias_size = channel_size;

    float *input = create_rand_vector(input_size);
    float *conv_weights = create_rand_vector(weights_size);
    float *conv_bias = create_rand_vector(bias_size);
    float *output = create_rand_vector(input_size);

    auto fun = [=](){
        _clifford_g3_linear_vsilu(input, conv_weights, conv_bias, output, batch_size, channel_size,
            D, H);
    };
    return {fun, [=](){
        free(input);
        free(conv_weights);
        free(conv_bias);
        free(output);
    }};
}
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("benchmark_function", &benchmark_function, "Benchmarks a specific activation function version.");
    m.def("list_functions", &list_functions, "Returns a list of available activation functions.");
    m.def("list_function_versions", &list_function_version, "Returns a list of available versions for a given activation function.");
}
