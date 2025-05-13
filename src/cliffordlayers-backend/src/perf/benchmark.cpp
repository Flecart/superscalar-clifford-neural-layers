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

const std::string CLIFFORD_G3_SUM_VSILU = "clifford_g3_sum_vsilu";
const std::string CLIFFORD_G3_MEAN_VSILU = "clifford_g3_mean_vsilu";
const std::string CLIFFORD_G3_LINEAR_VSILU = "clifford_g3_linear_vsilu";
const std::string CLIFFORD_LINEAR_1D_FORWARD = "clifford_linear_1d_forward";
const std::string CLIFFORD_LINEAR_2D_FORWARD = "clifford_linear_2d_forward";
const std::string CLIFFORD_LINEAR_3D_FORWARD = "clifford_linear_3d_forward";
const std::string CLIFFORD_CONV_1D_FORWARD = "clifford_conv_1d_forward";
const std::string CLIFFORD_CONV_2D_FORWARD = "clifford_conv_2d_forward";
const std::string CLIFFORD_CONV_3D_FORWARD = "clifford_conv_3d_forward";
const std::string CLIFFORD_G3_CONV_2D_FORWARD = "clifford_g3_conv_2d_forward";
const std::string CLIFFORD_G3_CONV_2D_TRANS_FORWARD = "clifford_g3_conv_2d_trans_forward";

std::vector<long long> benchmark_function(const std::string& function_name,
                                          const std::string& version, int matrix_size,
                                          int num_runs) {
    using function_pair = std::array<std::function<void()>, 2>;

    // Dispatch table: maps function names to the correct callable
    static const std::unordered_map<std::string,
                                    std::function<function_pair(int, const std::string&)>>
        dispatch_table = {{CLIFFORD_G3_SUM_VSILU,
                           [](int size, const std::string& ver) {
                               return data_activation(size, map_clifford_g3_sum_vsilu.at(ver));
                           }},
                          {CLIFFORD_G3_MEAN_VSILU,
                           [](int size, const std::string& ver) {
                               return data_activation(size, map_clifford_g3_mean_vsilu.at(ver));
                           }},
                          {CLIFFORD_G3_LINEAR_VSILU,
                           [](int size, const std::string& ver) {
                               return data_activation_linear(size,
                                                             map_clifford_g3_linear_vsilu.at(ver));
                           }},
                          {CLIFFORD_LINEAR_1D_FORWARD,
                           [](int size, const std::string& ver) {
                               return data_linear(size, 2, map_clifford_linear_1d_forward.at(ver));
                           }},
                          {CLIFFORD_LINEAR_2D_FORWARD,
                           [](int size, const std::string& ver) {
                               return data_linear(size, 4, map_clifford_linear_2d_forward.at(ver));
                           }},
                          {CLIFFORD_LINEAR_3D_FORWARD, [](int size, const std::string& ver) {
                               return data_linear(size, 8, map_clifford_linear_3d_forward.at(ver));
                           }},
                          {CLIFFORD_CONV_1D_FORWARD,
                            [](int size, const std::string& ver) {
                                return data_conv_1d_forward(size, map_clifford_conv_1d_forward.at(ver));
                            }},
                          {CLIFFORD_CONV_2D_FORWARD,
                            [](int size, const std::string& ver) {
                                return data_conv_2d_forward(size, map_clifford_conv_2d_forward.at(ver));
                            }},
                          {CLIFFORD_CONV_3D_FORWARD,
                            [](int size, const std::string& ver) {
                                return data_conv_3d_forward(size, map_clifford_conv_3d_forward.at(ver));
                            }},
                          {CLIFFORD_G3_CONV_2D_FORWARD,
                           [](int size, const std::string& ver) {
                               return data_conv_clifford_g3_conv_forward(size, map_clifford_g3_conv_2d_forward.at(ver));
                           }},
                          {CLIFFORD_G3_CONV_2D_TRANS_FORWARD,
                           [](int size, const std::string& ver) {
                               return data_conv_clifford_g3_conv_trans_forward(size, map_clifford_g3_conv_2d_trans_forward.at(ver));
                           }}
        };


    auto it = dispatch_table.find(function_name);
    if (it == dispatch_table.end()) {
        throw std::invalid_argument("Unknown function name: " + function_name);
    }

    function_pair packed_functions = it->second(matrix_size, version);
    std::function<void()> function_to_benchmark = packed_functions[0];
    std::function<void()> cleanup_function = packed_functions[1];

    std::vector<long long> benchmark_cycles;
    benchmark(num_runs, function_to_benchmark, benchmark_cycles);
    cleanup_function();

    return benchmark_cycles;
}

std::vector<std::string> list_functions() {
    return {CLIFFORD_G3_SUM_VSILU,      CLIFFORD_G3_MEAN_VSILU,     CLIFFORD_G3_LINEAR_VSILU,
            CLIFFORD_LINEAR_1D_FORWARD, CLIFFORD_LINEAR_2D_FORWARD, CLIFFORD_LINEAR_3D_FORWARD,
            CLIFFORD_CONV_1D_FORWARD,   CLIFFORD_CONV_2D_FORWARD,   CLIFFORD_CONV_3D_FORWARD,
            CLIFFORD_G3_CONV_2D_FORWARD, CLIFFORD_G3_CONV_2D_TRANS_FORWARD
    };
}


std::vector<std::string> list_function_version(std::string function) {
    if (function == CLIFFORD_G3_SUM_VSILU) {
        return keys(map_clifford_g3_sum_vsilu);
    } else if (function == CLIFFORD_G3_MEAN_VSILU) {
        return keys(map_clifford_g3_mean_vsilu);
    } else if (function == CLIFFORD_G3_LINEAR_VSILU) {
        return keys(map_clifford_g3_linear_vsilu);
    } else if (function == CLIFFORD_LINEAR_1D_FORWARD) {
        return keys(map_clifford_linear_1d_forward);
    } else if (function == CLIFFORD_LINEAR_2D_FORWARD) {
        return keys(map_clifford_linear_2d_forward);
    } else if (function == CLIFFORD_LINEAR_3D_FORWARD) {
        return keys(map_clifford_linear_3d_forward);
    } else if (function == CLIFFORD_CONV_1D_FORWARD) {
        return keys(map_clifford_conv_1d_forward);
    } else if (function == CLIFFORD_CONV_2D_FORWARD) {
        return keys(map_clifford_conv_2d_forward);
    } else if (function == CLIFFORD_CONV_3D_FORWARD) {
        return keys(map_clifford_conv_3d_forward);
    } else if (function == CLIFFORD_G3_CONV_2D_FORWARD) {
        return keys(map_clifford_g3_conv_2d_forward);
    } else if (function == CLIFFORD_G3_CONV_2D_TRANS_FORWARD) {
        return keys(map_clifford_g3_conv_2d_trans_forward);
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
