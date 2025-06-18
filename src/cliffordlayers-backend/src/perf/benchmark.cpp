#include "benchmark_utils.h"
#include "data_creation.h"
#include <cstring>
#include <stdexcept>

#ifndef NO_BINDS
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#endif

void burnin_loop(int runs, std::function<void()> fun) {
    for (int run = 0; run < runs; run++) {
        fun();
    }
}



BenchmarkResults benchmark(int runs, std::function<void()> fun) {
    std::vector<long long> cycles(runs, 0);
    std::vector<long long> flop(runs, 0);
    long long bytes = 0;
#ifdef __x86_64__
#ifdef COUNT_FLOPS

    struct perf_event_attr pea_fp_scalar, pea_fp_packed, pea_load, pea_store;
    memset(&pea_fp_scalar, 0, sizeof(struct perf_event_attr));
    memset(&pea_fp_packed, 0, sizeof(struct perf_event_attr));
    memset(&pea_load, 0, sizeof(struct perf_event_attr));
    memset(&pea_store, 0, sizeof(struct perf_event_attr));

    // Floating point scalar
    pea_fp_scalar.type = PERF_TYPE_RAW;
    pea_fp_scalar.size = sizeof(struct perf_event_attr);
    pea_fp_scalar.config = (0x02 << 8) | 0xC7;
    pea_fp_scalar.exclude_kernel = 1;
    pea_fp_scalar.exclude_hv = 1;
    pea_fp_scalar.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID;

    // Floating point 256-bit packed
    pea_fp_packed.type = PERF_TYPE_RAW;
    pea_fp_packed.size = sizeof(struct perf_event_attr);
    pea_fp_packed.config = (0x20 << 8) | 0xC7;
    pea_fp_packed.exclude_kernel = 1;
    pea_fp_packed.exclude_hv = 1;
    pea_fp_packed.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID;

    // Load instructions
    pea_load.type = PERF_TYPE_RAW;
    pea_load.size = sizeof(struct perf_event_attr);
    pea_load.config = (0x81 << 8) | 0xD0;
    pea_load.exclude_kernel = 1;
    pea_load.exclude_hv = 1;
    pea_load.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID;

    // Store instructions
    pea_store.type = PERF_TYPE_RAW;
    pea_store.size = sizeof(struct perf_event_attr);
    pea_store.config = (0x82 << 8) | 0xD0;
    pea_store.exclude_kernel = 1;
    pea_store.exclude_hv = 1;
    pea_store.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID;


    for (int run = 0; run < runs; run++) {
        int fd = syscall(__NR_perf_event_open, &pea_fp_scalar, 0, -1, -1, 0);
        if (fd == -1) {
            perror("perf_event_open");
            exit(EXIT_FAILURE);
        }

        int fd_fp_packed = syscall(__NR_perf_event_open, &pea_fp_packed, 0, -1, fd, 0);
        if (fd_fp_packed == -1) {
            perror("perf_event_open for FP_ARITH_INST_RETIRED.256B_PACKED_SINGLE");
        }

        int fd_load = syscall(__NR_perf_event_open, &pea_load, 0, -1, fd, 0);
        if (fd_load == -1) {
            perror("perf_event_open for LOADS");
        }

        int fd_store = syscall(__NR_perf_event_open, &pea_store, 0, -1, fd, 0);
        if (fd_store == -1) {
            perror("perf_event_open for STORES");
        }

        ioctl(fd, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);

        uint64_t start = start_tsc();
        fun();
        cycles[run] = stop_tsc(start);

        ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t buffer[1 + 2 * 4]; // 1 for total_count, 2 for each event (id, value)
        if (read(fd, buffer, sizeof(buffer)) == -1) {
            perror("read perf events");
            close(fd);
            close(fd_fp_packed);
            close(fd_load);
            close(fd_store);
            exit(EXIT_FAILURE);
        }

        flop[run] = buffer[1]+ buffer[3] * 8 ;
        // uint64_t loads = buffer[5];
        bytes = buffer[7];

        close(fd);
        close(fd_fp_packed);
        close(fd_load);
        close(fd_store);
    }
#else
    myInt64 start = 0;
    for (int run = 0; run < runs; run++) {
        start = start_tsc();
        fun();
        cycles[run] = stop_tsc(start);
    }
#endif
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
BenchmarkResults results = {cycles, flop,bytes};
    return results;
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

BenchmarkResults benchmark_function(const std::string& function_name,
                                          const std::string& version, int matrix_size,
                                          int num_runs) {

    static const std::unordered_map<std::string,
                                    std::function<DataCreation(int, const std::string&)>>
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

    DataCreation packed_functions = it->second(matrix_size, version);
    std::function<void()> function_to_benchmark = packed_functions.benchmark;
    std::function<void()> cleanup_function = packed_functions.cleanup;

    auto res=benchmark(num_runs, function_to_benchmark);
    cleanup_function();
    // res.bytes = packed_functions.bytes_created;
    return res;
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

#ifndef NO_BINDS
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("benchmark_function", &benchmark_function,
          "Benchmarks a specific activation function version.");
    m.def("list_functions", &list_functions, "Returns a list of available activation functions.");
    m.def("list_function_versions", &list_function_version,
          "Returns a list of available versions for a given activation function.");
    pybind11::class_<BenchmarkResults>(m, "BenchmarkResults")
        .def_readwrite("cycles", &BenchmarkResults::cycles)
        .def_readwrite("flop", &BenchmarkResults::flop)
        .def_readwrite("bytes", &BenchmarkResults::bytes);
}
#endif
