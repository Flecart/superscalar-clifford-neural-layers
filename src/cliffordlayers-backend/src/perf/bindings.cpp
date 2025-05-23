#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "benchmark_utils.h"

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
