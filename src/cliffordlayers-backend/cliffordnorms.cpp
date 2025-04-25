#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;
void _get_1d_clifford_kernel(const int I, const int O, const float* g, const float* w, float* kernel) {

}

torch::Tensor get_1d_clifford_kernel(torch::Tensor w, torch::Tensor g) {

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_get_1d_clifford_kernel", &get_1d_clifford_kernel, "Generate the Clifford kernel for 1d Clifford algebras (C++ version)");
}
