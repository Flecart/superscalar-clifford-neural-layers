#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

void _get_1d_clifford_kernel(const int I, const int O, const float* g, const float* w, float* out) {
    const int N = 2;
    const int K = N * I;

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            out[o * K + i]         = w[0 * O * I + o * I + i];
            out[o * K + (I + i)]   = g[0] * w[1 * O * I + o * I + i];
            out[(O + o) * K + i]   = w[1 * O * I + o * I + i];
            out[(O + o) * K + I + i] = w[0 * O * I + o * I + i];
        }
    }
}

torch::Tensor get_1d_clifford_kernel(torch::Tensor w, torch::Tensor g) {
    int O = w.size(1);
    int I = w.size(2);

    auto output = torch::empty({2 * O, 2 * I}, w.options());
    const float* w_ptr = w.data_ptr<float>();
    const float* g_ptr = g.data_ptr<float>();
    float* out_ptr = output.data_ptr<float>();

    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, out_ptr);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_get_1d_clifford_kernel", &get_1d_clifford_kernel, "Generate the Clifford kernel for 1d Clifford algebras (C++ version)");
}
