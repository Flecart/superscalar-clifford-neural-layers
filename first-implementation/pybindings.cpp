#include <pybind11/pybind11.h>
#include <pybind11/stl.h>



PYBIND11_MODULE(clifford_linear, m) {
    m.doc() = "pybind11 clifford linear plugin";
    
    py::class_<CliffordLinearImpl, std::shared_ptr<CliffordLinearImpl>>(m, "CliffordLinear")
        .def(py::init<int, int, std::vector<float>, bool>())
        .def("forward", &CliffordLinearImpl::forward)
        .def("get_weight", &CliffordLinearImpl::get_weight)
        .def("get_bias", &CliffordLinearImpl::get_bias);
}