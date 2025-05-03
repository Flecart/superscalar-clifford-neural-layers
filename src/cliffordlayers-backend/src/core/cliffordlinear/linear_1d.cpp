#include "cliffordlinear.h"
#include "cliffordkernels.h"


void _clifford_linear_1d_forward_base(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _get_1d_clifford_kernel(I, O, g_ptr, w_ptr, kernel_ptr);
    _clifford_linear_forward(B, I, N, O, x_ptr, bias_ptr, kernel_ptr, out_ptr);
}

void _clifford_linear_1d_forward(const int B, const int I, const int N /* = 2*/, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr) {
    _clifford_linear_1d_forward_base(B,I, N , O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
}

std::map<std::string,f_linear> map_clifford_linear_1d_forward= {
    {"base",_clifford_linear_1d_forward_base},
};
