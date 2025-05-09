#ifndef CLIFFORD_KERNELS_H
#define CLIFFORD_KERNELS_H

void _get_1d_clifford_kernel(const int I, const int O, const float *g_ptr, const float *w_ptr,
                             float *kernel_ptr);

void _get_2d_clifford_kernel(const int I, const int O, const float *g_ptr, const float *w_ptr,
                             float *kernel_ptr);

void _get_2d_clifford_rotation_kernel(const int I, const int O, const float *g, const float *w,
                                      float *kernel_ptr);

void _get_3d_clifford_kernel(const int I, const int O, const float *g_ptr, const float *w_ptr,
                             float *kernel_ptr);

void _get_clifford_g3_kernel(const int I, const int O, const float *w_ptr, float *kernel_ptr);

#endif /* CLIFFORD_KERNELS_H */
