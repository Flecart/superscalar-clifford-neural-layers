#ifndef CLIFFORD_KERNELS_H
#define CLIFFORD_KERNELS_H

void _get_1d_clifford_kernel(const int I, const int O, const float *g, const float *w,
                             float *kernel);

void _get_2d_clifford_kernel(const int I, const int O, const float *g, const float *w,
                             float *kernel);

void _get_3d_clifford_kernel(const int I, const int O, const float *g, const float *w,
                             float *kernel);

#endif /* CLIFFORD_KERNELS_H */
