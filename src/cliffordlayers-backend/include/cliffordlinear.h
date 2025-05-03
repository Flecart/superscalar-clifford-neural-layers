#ifndef CLIFFORD_LINEAR_H
#define CLIFFORD_LINEAR_H

void _clifford_linear_forward(const float *input, const float *kernel, float *output,
                              int in_channels, int out_channels, int batch_size, int n_blades,
                              const float *bias);

void _clifford_linear_1d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr);

void _clifford_linear_2d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr);

#endif /* CLIFFORD_LINEAR_H */
