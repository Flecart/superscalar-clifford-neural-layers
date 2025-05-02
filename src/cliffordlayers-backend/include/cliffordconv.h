#ifndef CLIFFORD_conv_H
#define CLIFFORD_conv_H

void _clifford_conv_1d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride, int padding, int dilation, int groups, int CI, int CO,
                               int LO, int LI, int K, int B, float *output_ptr);

void _clifford_conv_2d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride1, int stride2, int padding1, int padding2, int dilation1,
                               int dilation2, int groups, int CI, int CO, int LO1, int LO2, int LI1,
                               int LI2, int K1, int K2, int B, float *output_ptr);

#endif /* CLIFFORD_LINEAR_H */
