#ifndef CLIFFORD_conv_H
#define CLIFFORD_conv_H

void _clifford_conv_1d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride, int padding, int dilation, int groups, int CI, int CO,
                               int LO, int LI, int K, int B, float *output_ptr);

#endif /* CLIFFORD_LINEAR_H */
