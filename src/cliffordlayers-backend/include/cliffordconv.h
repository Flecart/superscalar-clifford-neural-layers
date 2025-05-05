#ifndef CLIFFORD_CONV_H
#define CLIFFORD_CONV_H

void _clifford_conv_1d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride, int padding, int dilation, int groups, int CI, int CO,
                               int LO, int LI, int K, int B, float *output_ptr);

void _clifford_conv_2d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride1, int stride2, int padding1, int padding2, int dilation1,
                               int dilation2, int groups, int CI, int CO, int LO1, int LO2, int LI1,
                               int LI2, int K1, int K2, int B, float *output_ptr);

void _clifford_conv_2d_trans_forward(const float *input_ptr, const float *kernel_ptr,
                                     const float *bias_ptr, int sH, int sW, int pH, int pW, int dH,
                                     int dW, int groups, int C_in, int C_out, int H_out, int H_in,
                                     int W_out, int W_in, int kH, int kW, int N, float *output_ptr);

void _clifford_conv_3d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride1, int stride2, int stride3, int padding1, int padding2,
                               int padding3, int dilation1, int dilation2, int dilation3,
                               int groups, int CI, int CO, int LO1, int LO2, int LO3, int LI1,
                               int LI2, int LI3, int K1, int K2, int K3, int B, float *output_ptr);

#endif /* CLIFFORD_CONV_H */
