#ifndef CLIFFORD_CONV_H
#define CLIFFORD_CONV_H

void _clifford_conv_1d_forward(const int B, const int CI, const int LI, const int N, const int CO,
                               const int LO, const int K, const int stride, const int padding,
                               const int dilation, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr);

void _clifford_conv_2d_forward(const int B, const int CI, const int LI1, const int LI2, const int N,
                               const int CO, const int LO1, const int LO2, const int K1,
                               const int K2, const int stride1, const int stride2,
                               const int padding1, const int padding2, const int dilation1,
                               const int dilation2, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr);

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
