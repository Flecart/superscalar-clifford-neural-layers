#ifndef CLIFFORD_G3_CONV_H
#define CLIFFORD_G3_CONV_H

void _clifford_g3_conv_2d_forward(const float *input_ptr, const float *kernel_ptr,
                                  const float *bias_ptr, int sH, int sW, int pH, int pW, int dH,
                                  int dW, int groups, int C_in, int C_out, int H_out, int H_in,
                                  int W_out, int W_in, int kH, int kW, int N, float *output_ptr);

/*
const float *input_ptr =
 const float *kernel_ptr =
const float *bias_ptr =
 int sH int sW  = stride
 int pH int pW = padding
 int dH int dW = dilation
 int groups =
 int C_in  = 100 assert C_in % group = 0
 int C_out = 100
 int H_in  = 100
 W_in  = 100
int H_out = (H_in - 1) * sH - 2 * pH + dH * (kH - 1) + 1;
int W_out = (W_in - 1) * sW - 2 * pW + dW * (kW - 1) + 1;
 int kH =  10
 int kW =  10
 int N = 4
 float *output_ptr

*/



void _clifford_g3_conv_2d_trans_forward(const float *input_ptr, const float *kernel_ptr,
                                        const float *bias_ptr, int sH, int sW, int pH, int pW,
                                        int dH, int dW, int groups, int C_in, int C_out, int H_out,
                                        int H_in, int W_out, int W_in, int kH, int kW, int N,
                                        float *output_ptr);

#endif /* CLIFFORD_G3_CONV_H */
