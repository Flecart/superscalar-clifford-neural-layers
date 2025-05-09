#ifndef CLIFFORD_G3_CONV_H
#define CLIFFORD_G3_CONV_H

void _clifford_g3_conv_2d_forward(const float *input_ptr, float *kernel_ptr, const float *w_ptr,
                                  const float *bias_ptr, int sH, int sW, int pH, int pW, int dH,
                                  int dW, int groups, int C_in, int C_out, int H_out, int H_in,
                                  int W_out, int W_in, int kH, int kW, int N, float *output_ptr);

void _clifford_g3_conv_2d_trans_forward(const float *input_ptr, float *kernel_ptr,
                                        const float *w_ptr, const float *bias_ptr, int sH, int sW,
                                        int pH, int pW, int dH, int dW, int groups, int C_in,
                                        int C_out, int H_out, int H_in, int W_out, int W_in, int kH,
                                        int kW, int N, float *output_ptr);

#endif /* CLIFFORD_G3_CONV_H */
