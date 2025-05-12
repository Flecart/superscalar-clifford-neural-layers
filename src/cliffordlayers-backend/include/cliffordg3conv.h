#ifndef CLIFFORD_G3_CONV_H
#define CLIFFORD_G3_CONV_H

#include <functional>
#include <string>
#include <map>

typedef std::function< void(int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,float *,float *,float *,float *,float *) >
    f_signature_clifford_g3_conv_2d_forward;

extern std::map<std::string,f_signature_clifford_g3_conv_2d_forward> map_clifford_g3_conv_2d_forward;
extern std::map<std::string,f_signature_clifford_g3_conv_2d_forward> map_clifford_g3_conv_2d_trans_forward;


void _clifford_g3_conv_2d_forward(const int B, const int CI, const int LI1, const int LI2,
                                  const int N, const int CO, const int LO1, const int LO2,
                                  const int K1, const int K2, const int stride1, const int stride2,
                                  const int padding1, const int padding2, const int dilation1,
                                  const int dilation2, const int groups, const float *x_ptr,
                                  const float *w_ptr, const float *bias_ptr, float *kernel_ptr,
                                  float *out_ptr);

void _clifford_g3_conv_2d_trans_forward(const int B, const int CI, const int LI1, const int LI2,
                                        const int N, const int CO, const int LO1, const int LO2,
                                        const int K1, const int K2, const int stride1,
                                        const int stride2, const int padding1, const int padding2,
                                        const int dilation1, const int dilation2, const int groups,
                                        const float *x_ptr, const float *w_ptr,
                                        const float *bias_ptr, float *kernel_ptr, float *out_ptr);

#endif /* CLIFFORD_G3_CONV_H */
