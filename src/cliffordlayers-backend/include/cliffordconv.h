#ifndef CLIFFORD_CONV_H
#define CLIFFORD_CONV_H

#include <functional>
#include <string>
#include <map>

typedef std::function<void(int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,float *,float *,float *,float *,float *,float *)>
    f_signature_clifford_conv_1d_forward;
typedef std::function<void(int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,float *,float *,float *,float *,float *,float *)>
    f_signature_clifford_conv_2d_forward;
typedef std::function<void(int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,int ,float *,float *,float *,float *,float *,float *)>
    f_signature_clifford_conv_3d_forward;

extern std::map<std::string,f_signature_clifford_conv_1d_forward> map_clifford_conv_1d_forward;
extern std::map<std::string,f_signature_clifford_conv_2d_forward> map_clifford_conv_2d_forward;
extern std::map<std::string,f_signature_clifford_conv_3d_forward> map_clifford_conv_3d_forward;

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

void _clifford_conv_3d_forward(const int B, const int CI, const int LI1, const int LI2,
                               const int LI3, const int N, const int CO, const int LO1,
                               const int LO2, const int LO3, const int K1, const int K2,
                               const int K3, const int stride1, const int stride2,
                               const int stride3, const int padding1, const int padding2,
                               const int padding3, const int dilation1, const int dilation2,
                               const int dilation3, const int groups, const float *x_ptr,
                               const float *w_ptr, const float *g_ptr, const float *bias_ptr,
                               float *kernel_ptr, float *out_ptr);

#endif /* CLIFFORD_CONV_H */
