#ifndef CLIFFORD_LINEAR_H
#define CLIFFORD_LINEAR_H

#include <functional>
#include <string>
#include <map>

typedef std::function<void(int ,  int ,  int ,  int ,  float *,  float *,  float *,  float *, float *, float *)> f_linear;

extern std::map<std::string,f_linear> map_clifford_linear_1d_forward;
extern std::map<std::string,f_linear> map_clifford_linear_2d_forward;
extern std::map<std::string,f_linear> map_clifford_linear_3d_forward;

void _clifford_linear_1d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr);

void _clifford_linear_2d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr);

void _clifford_linear_3d_forward(const int B, const int I, const int N, const int O,
                                 const float *x_ptr, const float *w_ptr, const float *g_ptr,
                                 const float *bias_ptr, float *kernel_ptr, float *out_ptr);

void _clifford_linear_forward(const int B, const int I, const int N, const int O,
                              const float *x_ptr, const float *bias_ptr, float *kernel_ptr,
                              float *out_ptr);

#endif /* CLIFFORD_LINEAR_H */
