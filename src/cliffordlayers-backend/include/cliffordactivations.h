#ifndef CLIFFORD_ACTIVATIONS_H
#define CLIFFORD_ACTIVATIONS_H
#include <map>
#include <string>
#include <functional>
#include <math.h>

typedef  std::function<void(float*,float*,int,int)> f_activation;
typedef  std::function<void(float*,float*,float*,float*,int,int,int,int)> f_activation_linear;
extern  std::map<std::string,f_activation> map_clifford_g3_sum_vsilu;
extern  std::map<std::string,f_activation> map_clifford_g3_mean_vsilu;
extern std::map<std::string,f_activation_linear> map_clifford_g3_linear_vsilu;

void _clifford_g3_sum_vsilu(const float *input, float *output, int total_elements,
                            int last_dim_size);

void _clifford_g3_mean_vsilu(const float *input, float *output, int total_elements,
                             int last_dim_size);

void _clifford_g3_linear_vsilu(const float *input, const float *conv_weights,
                               const float *conv_bias, float *output, int batch_size,
                               int channel_size, int D, int H);

#endif /* CLIFFORD_ACTIVATIONS_H */
