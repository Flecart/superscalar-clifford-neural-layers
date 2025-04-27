#ifndef CLIFFORD_ACTIVATIONS_H
#define CLIFFORD_ACTIVATIONS_H

void _clifford_g3_sum_vsilu(const float *input, float *output, int total_elements,
                            int last_dim_size);

void _clifford_g3_mean_vsilu(const float *input, float *output, int total_elements,
                             int last_dim_size);

void _clifford_g3_linear_vsilu(const float *input, const float *conv_weights,
                               const float *conv_bias, float *output, int batch_size,
                               int channel_size, int D, int H);

#endif /* CLIFFORD_ACTIVATIONS_H */
