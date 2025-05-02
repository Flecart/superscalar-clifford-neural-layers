#ifndef CLIFFORD_conv_H
#define CLIFFORD_conv_H

void _clifford_conv_1d_forward(const float *input, const float *kernel, float *output,
                               int in_channels, int out_channels, int batch_size, int n_blades,
                               const float *bias);

#endif /* CLIFFORD_LINEAR_H */
