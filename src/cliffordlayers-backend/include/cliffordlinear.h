#ifndef CLIFFORD_LINEAR_H
#define CLIFFORD_LINEAR_H

void _clifford_linear_forward(const float *input, const float *kernel, float *output,
                              int in_channels, int out_channels, int batch_size, int n_blades,
                              const float *bias);

#endif /* CLIFFORD_LINEAR_H */
