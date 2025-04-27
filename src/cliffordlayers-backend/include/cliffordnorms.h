#ifndef CLIFFORD_NORMS_H
#define CLIFFORD_NORMS_H

void _clifford_g3_group_norm(const float *x, const float *weight, const float *bias,
                             const int num_features, const int N, const int G, const int D,
                             const int I, float *output);

void _whiten_data();

#endif /* CLIFFORD_NORMS_H */
