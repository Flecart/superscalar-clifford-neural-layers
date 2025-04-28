#ifndef CLIFFORD_NORMS_H
#define CLIFFORD_NORMS_H

void _clifford_g3_group_norm(const float *x, const float *weight, const float *bias,
                             const int num_features, const int N, const int G, const int D,
                             const int I, float *output);

void _get_feature_mean(const float *x_ptr, float *running_mean_ptr, const int B, const int C,
                       const int D, const int I, const bool training, const float momentum,
                       float *output_ptr);

void _get_feature_cov(const float *x_ptr, float *running_cov_ptr, const int B, const int C,
                      const int D, const int I, const bool training, const float momentum,
                      float *cov_ptr);

void _whiten_data();

#endif /* CLIFFORD_NORMS_H */
