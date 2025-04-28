#include "cliffordnorms.h"

void _clifford_g3_group_norm(const float *x, const float *weight, const float *bias,
                             const int num_features, const int N, const int G, const int D,
                             const int I, float *output) {
    // Implementation of the Clifford g3 group norm
    // This is a placeholder for the actual implementation

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < G; ++g) {
            for (int i = 0; i < I; ++i) {
                int idx = n * G * D * I + g * D * I + i;
                float mean = 0.0f;
                for (int j = 0; j < D; ++j) {
                    mean += x[idx + j * I];
                }
                mean /= D;
                for (int j = 0; j < D; ++j) {
                    int idx_j = idx + j * I;
                    output[idx_j] = (x[idx_j] - mean);
                }
            }
        }
    }

    const int new_D = G * D / num_features;

    for (int n = 0; n < N; ++n) {
        for (int d = 0; d < new_D; ++d) {
            for (int i = 0; i < I; ++i) {
                int idx = n * num_features * new_D * I + d * I + i;
                for (int g = 0; g < num_features; ++g) {
                    int idx_j = idx + g * new_D * I;
                    output[idx_j] = (output[idx_j] * weight[g]) + bias[g * I + i];
                }
            }
        }
    }
}

void _get_feature_mean(const float *x_ptr, float *running_mean_ptr, const int B, const int C,
                       const int D, const int I, const bool training, const float momentum,
                       float *output_ptr) {
    /**
     * @brief This function implements
     *  # if training or running_mean is None:
        #     mean = x.mean(dim=(B_dim, *D_dims))
        #     if running_mean is not None:
        #         running_mean += momentum * (mean.data.permute(1, 0) - running_mean)
        # else:
        #     mean = running_mean.permute(1, 0)
     * x = x - mean.reshape(*shape, I)
     */

    alignas(64) float mean_ptr[C * I];
    if (training || running_mean_ptr == nullptr) {
        const float num_elements = D * B;
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < I; i++) {
                float curr_mean = 0.0f;
                for (int b = 0; b < B; b++) {
                    for (int d = 0; d < D; d++) {
                        int idx = b * C * D * I + c * D * I + d * I + i;
                        curr_mean += x_ptr[idx];
                    }
                }
                mean_ptr[c * I + i] = curr_mean / num_elements;
            }
        }
        if (running_mean_ptr != nullptr) {
            // running_mean += momentum * (mean.permute({1, 0}) - running_mean);
            for (int i = 0; i < I; i++) {
                for (int c = 0; c < C; c++) {
                    float tmp = running_mean_ptr[i * C + c];
                    running_mean_ptr[i * C + c] = tmp + momentum * (mean_ptr[c * I + i] - tmp);
                }
            }
        }
    } else {
        // explicitly computing: mean = running_mean.permute({1, 0});
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < I; i++) {
                mean_ptr[c * I + i] = running_mean_ptr[i * C + c];
            }
        }
    }

    for (int c = 0; c < C; c++) {
        for (int i = 0; i < I; i++) {
            for (int b = 0; b < B; b++) {
                for (int d = 0; d < D; d++) {
                    int idx = b * C * D * I + c * D * I + d * I + i;
                    output_ptr[idx] = x_ptr[idx] - mean_ptr[c * I + i];
                }
            }
        }
    }
}

void _get_feature_cov(const float *x_ptr, float *running_cov_ptr, const int B, const int C,
                      const int D, const int I, const bool training, const float momentum,
                      float *cov_ptr) {
    if (training || running_cov_ptr == nullptr) {
        // Compute covariance
        const int F = B * D;  // flattened shape
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < I; i++) {
                for (int i2 = 0; i2 < I; i2++) {
                    double curr_cov = 0.0f;
                    for (int b = 0; b < B; b++) {
                        for (int d = 0; d < D; d++) {
                            int idx = c * I * F + i * F + b * D + d;
                            int idx2 = c * I * F + i2 * F + b * D + d;
                            curr_cov += x_ptr[idx] * x_ptr[idx2];
                        }
                    }
                    curr_cov /= F;
                    int idx = c * I * I + i * I + i2;
                    cov_ptr[idx] = curr_cov;
                }
            }
        }

        if (running_cov_ptr != nullptr) {
            // running_cov += momentum * (cov.permute({1, 2, 0}) - running_cov);
            for (int i = 0; i < I; i++) {
                for (int i2 = 0; i2 < I; i2++) {
                    for (int c = 0; c < C; c++) {
                        int idx = c * I * I + i * I + i2;
                        int idx2 = i * I * C + i2 * C + c;
                        float tmp = running_cov_ptr[idx];
                        running_cov_ptr[idx] = tmp + momentum * (cov_ptr[idx2] - tmp);
                    }
                }
            }
        }
    } else {
        // explicitly computing: mean = running_mean.permute({2, 0, 1});
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < I; i++) {
                for (int i2 = 0; i2 < I; i2++) {
                    int idx = c * I * I + i * I + i2;
                    int idx2 = i2 * I * C + I * c + i;
                    cov_ptr[idx] = running_cov_ptr[idx2];
                }
            }
        }
    }
}
