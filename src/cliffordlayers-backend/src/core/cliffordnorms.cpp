#include "cliffordnorms.h"

#include <math.h>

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
                    for (int f = 0; f < F; f++) {
                        int idx = c * I * F + i * F + f;
                        int idx2 = c * I * F + i2 * F + f;
                        curr_cov += x_ptr[idx] * x_ptr[idx2];
                    }
                    int idx = c * I * I + i * I + i2;
                    cov_ptr[idx] = curr_cov / F;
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
                        float tmp = running_cov_ptr[idx2];
                        running_cov_ptr[idx2] = tmp + momentum * (cov_ptr[idx] - tmp);
                    }
                }
            }
        }
    } else {
        // running mean has shape I, I, C
        // explicitly computing: mean = running_mean.permute({2, 0, 1});
        for (int i = 0; i < I; i++) {
            for (int i2 = 0; i2 < I; i2++) {
                for (int c = 0; c < C; c++) {
                    int idx = i * I * C + i2 * C + c;
                    int idx2 = c * I * I + i * I + i2;
                    cov_ptr[idx2] = running_cov_ptr[idx];
                }
            }
        }
    }
}

void invert_upper_triangular(const float *U, int n, float *V_ptr) {
    for (int i = n - 1; i >= 0; i--) {
        double diagonalElement = U[i * n + i];
        for (int j = 0; j < n; j++) {
            // use scalar replacement here when you optimize this.
            V_ptr[i * n + j] /= diagonalElement;
        }
        for (int j = i - 1; j >= 0; j--) {
            double multiplier = U[j * n + i];
            for (int k = 0; k < n; k++) {
                V_ptr[j * n + k] -= multiplier * V_ptr[i * n + k];
            }
        }
    }
}

int batch_triangular_solve_no_lib(const float *U,  // shape [1, C, 1 L L]
                                  const float *x,  // shape [B, C, *D, L,1]
                                  int B, int C, int D, int L,
                                  float *out  // like x
) {
    /**
     * @brief     # Invert Cholesky decomposition, returns tensor of shape [B, C, *D, I]
    # x_whiten = torch.linalg.solve_triangular(
    #     U.reshape(*shape, I, I),
    #     x.unsqueeze(-1),
    #     upper=True,
    # ).squeeze(-1)
     *
     */

    for (int c = 0; c < C; c++) {
        alignas(64) float U_inv[L * L];
        invert_upper_triangular(&U[c * L * L], L, U_inv);
        for (int b = 0; b < B; b++) {
            for (int d = 0; d < D; d++) {
                // now we can start the multiplication, and see if this works.
                for (int l1 = 0; l1 < L; l1++) {
                    double sum = 0.0f;
                    for (int l2 = 0; l2 < L; l2++) {
                        int idx = b * C * D * L + c * D * L + d * L + l2;
                        sum += U_inv[l1 * L + l2] * x[idx];
                    }
                    int idx = b * C * D * L + c * D * L + d * L + l1;
                    out[idx] = sum;
                }
            }
        }
    }
    return 0;  // Indicate success
}

int cholesky(float *orig, int n, float *chol, int ofs = 0)
/*
Modified from https://www.stat.uchicago.edu/~mcpeek/software/CCQLSpackage1.3/cholesky.c
   Do the augmented cholesky decomposition as described in FA Graybill
   (1976) Theory and Application of the Linear Model. The original matrix
   must be symmetric positive definite. The augmentation matrix, or
   series of column vectors, are multiplied by C^-t, where C is the
   upper triangular cholesky matrix, ie C^t * C = M and M is the original
   matrix. Returns with a value of 0 if M is a non-positive definite
   matrix. Returns with a value of 1 with succesful completion.

   Arguments:

   orig (input) double n x n array. The matrix to take the Cholesky
         decomposition of.
   n    (input) integer. Number of rows and columns in orig.
   chol (output) double n x n array. Holds the upper triangular matrix
         C on output. The lower triangular portion remains unchanged.
         This maybe the same as orig, in which case the upper triangular
         portion of orig is overwritten.
   ofs (input) integer. The index of the first element in the matrices.
        Normally this is 0, but commonly is 1 (but may be any integer).
*/
{
    int i, j, k;
    int retval = 1;

    for (i = ofs; i < n + ofs; i++) {
        chol[i * n + i] = orig[i * n + i];
        for (k = ofs; k < i; k++) chol[i * n + i] -= chol[k * n + i] * chol[k * n + i];
        chol[i * n + i] = sqrt(chol[i * n + i]);

        for (j = i + 1; j < n + ofs; j++) {
            chol[i * n + j] = orig[i * n + j];
            for (k = ofs; k < i; k++) chol[i * n + j] -= chol[k * n + i] * chol[k * n + j];
            chol[i * n + j] /= chol[i * n + i];
        }
    }

    return retval;
}

void _chol_solve_triangular(const float *cov_ptr, const float *x_ptr, int B, int C, int D, int I,
                            float *U_ptr, float *output_ptr, double eps = 1e-5) {
    alignas(64) float eye[C * I * I];
    for (int c = 0; c < C; c++) {
        float max_value = __FLT_MIN__;  // Use FLT_MAX from <cfloat> for float max value
        for (int i = 0; i < I; i++) {
            for (int i2 = 0; i2 < I; i2++) {
                auto value = cov_ptr[c * I * I + i * I + i2];
                if (value > max_value) {
                    max_value = value;
                }
            }
        }
        for (int i = 0; i < I; i++) {
            for (int i2 = 0; i2 < I; i2++) {
                if (i == i2) {
                    eye[c * I * I + i * I + i2] = cov_ptr[c * I * I + i * I + i2] + max_value * eps;
                } else {
                    eye[c * I * I + i * I + i2] = cov_ptr[c * I * I + i * I + i2];
                }
            }
        }
        // Cholesky decomposition
        cholesky(&eye[c * I * I], I, &U_ptr[c * I * I]);
    }

    batch_triangular_solve_no_lib(U_ptr, x_ptr, B, C, D, I, output_ptr);
}

void _matmul(const float *x_ptr, const float *w_ptr, const float *b_ptr, const int B, const int C,
             const int D, const int I, float *output_ptr) {
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int d = 0; d < D; d++) {
                for (int i = 0; i < I; i++) {
                    double sum = 0.0f;
                    for (int i2 = 0; i2 < I; i2++) {
                        int idx = b * C * D * I + c * D * I + d * I + i2;
                        sum += x_ptr[idx] * w_ptr[c * I * I + i * I + i2];
                    }
                    int idx = b * C * D * I + c * D * I + d * I + i;
                    output_ptr[idx] = sum;  // + b_ptr[c * I + i];
                }
            }
        }
    }
}
