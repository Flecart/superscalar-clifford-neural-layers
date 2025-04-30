#include "linalg_utils.h"

#include <math.h>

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
    return 0;
}

int cholesky(float *orig, int n, float *chol, int ofs) {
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
