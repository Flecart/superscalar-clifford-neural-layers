#ifndef LINALG_UTILS_H
#define LINALG_UTILS_H

void invert_upper_triangular(const float *U, int n, float *V_ptr);

int batch_triangular_solve_no_lib(const float *U, const float *x, int B, int C, int D, int L,
                                  float *out);

int cholesky(float *orig, int n, float *chol, int ofs = 0);

#endif /* LINALG_UTILS_H */
