#ifndef DATA_CREATION_H
#define DATA_CREATION_H

#include <array>
#include <cstdlib>
#include <functional>

#include "cliffordactivations.h"
#include "cliffordconv.h"
#include "cliffordg3conv.h"
#include "cliffordkernels.h"
#include "cliffordlinear.h"

typedef struct DataCreation {
    std::function<void()> cleanup;
    std::function<void()> benchmark;
    long long bytes_created;
} DataCreation;

void fill_vector(float *x, int n);

float *create_rand_vector(int total_elements);

float *create_signature_vector(int total_elements);

DataCreation data_activation_linear(int n, f_activation_linear call_fun);

DataCreation data_activation(int n, f_activation call_fun);

DataCreation data_linear(int n, int N, int dimensions, f_linear call_fun);

DataCreation data_conv_1d_forward(int n, f_signature_clifford_conv_1d_forward call_fun);

DataCreation data_conv_2d_forward(int n, f_signature_clifford_conv_2d_forward call_fun);

DataCreation data_conv_3d_forward(int n, f_signature_clifford_conv_3d_forward call_fun);

DataCreation data_conv_clifford_g3_conv_forward(int n,
                                                f_signature_clifford_g3_conv_2d_forward call_fun);

DataCreation data_conv_clifford_g3_conv_trans_forward(
    int n, f_signature_clifford_g3_conv_2d_forward call_fun);
#endif  // DATA_CREATION_H
