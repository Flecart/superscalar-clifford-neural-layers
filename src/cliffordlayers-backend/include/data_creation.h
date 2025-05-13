#ifndef DATA_CREATION_H
#define DATA_CREATION_H

#include "cliffordactivations.h"
#include "cliffordkernels.h"
#include "cliffordlinear.h"
#include "cliffordconv.h"
#include "cliffordg3conv.h"
#include <cstdlib>
#include <array>
#include <functional>

void fill_vector(float *x, int n);

float *create_rand_vector(int total_elements);

std::array<std::function<void()>, 2> data_activation_linear(int n, f_activation_linear call_fun);

std::array<std::function<void()>, 2> data_activation(int n, f_activation call_fun);

std::array<std::function<void()>,2>  data_linear(int n,int N,f_linear call_fun) ;

std::array<std::function<void()>, 2> data_conv_1d_forward(int n, f_signature_clifford_conv_1d_forward call_fun);

std::array<std::function<void()>, 2> data_conv_2d_forward(int n, f_signature_clifford_conv_2d_forward call_fun);

std::array<std::function<void()>, 2> data_conv_3d_forward(int n, f_signature_clifford_conv_3d_forward call_fun);

std::array<std::function<void()>, 2> data_conv_clifford_g3_conv_forward(int n, f_signature_clifford_g3_conv_2d_forward call_fun);

std::array<std::function<void()>, 2> data_conv_clifford_g3_conv_trans_forward(int n, f_signature_clifford_g3_conv_2d_forward call_fun);
#endif // DATA_CREATION_H
