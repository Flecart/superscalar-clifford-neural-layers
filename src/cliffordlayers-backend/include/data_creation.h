#ifndef DATA_CREATION_H
#define DATA_CREATION_H

#include "cliffordactivations.h"
#include "cliffordkernels.h"
#include "cliffordlinear.h"
#include <cstdlib>
#include <array>
#include <functional>

void fill_vector(float *x, int n);

float *create_rand_vector(int total_elements);

std::array<std::function<void()>, 2> data_activation_linear(int n, f_activation_linear call_fun);

std::array<std::function<void()>, 2> data_activation(int n, f_activation call_fun);

std::array<std::function<void()>,2>  data_linear(int n,int N,f_linear call_fun) ;

#endif // DATA_CREATION_H
