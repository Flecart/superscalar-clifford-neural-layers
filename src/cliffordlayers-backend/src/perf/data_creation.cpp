#include "data_creation.h"

void fill_vector(float *x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = (float)(rand()) / ((float)RAND_MAX);
    }
}

float *create_rand_vector(int total_elements) {
    float *output = (float *)malloc(total_elements * sizeof(float));
    fill_vector(output, total_elements);
    return output;
}

std::array<std::function<void()>,2>  data_activation(int n,f_activation call_fun) {
    const int total_elements = n * n;
    const int last_dim_size = n;
    float *input = create_rand_vector(total_elements);
    float *output = create_rand_vector(total_elements);
    auto fun = [=](){ call_fun(input, output, total_elements, last_dim_size);};
    return {fun, [=](){
        free(input);
        free(output);
    }};
}

std::array<std::function<void()>,2>  data_activation_linear(int n,f_activation_linear call_fun) {
    const int batch_size = n;
    const int channel_size = n;
    const int D = 10;
    const int H = 10;
    const int C = 3;  // Hardcoded in the kernel
    size_t input_size = batch_size * channel_size * D * H * C;
    size_t weights_size = channel_size * C;
    size_t bias_size = channel_size;

    float *input = create_rand_vector(input_size);
    float *conv_weights = create_rand_vector(weights_size);
    float *conv_bias = create_rand_vector(bias_size);
    float *output = create_rand_vector(input_size);

    auto fun = [=](){
        call_fun(input, conv_weights, conv_bias, output, batch_size, channel_size,
            D, H);
    };
    return {fun, [=](){
        free(input);
        free(conv_weights);
        free(conv_bias);
        free(output);
    }};
}



std::array<std::function<void()>,2>  data_linear(int n,int N,f_linear call_fun) {
    const int B = n ;
    int I = 100;
    const int O = 100;
    float *x_ptr =create_rand_vector(B*I*N) ;
    float *w_ptr = create_rand_vector(O*I*N);
    float *g_ptr = create_rand_vector(1) ;
    float *bias_ptr =create_rand_vector( N*O);
    float *kernel_ptr = create_rand_vector(N*O*N*I);
    float *out_ptr= create_rand_vector(B*O*N);

    auto fun = [=](){
        call_fun(B,I,N,O,x_ptr,w_ptr,g_ptr,bias_ptr,kernel_ptr,out_ptr);
    };
    return {fun, [=](){
        free(x_ptr);
        free(w_ptr);
        free(g_ptr);
        free(bias_ptr);
        free(kernel_ptr);
        free(out_ptr);
    }};
}
