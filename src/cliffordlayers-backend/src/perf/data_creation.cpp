#include "data_creation.h"

#include <stdexcept>

void fill_vector(float *x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = (float)(rand()) / ((float)RAND_MAX);
    }
}

float *create_rand_vector(int total_elements) {
// if linux used aligned_alloc
#ifdef __linux__
    float *output = (float *)aligned_alloc(64, total_elements * sizeof(float));
#else
    float *output = (float *)malloc(total_elements * sizeof(float));
#endif
    fill_vector(output, total_elements);
    return output;
}

float *create_signature_vector(int total_elements) {
    float *output = (float *)malloc(total_elements * sizeof(float));
    for (int i = 0; i < total_elements; i++) {
        int tmp = (float)(rand()) / ((float)RAND_MAX);
        if (tmp < 0.33) {
            output[i] = 1.0f;
        } else if (tmp < 0.66) {
            output[i] = -1.0f;
        } else {
            output[i] = 0.0f;
        }
    }
    return output;
}

DataCreation data_activation(int n, f_activation call_fun) {
    const int total_elements = n * n;
    const int last_dim_size = n;
    float *input = create_rand_vector(total_elements);
    float *output = create_rand_vector(total_elements);

    auto fun = [=]() { call_fun(input, output, total_elements, last_dim_size); };
    auto cleanup = [=]() {
        free(input);
        free(output);
    };

    long long bytes_created = 2 * total_elements * sizeof(float);

    return {cleanup, fun, bytes_created};
}

DataCreation data_activation_linear(int n, f_activation_linear call_fun) {
    const int batch_size = n;
    const int channel_size = n;
    const int D = 20;
    const int H = 20;
    const int C = 3;  // Hardcoded in the kernel
    size_t input_size = batch_size * channel_size * D * H * C;
    size_t weights_size = channel_size * C;
    size_t bias_size = channel_size;

    float *input = create_rand_vector(input_size);
    float *conv_weights = create_rand_vector(weights_size);
    float *conv_bias = create_rand_vector(bias_size);
    float *output = create_rand_vector(input_size);

    auto fun = [=]() {
        call_fun(input, conv_weights, conv_bias, output, batch_size, channel_size, D, H);
    };
    auto cleanup = [=]() {
        free(input);
        free(conv_weights);
        free(conv_bias);
        free(output);
    };

    long long bytes_created = (input_size + weights_size + bias_size + input_size) * sizeof(float);

    return {cleanup, fun, bytes_created};
}

DataCreation data_linear(int n, int N, f_linear call_fun) {
    const int B = n;
    int I = 100;
    const int O = 100;
    float *x_ptr = create_rand_vector(B * I * N);
    float *w_ptr = create_rand_vector(O * I * N);
    int dimensions;
    if (N == 2) {
        dimensions = 1;
    } else if (N == 4) {
        dimensions = 2;
    } else if (N == 8) {
        dimensions = 3;
    } else {
        throw std::invalid_argument("Invalid N value. Must be 2, 4, or 8.");
    }
    float *g_ptr = create_signature_vector(dimensions);

    float *bias_ptr = create_rand_vector(N * O);
    float *kernel_ptr = create_rand_vector(N * O * N * I);
    float *out_ptr = create_rand_vector(B * O * N);

    auto fun = [=]() { call_fun(B, I, N, O, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr); };
    auto cleanup = [=]() {
        free(x_ptr);
        free(w_ptr);
        free(g_ptr);
        free(bias_ptr);
        free(kernel_ptr);
        free(out_ptr);
    };

    long long bytes_created =
        (B * I * N + O * I * N + dimensions + N * O + N * O * N * I + B * O * N) * sizeof(float);

    return {cleanup, fun, bytes_created};
}

DataCreation data_conv_1d_forward(int n, f_signature_clifford_conv_1d_forward call_fun) {
    const int B = n;
    const int CI = 8, LI = 100, N = 2, CO = 10, K = 16, stride = 1, padding = 0, dilation = 1,
              groups = 1;
    int LO = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;

    float *x_ptr = create_rand_vector(B * CI * LI * N);
    float *w_ptr = create_rand_vector(N * CO * CI * K / groups);
    float *g_ptr = create_signature_vector(1);
    // g_ptr[0] = -1;  // Example value
    float *bias_ptr = create_rand_vector(N * CO);
    float *kernel_ptr = create_rand_vector(N * CO * N * CI * K / groups);
    float *out_ptr = create_rand_vector(B * CO * LO * N);

    auto fun = [=]() {
        call_fun(B, CI, LI, N, CO, LO, K, stride, padding, dilation, groups, x_ptr, w_ptr, g_ptr,
                 bias_ptr, kernel_ptr, out_ptr);
    };
    auto cleanup = [=]() {
        free(x_ptr);
        free(w_ptr);
        free(g_ptr);
        free(bias_ptr);
        free(kernel_ptr);
        free(out_ptr);
    };

    long long bytes_created = (B * CI * LI * N + N * CO * CI * K / groups + 1 + N * CO +
                               N * CO * N * CI * K / groups + B * CO * LO * N) *
                              sizeof(float);

    return {cleanup, fun, bytes_created};
}

DataCreation data_conv_2d_forward(int n, f_signature_clifford_conv_2d_forward call_fun) {
    const int B = n;
    const int CI = 8, LI = 10, N = 4, CO = 10, K = 10, stride = 1, padding = 0, dilation = 1,
              groups = 1;
    int LO = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;
    float *x_ptr = create_rand_vector(B * CI * LI * LI * N);
    float *w_ptr = create_rand_vector(N * CO * CI * K * K / groups);
    float *g_ptr = create_signature_vector(2);
    // g_ptr[0] = -1;  // Example value
    // g_ptr[1] = -1;  // Example value
    float *bias_ptr = create_rand_vector(N * CO);
    float *kernel_ptr = create_rand_vector(N * CO * N * CI * K * K / groups);
    float *out_ptr = create_rand_vector(B * CO * LO * LO * N);

    auto fun = [=]() {
        call_fun(B, CI, LI, LI, N, CO, LO, LO, K, K, stride, stride, padding, padding, dilation,
                 dilation, groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr, out_ptr);
    };
    auto cleanup = [=]() {
        free(x_ptr);
        free(w_ptr);
        free(g_ptr);
        free(bias_ptr);
        free(kernel_ptr);
        free(out_ptr);
    };

    long long bytes_created = (B * CI * LI * LI * N + N * CO * CI * K * K / groups + 2 + N * CO +
                               N * CO * N * CI * K * K / groups + B * CO * LO * LO * N) *
                              sizeof(float);

    return {cleanup, fun, bytes_created};
}

DataCreation data_conv_3d_forward(int n, f_signature_clifford_conv_3d_forward call_fun) {
    const int B = n;
    const int CI = 8, LI = 10, N = 8, CO = 10, K = 10, stride = 1, padding = 0, dilation = 1,
              groups = 1;
    int LO = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;
    float *x_ptr = create_rand_vector(B * CI * LI * LI * LI * N);
    float *w_ptr = create_rand_vector(N * CO * CI * K * K * K / groups);
    float *g_ptr = create_signature_vector(3);
    // g_ptr[0] = -1;
    // g_ptr[1] = -1;
    // g_ptr[2] = -1;
    float *bias_ptr = create_rand_vector(N * CO);
    float *kernel_ptr = create_rand_vector(N * CO * N * CI * K * K * K / groups);
    float *out_ptr = create_rand_vector(B * CO * LO * LO * LO * N);

    auto fun = [=]() {
        call_fun(B, CI, LI, LI, LI, N, CO, LO, LO, LO, K, K, K, stride, stride, stride, padding,
                 padding, padding, dilation, dilation, dilation, groups, x_ptr, w_ptr, g_ptr,
                 bias_ptr, kernel_ptr, out_ptr);
    };
    auto cleanup = [=]() {
        free(x_ptr);
        free(w_ptr);
        free(g_ptr);
        free(bias_ptr);
        free(kernel_ptr);
        free(out_ptr);
    };

    long long bytes_created =
        (B * CI * LI * LI * LI * N + N * CO * CI * K * K * K / groups + 3 + N * CO +
         N * CO * N * CI * K * K * K / groups + B * CO * LO * LO * LO * N) *
        sizeof(float);

    return {cleanup, fun, bytes_created};
}

DataCreation data_conv_clifford_g3_conv_forward(int n,
                                                f_signature_clifford_g3_conv_2d_forward call_fun) {
    const int B = n;
    const int CI = 8, LI = 10, N = 3, CO = 10, K = 10, stride = 1, padding = 0, dilation = 1,
              groups = 1;
    int LO = (LI + 2 * padding - (dilation * (K - 1) + 1)) / stride + 1;
    float *x_ptr = create_rand_vector(B * CI * LI * LI * N);
    float *w_ptr = create_rand_vector(N * CO * CI * K * K / groups);
    float *bias_ptr = create_rand_vector(N * CO);
    float *kernel_ptr = create_rand_vector(N * CO * N * CI * K * K / groups);
    float *out_ptr = create_rand_vector(B * CO * LO * LO * N);

    auto fun = [=]() {
        call_fun(B, CI, LI, LI, N, CO, LO, LO, K, K, stride, stride, padding, padding, dilation,
                 dilation, groups, x_ptr, w_ptr, bias_ptr, kernel_ptr, out_ptr);
    };
    auto cleanup = [=]() {
        free(x_ptr);
        free(w_ptr);
        free(bias_ptr);
        free(kernel_ptr);
        free(out_ptr);
    };

    long long bytes_created = (B * CI * LI * LI * N + N * CO * CI * K * K / groups + N * CO +
                               N * CO * N * CI * K * K / groups + B * CO * LO * LO * N) *
                              sizeof(float);

    return {cleanup, fun, bytes_created};
}

DataCreation data_conv_clifford_g3_conv_trans_forward(
    int n, f_signature_clifford_g3_conv_2d_forward call_fun) {
    const int B = n;
    const int CI = 8, LI = 10, N = 3, CO = 10, K = 10, stride = 1, padding = 0, dilation = 1,
              groups = 1;
    const int LO = (LI - 1) * stride - 2 * padding + dilation * (K - 1) + 1;
    float *x_ptr = create_rand_vector(B * CI * LI * LI * N);
    float *w_ptr = create_rand_vector(N * CO * CI * K * K / groups);
    float *bias_ptr = create_rand_vector(N * CO);
    float *kernel_ptr = create_rand_vector(N * CO * N * CI * K * K / groups);
    float *out_ptr = create_rand_vector(B * CO * LO * LO * N);

    auto fun = [=]() {
        call_fun(B, CI, LI, LI, N, CO, LO, LO, K, K, stride, stride, padding, padding, dilation,
                 dilation, groups, x_ptr, w_ptr, bias_ptr, kernel_ptr, out_ptr);
    };
    auto cleanup = [=]() {
        free(x_ptr);
        free(w_ptr);
        free(bias_ptr);
        free(kernel_ptr);
        free(out_ptr);
    };

    long long bytes_created = (B * CI * LI * LI * N + N * CO * CI * K * K / groups + N * CO +
                               N * CO * N * CI * K * K / groups + B * CO * LO * LO * N) *
                              sizeof(float);

    return {cleanup, fun, bytes_created};
}
