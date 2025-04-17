#ifndef CLIFFORD_LINEAR_LAYER_H
#define CLIFFORD_LINEAR_LAYER_H

#include <stdbool.h>

// https://stackoverflow.com/questions/3437404/min-and-max-in-c
 #define max(a,b) \
   ({ __typeof__ (a) _a = (a); \
       __typeof__ (b) _b = (b); \
     _a > _b ? _a : _b; })

struct CliffordLinearLayer;
typedef bool (*KernelGeneratorFunc)(const struct CliffordLinearLayer* layer, float* kernel);

typedef struct CliffordLinearLayer {
    int in_channels;
    int out_channels;
    int dim;          // Dimension of the Clifford algebra (1, 2, or 3)
    int n_blades;     // Number of blades (2^dim)
    bool has_bias;
    float* signature; // Array of size 'dim'
    float* weights;   // Array of size n_blades * out_channels * in_channels
    float* bias;      // Array of size n_blades * out_channels (or NULL if no bias)
    float* kernel;   //  1D array of size: (n_blades * out_channels) x (n_blades * in_channels)
} CliffordLinearLayer;

float rand_float(float min_val, float max_val);
void reset_parameters_c(CliffordLinearLayer* layer);

bool generate_1d_kernel_c(const CliffordLinearLayer* layer, float* kernel);
bool generate_2d_kernel_c(const CliffordLinearLayer* layer, float* kernel);
bool generate_3d_kernel_c(const CliffordLinearLayer* layer, float* kernel);

CliffordLinearLayer* create_clifford_layer(int in_channels, int out_channels, const float* g_sig, int g_dim, bool use_bias);
void destroy_clifford_layer(CliffordLinearLayer* layer);

bool clifford_linear_forward_c(const CliffordLinearLayer* layer, const float* input, float* output, int batch_size);
bool complex_linear_forward_c(const CliffordLinearLayer* layer, const float* input, float* output, int batch_size);

int test_complex_layer();

#endif // CLIFFORD_LINEAR_LAYER_H