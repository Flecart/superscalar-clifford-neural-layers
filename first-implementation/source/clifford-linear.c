#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h> // For memcpy if needed, but manual copy is used here
#include <time.h>   // For srand

#include "./clifford-linear.h"

float rand_float(float min_val, float max_val) {
    return min_val + (float)rand() / ((float)RAND_MAX / (max_val - min_val));
}

void reset_parameters_c(CliffordLinearLayer* layer) {
    if (!layer || !layer->weights) return;

    // Kaiming uniform for weights
    // Fan-in = n_blades * in_channels (considering the effective input size for the kernel)
    long fan_in = (long)layer->n_blades * layer->in_channels;
    float gain = sqrtf(2.0f / (1.0f)); // Gain for LeakyReLU (default is sqrt(2)) - use 1 if not specified. Let's assume gain=1 for simplicity like default linear
    float std_dev = gain / sqrtf((float)fan_in);
    float bound = sqrtf(3.0f) * std_dev; // Bound for uniform distribution

    long num_weight_elements = (long)layer->n_blades * layer->out_channels * layer->in_channels;
    for (long i = 0; i < num_weight_elements; ++i) {
        layer->weights[i] = rand_float(-bound, bound);
    }

    // Uniform for bias
    if (layer->has_bias && layer->bias) {
        float bias_bound = 1.0f / sqrtf((float)fan_in);
        long num_bias_elements = (long)layer->n_blades * layer->out_channels;
        for (long i = 0; i < num_bias_elements; ++i) {
            layer->bias[i] = rand_float(-bias_bound, bias_bound);
        }
    }
}

/**
 * @brief Computes the 1D Clifford kernel (manual implementation)
 * Kernel dimensions: (N*O) x (N*I) where N=n_blades, O=out_channels, I=in_channels
 * Output `kernel` must be pre-allocated with size (2*O) * (2*I)
 * @param layer Layer configuration and weights
 * @param kernel Output buffer for the kernel matrix
 * @return true on success, false on failure
 */
bool generate_1d_kernel_c(const CliffordLinearLayer* layer, float* kernel) {
    if (!layer || !kernel || layer->dim != 1 || layer->n_blades != 2) return false;

    const int N = 2; // n_blades
    const int O = layer->out_channels;
    const int I = layer->in_channels;
    const float* w = layer->weights; // Shape: N x O x I
    const float* g = layer->signature; // Shape: dim (1)

    const int KERNEL_ROWS = N * O;
    const int KERNEL_COLS = N * I;

    // Equivalent to:
    // k0 = torch::cat({w[0], g[0] * w[1]}, 1);
    // k1 = torch::cat({w[1], w[0]}, 1);
    // k = torch::cat({k0, k1}, 0);

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            kernel[o * KERNEL_COLS + i] = w[0 * O * I + o * I + i];
            kernel[o * KERNEL_COLS + (I + i)] = g[0] * w[1 * O * I + o * I + i];
        }

        for (int i = 0; i < I; ++i) {
            kernel[(O + o) * KERNEL_COLS + i] = w[1 * O * I + o * I + i];
            kernel[(O + o) * KERNEL_COLS + (I + i)] = w[0 * O * I + o * I + i];
        }
    }
    return true;
}

/**
 * @brief Computes the 2D Clifford kernel (manual implementation)
 * Kernel dimensions: (N*O) x (N*I) where N=n_blades, O=out_channels, I=in_channels
 * Output `kernel` must be pre-allocated with size (4*O) * (4*I)
 * @param layer Layer configuration and weights
 * @param kernel Output buffer for the kernel matrix
 * @return true on success, false on failure
 */
bool generate_2d_kernel_c(const CliffordLinearLayer* layer, float* kernel) {
    if (!layer || !kernel || layer->dim != 2 || layer->n_blades != 4) return false;

    const int N = 4; // n_blades
    const int O = layer->out_channels;
    const int I = layer->in_channels;
    const float* w = layer->weights; // Shape: N x O x I
    const float* g = layer->signature; // Shape: dim (2)

    const int KERNEL_ROWS = N * O;
    const int KERNEL_COLS = N * I;

    const float* w0 = w + 0 * O * I;
    const float* w1 = w + 1 * O * I;
    const float* w2 = w + 2 * O * I;
    const float* w3 = w + 3 * O * I;
    float g0 = g[0];
    float g1 = g[1];

    // Equivalent to:
    // k0 = cat({w[0], g[0]*w[1], g[1]*w[2], -g[0]*g[1]*w[3]}, 1)
    // k1 = cat({w[1], w[0], -g[1]*w[3], g[1]*w[2]}, 1)
    // k2 = cat({w[2], g[0]*w[3], w[0], -g[0]*w[1]}, 1)
    // k3 = cat({w[3], w[2], -w[1], w[0]}, 1)
    // k = cat({k0, k1, k2, k3}, 0)

    for (int o = 0; o < O; ++o) {
        int row_base0 = o * KERNEL_COLS;
        for (int i = 0; i < I; ++i) {
            kernel[row_base0 + 0*I + i] = w0[o * I + i];
            kernel[row_base0 + 1*I + i] = g0 * w1[o * I + i];
            kernel[row_base0 + 2*I + i] = g1 * w2[o * I + i];
            kernel[row_base0 + 3*I + i] = -g0 * g1 * w3[o * I + i];
        }

        int row_base1 = (O + o) * KERNEL_COLS;
         for (int i = 0; i < I; ++i) {
            kernel[row_base1 + 0*I + i] = w1[o * I + i];
            kernel[row_base1 + 1*I + i] = w0[o * I + i];
            kernel[row_base1 + 2*I + i] = -g1 * w3[o * I + i];
            kernel[row_base1 + 3*I + i] = g1 * w2[o * I + i];
         }

        int row_base2 = (2 * O + o) * KERNEL_COLS;
        for (int i = 0; i < I; ++i) {
            kernel[row_base2 + 0*I + i] = w2[o * I + i];
            kernel[row_base2 + 1*I + i] = g0 * w3[o * I + i];
            kernel[row_base2 + 2*I + i] = w0[o * I + i];
            kernel[row_base2 + 3*I + i] = -g0 * w1[o * I + i];
        }

        int row_base3 = (3 * O + o) * KERNEL_COLS;
        for (int i = 0; i < I; ++i) {
            kernel[row_base3 + 0*I + i] = w3[o * I + i];
            kernel[row_base3 + 1*I + i] = w2[o * I + i];
            kernel[row_base3 + 2*I + i] = -w1[o * I + i];
            kernel[row_base3 + 3*I + i] = w0[o * I + i];
        }
    }
    return true;
}

/**
 * @brief Computes the 3D Clifford kernel (manual implementation)
 * Kernel dimensions: (N*O) x (N*I) where N=n_blades, O=out_channels, I=in_channels
 * Output `kernel` must be pre-allocated with size (8*O) * (8*I)
 * @param layer Layer configuration and weights
 * @param kernel Output buffer for the kernel matrix
 * @return true on success, false on failure
 */
bool generate_3d_kernel_c(const CliffordLinearLayer* layer, float* kernel) {
    if (!layer || !kernel || layer->dim != 3 || layer->n_blades != 8) return false;

    const int N = 8;
    const int O = layer->out_channels;
    const int I = layer->in_channels;
    const float* w = layer->weights; // Shape: N x O x I
    const float* g = layer->signature; // Shape: dim (3)

    const int KERNEL_ROWS = N * O;
    const int KERNEL_COLS = N * I;


    const float* w0 = w + 0*O*I; const float* w1 = w + 1*O*I;
    const float* w2 = w + 2*O*I; const float* w3 = w + 3*O*I;
    const float* w4 = w + 4*O*I; const float* w5 = w + 5*O*I;
    const float* w6 = w + 6*O*I; const float* w7 = w + 7*O*I;

    float g0=g[0], g1=g[1], g2=g[2];
    float g01 = g0*g1, g02=g0*g2, g12=g1*g2, g012 = g0*g1*g2;

    for (int o = 0; o < O; ++o) {
        for (int i = 0; i < I; ++i) {
            int oi = o * I + i;


            int rb0 = (0*O + o) * KERNEL_COLS;
            kernel[rb0 + 0*I + i] = w0[oi];
            kernel[rb0 + 1*I + i] = g0 * w1[oi];
            kernel[rb0 + 2*I + i] = g1 * w2[oi];
            kernel[rb0 + 3*I + i] = g2 * w3[oi];
            kernel[rb0 + 4*I + i] = -g01 * w4[oi];
            kernel[rb0 + 5*I + i] = -g02 * w5[oi];
            kernel[rb0 + 6*I + i] = -g12 * w6[oi];
            kernel[rb0 + 7*I + i] = -g012 * w7[oi];


            int rb1 = (1*O + o) * KERNEL_COLS;
            kernel[rb1 + 0*I + i] = w1[oi];
            kernel[rb1 + 1*I + i] = w0[oi];
            kernel[rb1 + 2*I + i] = -g1 * w4[oi];
            kernel[rb1 + 3*I + i] = -g2 * w5[oi];
            kernel[rb1 + 4*I + i] = g1 * w2[oi];
            kernel[rb1 + 5*I + i] = g2 * w3[oi];
            kernel[rb1 + 6*I + i] = -g12 * w7[oi];
            kernel[rb1 + 7*I + i] = -g12 * w6[oi];


            int rb2 = (2*O + o) * KERNEL_COLS;
            kernel[rb2 + 0*I + i] = w2[oi];
            kernel[rb2 + 1*I + i] = g0 * w4[oi];
            kernel[rb2 + 2*I + i] = w0[oi];
            kernel[rb2 + 3*I + i] = -g2 * w6[oi];
            kernel[rb2 + 4*I + i] = -g0 * w1[oi];
            kernel[rb2 + 5*I + i] = g02 * w7[oi];
            kernel[rb2 + 6*I + i] = g2 * w3[oi];
            kernel[rb2 + 7*I + i] = g02 * w5[oi];


            int rb3 = (3*O + o) * KERNEL_COLS;
            kernel[rb3 + 0*I + i] = w3[oi];
            kernel[rb3 + 1*I + i] = g0 * w5[oi];
            kernel[rb3 + 2*I + i] = g1 * w6[oi];
            kernel[rb3 + 3*I + i] = w0[oi];
            kernel[rb3 + 4*I + i] = -g01 * w7[oi];
            kernel[rb3 + 5*I + i] = -g0 * w1[oi];
            kernel[rb3 + 6*I + i] = -g1 * w2[oi];
            kernel[rb3 + 7*I + i] = -g01 * w4[oi];


            int rb4 = (4*O + o) * KERNEL_COLS;
            kernel[rb4 + 0*I + i] = w4[oi];
            kernel[rb4 + 1*I + i] = w2[oi];
            kernel[rb4 + 2*I + i] = -w1[oi];
            kernel[rb4 + 3*I + i] = g2 * w7[oi];
            kernel[rb4 + 4*I + i] = w0[oi];
            kernel[rb4 + 5*I + i] = -g2 * w6[oi];
            kernel[rb4 + 6*I + i] = g2 * w5[oi];
            kernel[rb4 + 7*I + i] = g2 * w3[oi];


            int rb5 = (5*O + o) * KERNEL_COLS;
            kernel[rb5 + 0*I + i] = w5[oi];
            kernel[rb5 + 1*I + i] = w3[oi];
            kernel[rb5 + 2*I + i] = -g1 * w7[oi];
            kernel[rb5 + 3*I + i] = -w1[oi];
            kernel[rb5 + 4*I + i] = g1 * w6[oi];
            kernel[rb5 + 5*I + i] = w0[oi];
            kernel[rb5 + 6*I + i] = -g1 * w4[oi];
            kernel[rb5 + 7*I + i] = -g1 * w2[oi];


            int rb6 = (6*O + o) * KERNEL_COLS;
            kernel[rb6 + 0*I + i] = w6[oi];
            kernel[rb6 + 1*I + i] = g0 * w7[oi];
            kernel[rb6 + 2*I + i] = w3[oi];
            kernel[rb6 + 3*I + i] = -w2[oi];
            kernel[rb6 + 4*I + i] = -g0 * w5[oi];
            kernel[rb6 + 5*I + i] = g0 * w4[oi];
            kernel[rb6 + 6*I + i] = w0[oi];
            kernel[rb6 + 7*I + i] = g0 * w1[oi];


            int rb7 = (7*O + o) * KERNEL_COLS;
            kernel[rb7 + 0*I + i] = w7[oi];
            kernel[rb7 + 1*I + i] = w6[oi];
            kernel[rb7 + 2*I + i] = -w5[oi];
            kernel[rb7 + 3*I + i] = w4[oi];
            kernel[rb7 + 4*I + i] = w3[oi];
            kernel[rb7 + 5*I + i] = -w2[oi];
            kernel[rb7 + 6*I + i] = w1[oi];
            kernel[rb7 + 7*I + i] = w0[oi];
        }
    }
    return true;
}






/**
 * @brief Creates and initializes a CliffordLinearLayer.
 * @param in_channels Number of input channels.
 * @param out_channels Number of output channels.
 * @param g_sig Array of signature values (e.g., {1.0} for 1D, {-1.0, -1.0} for Cl(0,2)).
 * @param g_dim Dimension of the signature array 'g_sig'.
 * @param bias Whether to include a bias term.
 * @return Pointer to the created layer, or NULL on error.
 */
CliffordLinearLayer* create_clifford_layer(int in_channels, int out_channels, const float* g_sig, int g_dim, bool use_bias) {
    if (in_channels <= 0 || out_channels <= 0 || g_dim <= 0 || g_dim > 3 || !g_sig) {
        fprintf(stderr, "Error: Invalid arguments for layer creation.\n");
        return NULL;
    }

    CliffordLinearLayer* layer = (CliffordLinearLayer*)malloc(sizeof(CliffordLinearLayer));
    if (!layer) {
        perror("Error allocating layer struct");
        return NULL;
    }

    layer->in_channels = in_channels;
    layer->out_channels = out_channels;
    layer->dim = g_dim;
    layer->has_bias = use_bias;
    layer->signature = NULL;
    layer->weights = NULL;
    layer->bias = NULL;

    KernelGeneratorFunc generate_kernel = NULL;

    switch (layer->dim) {
        case 1:
            printf("Using 1D Clifford algebra\n");
            layer->n_blades = 2;
            generate_kernel = generate_1d_kernel_c;
            break;
        case 2:
            printf("Using 2D Clifford algebra\n");
            layer->n_blades = 4;
            generate_kernel = generate_2d_kernel_c;
            break;
        case 3:
            printf("Using 3D Clifford algebra\n");
            layer->n_blades = 8;
            generate_kernel = generate_3d_kernel_c;
            break;
        default:
            fprintf(stderr, "Error: Unsupported Clifford algebra dimension: %d\n", layer->dim);
            free(layer);
            return NULL;
    }


    layer->signature = (float*)aligned_alloc(64, max(64, layer->dim * sizeof(float)));
    if (!layer->signature) {
        perror("Error allocating signature");
        free(layer);
        return NULL;
    }
    memcpy(layer->signature, g_sig, layer->dim * sizeof(float));


    long weight_size = (long)layer->n_blades * layer->out_channels * layer->in_channels;
    layer->weights = (float*)aligned_alloc(64, weight_size * sizeof(float));
    if (!layer->weights) {
        perror("Error allocating weights");
        free(layer->signature);
        free(layer);
        return NULL;
    }


    if (layer->has_bias) {
        long bias_size = (long)layer->n_blades * layer->out_channels;
        layer->bias = (float*)aligned_alloc(64, bias_size * sizeof(float));
        if (!layer->bias) {
            perror("Error allocating bias");
            free(layer->weights);
            free(layer->signature);
            free(layer);
            return NULL;
        }
    } else {
        layer->bias = NULL;
    }




    reset_parameters_c(layer);

    const int N = layer->n_blades;
    const int I = layer->in_channels;
    const int O = layer->out_channels;

    const int FEATURES_IN = N * I;
    const int FEATURES_OUT = N * O;

    layer->kernel = (float*)aligned_alloc(64, (long)FEATURES_OUT * FEATURES_IN * sizeof(float));
    if (!layer->kernel) {
        perror("Error allocating kernel for forward pass");
        return NULL;
    }
    if (!generate_kernel(layer, layer->kernel)) {
        fprintf(stderr, "Error: Failed to generate kernel.\n");
        free(layer->kernel);
        return NULL;
    }

    return layer;
}

/**
 * @brief Frees the memory associated with a CliffordLinearLayer.
 * @param layer Pointer to the layer to destroy.
 */
void destroy_clifford_layer(CliffordLinearLayer* layer) {
    if (layer) {
        free(layer->signature);
        free(layer->weights);
        free(layer->bias);
        free(layer->kernel);
        free(layer);
    }
}

/**
 * @brief Performs the forward pass of the Clifford Linear layer.
 * Input shape:  (batch_size, in_channels, n_blades)
 * Output shape: (batch_size, out_channels, n_blades)
 *
 * @param layer The configured Clifford layer.
 * @param input Input data array. Total size must be batch_size * in_channels * n_blades.
 * @param output Output data array. Must be pre-allocated with size batch_size * out_channels * n_blades.
 * @param batch_size The number of samples in the batch.
 * @return true on success, false on failure.
 */
bool clifford_linear_forward_c(const CliffordLinearLayer* layer, const float* input, float* output, int batch_size) {
    const int N = layer->n_blades;
    const int I = layer->in_channels;
    const int O = layer->out_channels;

    const int FEATURES_IN = N * I;
    const int FEATURES_OUT = N * O;



    // 3. Perform the matrix multiplication: output_flat = input_flat @ kernel^T + bias_flat
    //    input_flat: (B, FEATURES_IN)  (conceptually, accessed directly)
    //    kernel:     (FEATURES_OUT, FEATURES_IN) (this is Weight 'W')
    //    bias_flat:  (FEATURES_OUT) (conceptually, accessed directly)
    //    output_flat:(B, FEATURES_OUT) (conceptually, stored directly)

    for (int b = 0; b < batch_size; ++b) {
        const float* current_input_batch = input + (long)b * I * N;
        float* current_output_batch = output + (long)b * O * N;

        for (int j = 0; j < FEATURES_OUT; ++j) {
            float sum = 0.0f;

            for (int k = 0; k < FEATURES_IN; ++k) {
                float kernel_val = layer->kernel[(long)j * FEATURES_IN + k];

                // --- Optimization: Access input directly using k ---
                // Input original shape: B x I x N
                // LibTorch permutes to B x N x I then flattens to B x (N*I)
                // So input_flat[b][k] where k = n_in * I + i corresponds to
                // input_original[b][i][n_in]
                float input_val = current_input_batch[(k % I) * N + (k / I)];
                sum += input_val * kernel_val;
            }

            if (layer->has_bias && layer->bias) {
                sum += layer->bias[j];
            }

            // Index in flat output array: b * O * N + o * N + n_out
            // We need to map flat output index 'j' back to (o, n_out)
            int n_out_store = j / O;
            int o_store = j % O;
            current_output_batch[o_store * N + n_out_store] = sum;
        }
    }

    return true;
}

/**
 * @brief Performs forward pass using complex number arithmetic (for 1D Clifford).
 * Assumes layer->dim == 1 and layer->n_blades == 2.
 * Input shape:  (batch_size, in_channels, 2) -> treated as (B, I) complex
 * Output shape: (batch_size, out_channels, 2) -> treated as (B, O) complex
 * Weights shape: (2, out_channels, in_channels) -> treated as (O, I) complex
 * Bias shape:   (2, out_channels) -> treated as (O) complex
 * Calculation: output = input @ weights^T + bias (complex)
 *
 * @param layer The 1D Clifford layer (contains weights and bias).
 * @param input Input data array (B x I x 2).
 * @param output Output data array (pre-allocated B x O x 2).
 * @param batch_size Number of samples.
 * @return true on success, false on failure.
 */
bool complex_linear_forward_c(const CliffordLinearLayer* layer, const float* input, float* output, int batch_size) {

    if (!layer || !input || !output || batch_size <= 0) {
        fprintf(stderr, "Error: Invalid arguments for complex forward pass.\n");
        return false;
    }

    if (layer->dim != 1 || layer->n_blades != 2) {
        fprintf(stderr, "Error: Complex forward pass is only applicable to 1D Clifford layers (n_blades=2).\n");
        return false;
    }
     if (layer->has_bias && !layer->bias) {
        fprintf(stderr, "Error: Layer configured with bias but bias data is NULL.\n");
        return false;
    }


    const int I = layer->in_channels;
    const int O = layer->out_channels;
    const int N = 2;

    const float* w = layer->weights;
    const float* b = layer->bias;


    for (int batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
        const float* current_input_batch = input + (long)batch_idx * I * N;
        float* current_output_batch = output + (long)batch_idx * O * N;


        for (int o = 0; o < O; ++o) {
            float sum_real = 0.0f;
            float sum_imag = 0.0f;
            for (int i = 0; i < I; ++i) {
                float x_bi = current_input_batch[i * N + 0];
                float y_bi = current_input_batch[i * N + 1];
                float u_oi = w[0 * O * I + o * I + i];
                float v_oi = w[1 * O * I + o * I + i];
                sum_real += x_bi * u_oi - y_bi * v_oi;
                sum_imag += x_bi * v_oi + y_bi * u_oi;
            }


            if (layer->has_bias) {
                sum_real += b[0 * O + o];
                sum_imag += b[1 * O + o];
            }

            current_output_batch[o * N + 0] = sum_real;
            current_output_batch[o * N + 1] = sum_imag;
        }
    }

    return true;
}

int test_complex_layer() {

    int in_channels = 8;
    int out_channels = 16;
    float signature[] = {-1.0f};

    int dim = sizeof(signature) / sizeof(signature[0]);
    bool use_bias = true;
    int batch_size = 4;
    float tolerance = 1e-5f;

    srand(time(NULL));

    printf("Creating Layer...\n");
    CliffordLinearLayer* layer = create_clifford_layer(in_channels, out_channels, signature, dim, use_bias);
    if (!layer) {
        return 1;
    }
     if (layer->dim != 1 || layer->n_blades != 2) {
        fprintf(stderr, "Error: This test requires a 1D Clifford layer (n_blades=2).\n");
        destroy_clifford_layer(layer);
        return 1;
    }
    printf("Layer created: %dD Clifford, %d blades, In=%d, Out=%d, Bias=%s\n",
           layer->dim, layer->n_blades, layer->in_channels, layer->out_channels, layer->has_bias ? "Yes" : "No");

    long input_size = (long)batch_size * layer->in_channels * layer->n_blades;
    float* input_data = (float*)malloc(input_size * sizeof(float));
    if (!input_data) {
        perror("Failed to allocate input data");
        destroy_clifford_layer(layer);
        return 1;
    }
    printf("Generating %ld random input elements...\n", input_size);
    for(long i=0; i< input_size; ++i) {
        input_data[i] = rand_float(-1.0f, 1.0f);
    }


    long output_size = (long)batch_size * layer->out_channels * layer->n_blades;
    float* output_clifford = (float*)malloc(output_size * sizeof(float));
    float* output_complex = (float*)malloc(output_size * sizeof(float));
    if (!output_clifford || !output_complex) {
        perror("Failed to allocate output buffers");
        free(input_data);
        free(output_clifford);
        free(output_complex);
        destroy_clifford_layer(layer);
        return 1;
    }
    printf("Output buffers allocated (%ld elements each).\n", output_size);

    printf("Performing forward pass using Clifford kernel...\n");
    if (!clifford_linear_forward_c(layer, input_data, output_clifford, batch_size)) {
        fprintf(stderr, "Clifford forward pass failed.\n");

        free(input_data); free(output_clifford); free(output_complex); destroy_clifford_layer(layer);
        return 1;
    }
    printf("Clifford forward pass successful.\n");

    printf("Performing forward pass using manual complex arithmetic...\n");
    if (!complex_linear_forward_c(layer, input_data, output_complex, batch_size)) {
         fprintf(stderr, "Complex forward pass failed.\n");

        free(input_data); free(output_clifford); free(output_complex); destroy_clifford_layer(layer);
        return 1;
    }
    printf("Complex forward pass successful.\n");

    printf("Comparing results (tolerance: %e)...\n", tolerance);
    double max_diff = 0.0;
    double sum_diff = 0.0;
    bool mismatch_found = false;
    for (long i = 0; i < output_size; ++i) {
        double diff = fabs((double)output_clifford[i] - (double)output_complex[i]);
        sum_diff += diff;
        if (diff > max_diff) {
            max_diff = diff;
        }

        if (diff > tolerance) {
             if (!mismatch_found) {
                printf("Mismatch found!\n");
                printf("Index        | Clifford Output | Complex Output  | Difference\n");
                printf("-------------|-----------------|-----------------|-------------\n");
             }
             printf("%-12ld | %-15.8f | %-15.8f | %e\n", i, output_clifford[i], output_complex[i], diff);
             mismatch_found = true;
        }
    }

    if (!mismatch_found) {
        printf("Outputs match within tolerance.\n");
    } else {
         printf("Outputs DO NOT match within tolerance.\n");
    }
    printf("Maximum absolute difference: %e\n", max_diff);
    printf("Sum of absolute differences: %e\n", sum_diff);
    printf("Average absolute difference: %e\n", output_size > 0 ? sum_diff / output_size : 0.0);

    printf("Cleaning up...\n");
    free(input_data);
    free(output_clifford);
    free(output_complex);
    destroy_clifford_layer(layer);
    printf("Done.\n");

    return mismatch_found ? 1 : 0;
}
