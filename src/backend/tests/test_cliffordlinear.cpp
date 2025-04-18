#include <iostream>
#include <cmath>

#include "cliffordlinear.h"
#include "tsc.h"

const int MAX_FLOPS = 1e10;


int test_clifford_1d();


int main(int argc, char* argv[]) {
    test_clifford_1d();
}


int test_clifford_1d() {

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
    if (!clifford_real_linear_forward(layer, input_data, output_clifford, batch_size)) {
        fprintf(stderr, "Clifford forward pass failed.\n");

        free(input_data); free(output_clifford); free(output_complex); destroy_clifford_layer(layer);
        return 1;
    }
    printf("Clifford forward pass successful.\n");

    printf("Performing forward pass using manual complex arithmetic...\n");
    if (!clifford_complex_linear_forward(layer, input_data, output_complex, batch_size)) {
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
