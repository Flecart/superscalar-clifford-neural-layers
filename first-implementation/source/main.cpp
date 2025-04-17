#include <iostream>

#include "./clifford-linear.h"
#include "./tsc.h"

const int MAX_FLOPS = 1e10;

int main(int argc, char* argv[]) {
    // if you want to test same as C function, just run
    test_complex_layer();

    // The following is the performance stuff that we might need to get performance.
    int in_channels = 8;
    int out_channels = 16;
    float signature[] = {-1.0f}; // Cl(0,1) - isomorphic to complex numbers
    int dim = sizeof(signature) / sizeof(signature[0]);
    bool use_bias = true;

    int batch_size = 4; // we can use this to control the number of flops.
    if (argc > 1) {
        batch_size = atoi(argv[1]);
    }

    CliffordLinearLayer* layer = create_clifford_layer(in_channels, out_channels, signature, dim, use_bias);
    if (!layer) {
        return 1; // Error occurred during creation
    }
     if (layer->dim != 1 || layer->n_blades != 2) {
        std::cerr << "Error: This test requires a 1D Clifford layer (n_blades=2).\n";
        destroy_clifford_layer(layer);
        return 1;
    }
    printf("Layer created: %dD Clifford, %d blades, In=%d, Out=%d, Bias=%s\n",
           layer->dim, layer->n_blades, layer->in_channels, layer->out_channels, layer->has_bias ? "Yes" : "No");

    long input_size = (long)batch_size * layer->in_channels * layer->n_blades;
    long output_size = (long)batch_size * layer->out_channels * layer->n_blades;

    long long int flops = layer->n_blades* layer->n_blades * (long)batch_size * layer->out_channels * layer->in_channels * 2;
    int iterations = MAX_FLOPS / flops;  // easier to compare with different flops, if the total number of flops is the same.

    #ifdef __linux__

    myInt64 start;
    myInt64 cpu_time_used = 0;

    for (int i = 0; i < iterations; ++i) {
        // re-allocate for cold-cache
        float* input_data = (float*)aligned_alloc(64, input_size * sizeof(float));  
        float* output_clifford = (float*)aligned_alloc(64, output_size * sizeof(float));
        start = start_tsc();
        clifford_linear_forward_c(layer, input_data, output_clifford, batch_size);
        cpu_time_used += stop_tsc(start);

        free(input_data);
        free(output_clifford);
    }
    double used_cycles = (double)cpu_time_used / (double)iterations;
    // number of flops is batch_size * features_out * features_in * 2
    printf("Time taken for %d iterations: %f cycles, %f flops/cycle\n", iterations, used_cycles, (double)flops / used_cycles);

    #else
    // TODO: MAC people job, 
    #endif

    destroy_clifford_layer(layer);
}