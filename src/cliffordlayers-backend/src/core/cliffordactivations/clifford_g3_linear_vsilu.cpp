#include "cliffordactivations.h"

float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void _clifford_g3_linear_vsilu_current_test(const float *input, const float *conv_weights,
    const float *conv_bias, float *output,
    int batch_size, int channel_size, int D, int H) {
}

void _clifford_g3_linear_vsilu_first_optimization(const float *input, const float *conv_weights,
                                                  const float *conv_bias, float *output,
                                                  int batch_size, int channel_size, int D, int H) {
    int C = 3;
    float sum;
    int idx = 0;
    if (conv_bias == nullptr) {
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < channel_size; ++j) {
                for (int d = 0; d < D; ++d) {
                    for (int h = 0; h < H; ++h) {

                        float acc1 = input[idx] * conv_weights[j * C];
                        float acc2 = input[idx + 1] * conv_weights[j * C + 1];
                        float acc3 = input[idx + 2] * conv_weights[j * C + 2];

                        float sig = 1.0f / (1.0f + expf( -(acc1 + acc2 + acc3)));

                        output[idx] = input[idx] * sig;
                        output[idx + 1] = input[idx + 1] * sig;
                        output[idx + 2] = input[idx + 2] * sig;
                        idx+=3;
                    }
                }
            }
        }
    }else{
        float sum;
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < channel_size; ++j) {
                sum = conv_bias[j];
                for (int d = 0; d < D; ++d) {
                    for (int h = 0; h < H; ++h) {
                        float acc1 = input[idx] * conv_weights[j * C];
                        float acc2 = input[idx + 1] * conv_weights[j * C + 1];
                        float acc3 = input[idx + 2] * conv_weights[j * C + 2];
                        acc1 += acc2;
                        acc3+= sum;
                        float sig = 1.0f / (1.0f + expf( -(acc1 + acc3)));

                        output[idx] = input[idx] * sig;
                        output[idx + 1] = input[idx + 1] * sig;
                        output[idx + 2] = input[idx + 2] * sig;
                        idx+=3;
                    }
                }
            }
        }
    }

}
void _clifford_g3_linear_vsilu_baseline(const float *input, const float *conv_weights,
                                        const float *conv_bias, float *output, int batch_size,
                                        int channel_size, int D, int H) {
    const int C = 3;  // hardcoded in linear vsilu

    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < channel_size; ++j) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    float sum = 0.0f;
                    int idx = i * channel_size * D * H * C + j * D * H * C + d * H * C + h * C;
                    for (int k = 0; k < C; ++k) {
                        int idx_k = idx + k;
                        sum += input[idx_k] * conv_weights[j * C + k];
                    }
                    if (conv_bias != nullptr) {
                        sum += conv_bias[j];
                    }

                    for (int k = 0; k < C; ++k) {
                        output[idx + k] = input[idx + k] * sigmoid(sum);
                    }
                }
            }
        }
    }
}

void _clifford_g3_linear_vsilu(const float *input, const float *conv_weights,
                               const float *conv_bias, float *output, int batch_size,
                               int channel_size, int D, int H) {
    _clifford_g3_linear_vsilu_first_optimization(input, conv_weights, conv_bias, output, batch_size,
                                                 channel_size, D, H);
}

std::map<std::string, f_activation_linear> map_clifford_g3_linear_vsilu = {
    {"baseline", _clifford_g3_linear_vsilu_baseline},
    {"first optimization", _clifford_g3_linear_vsilu_first_optimization},
    // {"current test", _clifford_g3_linear_vsilu_current_test},
};
