// tests: test_gcan_layers, test_GCAFluidNet2d.py
// 2D transposed convolutional layer where the features are vectors in G3.
// gcan: CliffordG3ConvTranspose2d::forward

#include <algorithm>

#include "cliffordg3conv.h"
#include "cliffordkernels.h"

void _clifford_g3_conv_2d_trans_forward_base(const float *input_ptr, float *kernel_ptr,
                                             const float *w_ptr, const float *bias_ptr, int sH,
                                             int sW, int pH, int pW, int dH, int dW, int groups,
                                             int C_in, int C_out, int H_out, int H_in, int W_out,
                                             int W_in, int kH, int kW, int N, float *output_ptr) {
    int C_out_per_g = C_out / groups;
    int C_in_per_g = C_in / groups;

    // TODO: _get_clifford_g3_kernel
    _get_clifford_g3_kernel(kH, kW, w_ptr, kernel_ptr);

    size_t total = (size_t)N * C_out * H_out * W_out;
    memset(output_ptr, 0, total * sizeof(float));

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            int in_start = g * C_in_per_g;
            int out_start = g * C_out_per_g;

            for (int ci = 0; ci < C_in_per_g; ++ci) {
                int global_ci = in_start + ci;
                for (int hi = 0; hi < H_in; ++hi) {
                    for (int wi = 0; wi < W_in; ++wi) {
                        float val = input_ptr[((n * C_in + global_ci) * H_in + hi) * W_in + wi];
                        if (val == 0.f) continue;

                        int h0 = hi * sH - pH;
                        int w0 = wi * sW - pW;

                        for (int kh = 0; kh < kH; ++kh) {
                            int ho = h0 + kh * dH;
                            for (int kw = 0; kw < kW; ++kw) {
                                int wo = w0 + kw * dW;

                                for (int co = 0; co < C_out_per_g; ++co) {
                                    float w =
                                        kernel_ptr[((global_ci * C_out_per_g + co) * kH + kh) * kW +
                                                   kw];
                                    float *out_elem =
                                        &output_ptr[((n * C_out + (out_start + co)) * H_out + ho) *
                                                        W_out +
                                                    wo];
                                    *out_elem += val * w;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Add bias
    if (bias_ptr) {
        for (int n = 0; n < N; ++n) {
            for (int co = 0; co < C_out; ++co) {
                float b = bias_ptr[co];
                for (int h = 0; h < H_out; ++h) {
                    for (int w = 0; w < W_out; ++w) {
                        output_ptr[((n * C_out + co) * H_out + h) * W_out + w] += b;
                    }
                }
            }
        }
    }
}

void _clifford_g3_conv_2d_trans_forward(const float *input_ptr, float *kernel_ptr,
                                        const float *w_ptr, const float *bias_ptr, int sH, int sW,
                                        int pH, int pW, int dH, int dW, int groups, int C_in,
                                        int C_out, int H_out, int H_in, int W_out, int W_in, int kH,
                                        int kW, int N, float *output_ptr) {
    _clifford_g3_conv_2d_trans_forward_base(input_ptr, kernel_ptr, w_ptr, bias_ptr, sH, sW, pH, pW,
                                            dH, dW, groups, C_in, C_out, H_out, H_in, W_out, W_in,
                                            kH, kW, N, output_ptr);
}
