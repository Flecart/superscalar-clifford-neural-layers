void _clifford_conv_1d_forward(const float *input, const float *kernel_ptr, const float *bias_ptr,
                               int stride, int padding, int dilation, int groups, int CI, int CO,
                               int LO, int LI, int K, int B, float *output_ptr) {
    // we assume that c in and out are divisible by groups

    for (int b = 0; b < B; b++) {
        for (int co = 0; co < CO; co++) {
            float bias = 0;
            if (bias_ptr != nullptr) {
                bias = bias_ptr[co];
            }
            for (int lo = 0; lo < LO; lo++) {
                float sum = 0;
                for (int ci = 0; ci < CI; ci++) {
                    for (int k = 0; k < K; k++) {
                        int li = lo * stride + k * dilation - padding;
                        if (li >= 0 && li < LI) {
                            sum += input[b * CI * LI + ci * LI + li] *
                                   kernel_ptr[co * CI * K + ci * K + k];
                        }
                    }
                }
                int write_idx = b * CO * LO + co * LO + lo;
                output_ptr[write_idx] = sum + bias;
            }
        }
    }
}
