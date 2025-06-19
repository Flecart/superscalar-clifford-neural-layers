# Support

## How to file issues and get help

This project uses GitHub Issues to track bugs and feature requests. Please search the existing
issues before filing new issues to avoid duplicates.  For new issues, file your bug or
feature request as a new Issue.

For help and questions about using this project, please **REPO MAINTAINER: INSERT INSTRUCTIONS HERE
FOR HOW TO ENGAGE REPO OWNERS OR COMMUNITY FOR HELP. COULD BE A STACK OVERFLOW TAG OR OTHER
CHANNEL. WHERE WILL YOU HELP PEOPLE?**.

## Microsoft Support Policy

Support for this **PROJECT or PRODUCT** is limited to the resources listed above.


clifford_g3_sum_vsilu :
- baseline :                  64: 1.00x, 128: 1.00x, 256: 1.00x, 512: 1.00x, 1024: 1.00x, 2048: 1.00x
- first optimization :        64: 3.02x, 128: 3.46x, 256: 3.66x, 512: 3.75x, 1024: 3.74x, 2048: 3.93x
- vectorized_unrolled :       64: 16.36x, 128: 18.73x, 256: 22.77x, 512: 17.57x, 1024: 16.94x, 2048: 13.66x
- vectorized_unrolled_8 :     64: 17.48x, 128: 31.39x, 256: 28.48x, 512: 17.78x, 1024: 15.92x, 2048: 14.75x
clifford_g3_mean_vsilu :
- baseline :                  64: 1.00x, 128: 1.00x, 256: 1.00x, 512: 1.00x, 1024: 1.00x, 2048: 1.00x
- first optimization :        64: 3.27x, 128: 3.55x, 256: 3.78x, 512: 4.04x, 1024: 4.13x, 2048: 4.34x
- vectorized_8_unrolled :     64: 16.91x, 128: 30.65x, 256: 24.85x, 512: 19.52x, 1024: 19.68x, 2048: 15.43x
- vectorized_unrolled :       64: 15.54x, 128: 18.27x, 256: 17.48x, 512: 15.44x, 1024: 16.62x, 2048: 15.01x
clifford_g3_linear_vsilu :
- baseline :                  4: 1.00x, 8: 1.00x, 16: 1.00x, 32: 1.00x, 64: 1.00x
- first optimization :        4: 2.74x, 8: 2.73x, 16: 2.74x, 32: 2.74x, 64: 2.74x
- vectorized :                4: 2.88x, 8: 2.87x, 16: 2.83x, 32: 2.78x, 64: 2.83x
clifford_linear_1d_forward :
- baseline :                  64: 1.00x, 128: 1.00x, 256: 1.00x, 512: 1.00x, 1024: 1.00x, 2048: 1.00x
- first_optimization :        64: 6.52x, 128: 6.45x, 256: 6.50x, 512: 6.45x, 1024: 6.46x, 2048: 6.46x
- first_vectorization :       64: 27.83x, 128: 27.82x, 256: 27.85x, 512: 27.82x, 1024: 27.80x, 2048: 27.82x
- unrolling_2b :              64: 9.97x, 128: 9.94x, 256: 9.82x, 512: 9.70x, 1024: 9.71x, 2048: 9.77x
- vectorized_load :           64: 23.40x, 128: 23.33x, 256: 23.34x, 512: 23.33x, 1024: 23.31x, 2048: 23.33x
- vectorized_unroll_2b :      64: 36.00x, 128: 35.88x, 256: 35.86x, 512: 36.01x, 1024: 36.02x, 2048: 35.99x
clifford_linear_2d_forward :
- baseline :                  16: 1.00x, 32: 1.00x, 64: 1.00x, 128: 1.00x, 256: 1.00x
- first_optimization :        16: 8.39x, 32: 8.23x, 64: 8.20x, 128: 8.18x, 256: 8.19x
- unrolling_2b :              16: 8.71x, 32: 8.64x, 64: 8.67x, 128: 8.64x, 256: 8.67x
- vectorized :                16: 31.57x, 32: 31.15x, 64: 30.96x, 128: 30.91x, 256: 30.99x
clifford_linear_3d_forward :
- baseline :                  4: 1.00x, 8: 1.00x, 16: 1.00x, 32: 1.00x, 64: 1.00x
- first_optimization :        4: 8.67x, 8: 8.38x, 16: 8.24x, 32: 8.17x, 64: 8.13x
- vectorized :                4: 24.18x, 8: 23.84x, 16: 22.93x, 32: 22.89x, 64: 22.70x
clifford_conv_1d_forward :
- baseline :                  64: 1.00x, 128: 1.00x, 256: 1.00x, 512: 1.00x, 1024: 1.00x, 2048: 1.00x
- first_optimization :        64: 3.52x, 128: 3.52x, 256: 3.52x, 512: 3.52x, 1024: 3.52x, 2048: 3.51x
- kernel_vectorized :         64: 19.66x, 128: 19.60x, 256: 19.63x, 512: 19.55x, 1024: 19.52x, 2048: 19.55x
- kernel_vectorized_2b :      64: 21.92x, 128: 22.12x, 256: 23.51x, 512: 23.38x, 1024: 23.75x, 2048: 23.79x
- kernel_vectorized_4b :      64: 19.25x, 128: 19.20x, 256: 19.21x, 512: 19.25x, 1024: 19.25x, 2048: 19.23x
- kernel_vectorized_4ci :     64: 17.61x, 128: 17.55x, 256: 17.60x, 512: 17.63x, 1024: 17.61x, 2048: 17.60x
- other :                     64: 3.96x, 128: 3.95x, 256: 3.96x, 512: 3.96x, 1024: 3.96x, 2048: 3.95x
- unrolling_2b_associativity : 64: 5.77x, 128: 5.77x, 256: 5.77x, 512: 5.77x, 1024: 5.76x, 2048: 5.76x
- unrolling_4b_associativity_vector : 64: 3.09x, 128: 3.09x, 256: 3.09x, 512: 3.09x, 1024: 3.09x, 2048: 3.09x
clifford_conv_2d_forward :
- baseline :                  4: 1.00x, 8: 1.00x, 16: 1.00x, 32: 1.00x, 64: 1.00x
- first_optimization :        4: 5.79x, 8: 5.78x, 16: 5.78x, 32: 5.78x, 64: 5.79x
- unrolling_2b_associativity : 4: 5.54x, 8: 5.56x, 16: 5.55x, 32: 5.53x, 64: 5.56x
- vector :                    4: 28.25x, 8: 28.41x, 16: 28.40x, 32: 28.37x, 64: 28.38x
- vectorized_2b :             4: 5.56x, 8: 5.55x, 16: 5.55x, 32: 5.55x, 64: 5.55x
clifford_conv_3d_forward :
- baseline :                  4: 1.00x, 8: 1.00x, 16: 1.00x, 32: 1.00x, 64: 1.00x
- unrolling_2b_associativity : 4: 5.64x, 8: 5.65x, 16: 5.65x, 32: 5.65x, 64: 5.65x
- unrolling_vector :          4: 17.26x, 8: 17.25x, 16: 17.26x, 32: 17.25x, 64: 17.27x
- unrolling_vector b2 :       4: 28.68x, 8: 28.65x, 16: 28.68x, 32: 28.68x, 64: 28.74x
clifford_g3_conv_2d_forward :
- 2b :                        16: 2.40x, 32: 2.21x, 64: 2.12x, 128: 2.06x, 256: 2.02x
- baseline :                  16: 1.00x, 32: 1.00x, 64: 1.00x, 128: 1.00x, 256: 1.00x
- first_optimization :        16: 2.34x, 32: 2.15x, 64: 2.06x, 128: 2.00x, 256: 1.96x
- vectorized :                16: 5.56x, 32: 5.19x, 64: 4.97x, 128: 4.81x, 256: 4.72x
- vectorized_4b :             16: 7.60x, 32: 7.01x, 64: 6.73x, 128: 6.51x, 256: 6.37x
- vectorized_4b_loads :       16: 7.68x, 32: 7.04x, 64: 6.74x, 128: 6.55x, 256: 6.43x
clifford_g3_conv_2d_trans_forward :
- baseline :                  1: 1.00x, 2: 1.00x, 4: 1.00x, 8: 1.00x
- first_optimization :        1: 7.86x, 2: 7.99x, 4: 8.02x, 8: 7.97x
- vectorized :                1: 2.35x, 2: 2.38x, 4: 2.39x, 8: 2.38x
- vectorized_w1 :             1: 4.50x, 2: 4.55x, 4: 4.56x, 8: 4.54x
