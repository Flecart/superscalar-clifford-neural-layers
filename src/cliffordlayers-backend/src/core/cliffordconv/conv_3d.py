def code_header_new_t(b, sing: str) -> str:
    code_header = (
        """
    void _clifford_conv_3d_forward_vector_b"""
        + sing
        + """(
        const int b, const int ci, const int li1, const int li2, const int li3, const int n,
        const int co, const int lo1, const int lo2, const int lo3, const int k1, const int k2,
        const int k3, const int stride1, const int stride2, const int stride3, const int padding1,
        const int padding2, const int padding3, const int dilation1, const int dilation2,
        const int dilation3, const int groups, const float *x_ptr, const float *w_ptr,
        const float *g_ptr, const float *bias_ptr, float *kernel_ptr, float *out_ptr) {

    #ifndef __x86_64__
    return  _clifford_conv_3d_forward_unrolling_2b_associativity(B, CI, LI, N, CO, LO, K, stride, padding, dilation,
                                            groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr,
                                            out_ptr);
    #else
            const int x_stride_li3 = n;
            const int x_stride_li2 = n * li3;
            const int x_stride_li1 = n * li3 * li2;
            const int x_stride_ci = n * li3 * li2 * li1;
            const int x_stride_b = n * li3 * li2 * li1 * ci;

            const int w_stride_k2 = k3;
            const int w_stride_k1 = k3 * k2;
            const int w_stride_ci = k3 * k2 * k1;
            const int w_stride_co = k3 * k2 * k1 * ci;
            const int w_stride_n = k3 * k2 * k1 * ci * co;

            const int bias_stride_n = co;

            const int out_stride_lo3 = n;
            const int out_stride_lo2 = n * lo3;
            const int out_stride_lo1 = n * lo3 * lo2;
            const int out_stride_co = n * lo3 * lo2 * lo1;
            const int out_stride_b = n * lo3 * lo2 * lo1 * co;

            const float g1 = g_ptr[0];
            const float g2 = g_ptr[1];
            const float g3 = g_ptr[2];
            const float g12 = g1 * g2;
            const float g13 = g1 * g3;
            const float g23 = g2 * g3;
            const float g123 = g1 * g2 * g3;
            __m256 m_1 = _mm256_setr_ps( g1,1, g1, g1,1,1, g1,1);
            __m256 m_2 = _mm256_setr_ps( g2,- g2,1, g2,-1,- g2,1,-1);
            __m256 m_3 = _mm256_setr_ps( g3,- g3,- g3,1, g3,-1,-1,1);
            __m256 m_4 = _mm256_setr_ps(-g12,g2,-g1,-g12,1, g2,- g1,1);
            __m256 m_5 = _mm256_setr_ps(- g13, g3, g13,- g1,- g3,1, g1,-1);
            __m256 m_6 = _mm256_setr_ps(- g23,- g23, g3,- g2, g3,- g2,1,1);
            __m256 m_7 = _mm256_setr_ps(-g123,-g23,g13,-g12, g3,- g2, g1,1);


            const __m256i perm_indices_b0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            const __m256i perm_indices_b1 = _mm256_setr_epi32(1, 0, 4, 5, 2, 3, 7, 6);
            const __m256i perm_indices_b2 = _mm256_setr_epi32(2, 4, 0, 6, 1, 7, 3, 5);
            const __m256i perm_indices_b3 = _mm256_setr_epi32(3, 5, 6, 0, 7, 1, 2, 4);
            const __m256i perm_indices_b4 = _mm256_setr_epi32(4, 2, 1, 7, 0, 6, 5, 3);
            const __m256i perm_indices_b5 = _mm256_setr_epi32(5, 3, 7, 1, 6, 0, 4, 2);
            const __m256i perm_indices_b6 = _mm256_setr_epi32(6, 7, 3, 2, 5, 4, 0, 1);
            const __m256i perm_indices_b7 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

            __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

            int k1_start, k1_end, k2_start, k2_end, k3_start, k3_end;
            int li1_idx, li2_idx, li3_idx;
            int b_base_idx;
            int b_idx = 0;
"""
    )
    for i in range(b):
        code_header += f"""
            int a_b{i}_base_idx;
            int out_b{i}_base_idx;

    """
    return code_header


code_header = """
void _clifford_conv_3d_forward_vector(
    const int b, const int ci, const int li1, const int li2, const int li3, const int n,
    const int co, const int lo1, const int lo2, const int lo3, const int k1, const int k2,
    const int k3, const int stride1, const int stride2, const int stride3, const int padding1,
    const int padding2, const int padding3, const int dilation1, const int dilation2,
    const int dilation3, const int groups, const float *x_ptr, const float *w_ptr,
    const float *g_ptr, const float *bias_ptr, float *kernel_ptr, float *out_ptr) {

#ifndef __x86_64__
return  _clifford_conv_3d_forward_unrolling_2b_associativity(B, CI, LI, N, CO, LO, K, stride, padding, dilation,
                                        groups, x_ptr, w_ptr, g_ptr, bias_ptr, kernel_ptr,
                                        out_ptr);
#else
        const int x_stride_li3 = n;
        const int x_stride_li2 = n * li3;
        const int x_stride_li1 = n * li3 * li2;
        const int x_stride_ci = n * li3 * li2 * li1;
        const int x_stride_b = n * li3 * li2 * li1 * ci;

        const int w_stride_k2 = k3;
        const int w_stride_k1 = k3 * k2;
        const int w_stride_ci = k3 * k2 * k1;
        const int w_stride_co = k3 * k2 * k1 * ci;
        const int w_stride_n = k3 * k2 * k1 * ci * co;

        const int bias_stride_n = co;

        const int out_stride_lo3 = n;
        const int out_stride_lo2 = n * lo3;
        const int out_stride_lo1 = n * lo3 * lo2;
        const int out_stride_co = n * lo3 * lo2 * lo1;
        const int out_stride_b = n * lo3 * lo2 * lo1 * co;

        const float g1 = g_ptr[0];
        const float g2 = g_ptr[1];
        const float g3 = g_ptr[2];
        const float g12 = g1 * g2;
        const float g13 = g1 * g3;
        const float g23 = g2 * g3;
        const float g123 = g1 * g2 * g3;
        __m256 m_1 = _mm256_setr_ps( g1,1, g1, g1,1,1, g1,1);
        __m256 m_2 = _mm256_setr_ps( g2,- g2,1, g2,-1,- g2,1,-1);
        __m256 m_3 = _mm256_setr_ps( g3,- g3,- g3,1, g3,-1,-1,1);
        __m256 m_4 = _mm256_setr_ps(-g12,g2,-g1,-g12,1, g2,- g1,1);
        __m256 m_5 = _mm256_setr_ps(- g13, g3, g13,- g1,- g3,1, g1,-1);
        __m256 m_6 = _mm256_setr_ps(- g23,- g23, g3,- g2, g3,- g2,1,1);
        __m256 m_7 = _mm256_setr_ps(-g123,-g23,g13,-g12, g3,- g2, g1,1);


        const __m256i perm_indices_b0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i perm_indices_b1 = _mm256_setr_epi32(1, 0, 4, 5, 2, 3, 7, 6);
        const __m256i perm_indices_b2 = _mm256_setr_epi32(2, 4, 0, 6, 1, 7, 3, 5);
        const __m256i perm_indices_b3 = _mm256_setr_epi32(3, 5, 6, 0, 7, 1, 2, 4);
        const __m256i perm_indices_b4 = _mm256_setr_epi32(4, 2, 1, 7, 0, 6, 5, 3);
        const __m256i perm_indices_b5 = _mm256_setr_epi32(5, 3, 7, 1, 6, 0, 4, 2);
        const __m256i perm_indices_b6 = _mm256_setr_epi32(6, 7, 3, 2, 5, 4, 0, 1);
        const __m256i perm_indices_b7 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

        __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

        int k1_start, k1_end, k2_start, k2_end, k3_start, k3_end;
        int li1_idx, li2_idx, li3_idx;

        int a_b0_base_idx, a_b1_base_idx;
        int b_base_idx;
        int out_b0_base_idx, out_b1_base_idx;

        int b_idx = 0;
"""

code_end = """
#endif
}
"""


last_batch = """
        for (; b_idx < b; b_idx++) {
            for (int co_idx = 0; co_idx < co; co_idx++) {
                __m256 init_sum0 = _mm256_setzero_ps();
                if (bias_ptr != nullptr) {
                    __m256i element_offsets = _mm256_mullo_epi32(indices, _mm256_set1_epi32(bias_stride_n));
                    init_sum0 = _mm256_i32gather_ps(bias_ptr + co_idx, element_offsets, 4);
                }
                for (int lo1_idx = 0; lo1_idx < lo1; lo1_idx++) {
                    for (int lo2_idx = 0; lo2_idx < lo2; lo2_idx++) {
                        for (int lo3_idx = 0; lo3_idx < lo3; lo3_idx++) {

                            __m256 sum_0 = init_sum0;
                            __m256 sum_1 = _mm256_setzero_ps();
                            __m256 sum_2 = _mm256_setzero_ps();
                            __m256 sum_3 = _mm256_setzero_ps();
                            __m256 sum_4 = _mm256_setzero_ps();
                            __m256 sum_5 = _mm256_setzero_ps();
                            __m256 sum_6 = _mm256_setzero_ps();
                            __m256 sum_7 = _mm256_setzero_ps();
                            k1_start =
                                std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                            k1_end = std::min(
                                k1, (li1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                            k2_start =
                                std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                            k2_end = std::min(
                                k2, (li2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                            k3_start =
                                std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                            k3_end = std::min(
                                k3, (li3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                            for (int ci_idx = 0; ci_idx < ci; ci_idx++) {
                                for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                    li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                    for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                        li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                        for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
                                            li3_idx = lo3_idx * stride3 + k3_idx * dilation3 - padding3;
                                            a_b0_base_idx = b_idx * x_stride_b + ci_idx * x_stride_ci +
                                                            li1_idx * x_stride_li1 +
                                                            li2_idx * x_stride_li2 +
                                                            li3_idx * x_stride_li3;
                                            __m256 loaded_values = _mm256_load_ps(x_ptr + a_b0_base_idx);
                                            alignas(32) float a_arr[8]; // Ensure 32-byte alignment for __m256
                                            _mm256_store_ps(a_arr, loaded_values);

                                            b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                         k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                         k3_idx;

                                            __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                                            __m256i element_offsets = _mm256_mullo_epi32(indices, _mm256_set1_epi32(w_stride_n));
                                            __m256 b = _mm256_i32gather_ps(w_ptr + b_base_idx, element_offsets, 4);


                                            __m256 loaded_values_b = _mm256_i32gather_ps(w_ptr + b_base_idx, element_offsets, 4);
                                            alignas(32) float b_arr[8]; // Ensure 32-byte alignment for __m256
                                            _mm256_store_ps(b_arr, loaded_values_b );


                                           __m256 a_0 = _mm256_set1_ps(a_arr[0]);
                                           __m256 a_1 = _mm256_set1_ps(a_arr[1]);
                                           __m256 a_2 = _mm256_set1_ps(a_arr[2]);
                                           __m256 a_3 = _mm256_set1_ps(a_arr[3]);
                                           __m256 a_4 = _mm256_set1_ps(a_arr[4]);
                                           __m256 a_5 = _mm256_set1_ps(a_arr[5]);
                                           __m256 a_6 = _mm256_set1_ps(a_arr[6]);
                                           __m256 a_7 = _mm256_set1_ps(a_arr[7]);

                                           sum_0 = _mm256_fmadd_ps(b,a_0,sum_0);
                                           sum_1 = _mm256_fmadd_ps(b,a_1,sum_1);
                                           sum_2 = _mm256_fmadd_ps(b,a_2,sum_2);
                                           sum_3 = _mm256_fmadd_ps(b,a_3,sum_3);
                                           sum_4 = _mm256_fmadd_ps(b,a_4,sum_4);
                                           sum_5 = _mm256_fmadd_ps(b,a_5,sum_5);
                                           sum_6 = _mm256_fmadd_ps(b,a_6,sum_6);
                                           sum_7 = _mm256_fmadd_ps(b,a_7,sum_7);
                                        }
                                    }
                                }
                            }

                            sum_0 = _mm256_permutevar8x32_ps(sum_0, perm_indices_b0);
                            sum_1 = _mm256_permutevar8x32_ps(sum_1, perm_indices_b1);
                            sum_2 = _mm256_permutevar8x32_ps(sum_2, perm_indices_b2);
                            sum_3 = _mm256_permutevar8x32_ps(sum_3, perm_indices_b3);
                            sum_4 = _mm256_permutevar8x32_ps(sum_4, perm_indices_b4);
                            sum_5 = _mm256_permutevar8x32_ps(sum_5, perm_indices_b5);
                            sum_6 = _mm256_permutevar8x32_ps(sum_6, perm_indices_b6);
                            sum_7 = _mm256_permutevar8x32_ps(sum_7, perm_indices_b7);

                            sum_3 = _mm256_mul_ps(sum_3,m_3);
                            sum_5 = _mm256_mul_ps(sum_5,m_5);
                            sum_7 = _mm256_mul_ps(sum_7,m_7);

                            sum_0 = _mm256_fmadd_ps(m_1,sum_1,sum_0);
                            sum_2 = _mm256_fmadd_ps(m_2,sum_2,sum_3);
                            sum_4 = _mm256_fmadd_ps(m_4,sum_4,sum_5);
                            sum_6 = _mm256_fmadd_ps(m_6,sum_6,sum_7);

                            sum_0 = _mm256_add_ps(sum_0,sum_2);
                            sum_4 = _mm256_add_ps(sum_4,sum_6);
                            sum_0 = _mm256_add_ps(sum_0,sum_4);

                            out_b0_base_idx = b_idx * out_stride_b + co_idx * out_stride_co +
                                              lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +
                                              lo3_idx * out_stride_lo3;

                            _mm256_store_ps(&out_ptr[out_b0_base_idx], sum_0);
                        }
                    }
                }
            }
        }
"""


def unroll_b(b):
    unrolled = f"""
        for (; b_idx + {b-1}< b; b_idx+={b}) {{
            for (int co_idx = 0; co_idx < co; co_idx++) {{
                __m256 init_sum0 = _mm256_setzero_ps();
                if (bias_ptr != nullptr) {{
                    __m256i element_offsets = _mm256_mullo_epi32(indices, _mm256_set1_epi32(bias_stride_n));
                    init_sum0 = _mm256_i32gather_ps(bias_ptr + co_idx, element_offsets, 4);
                }}
                for (int lo1_idx = 0; lo1_idx < lo1; lo1_idx++) {{
                    for (int lo2_idx = 0; lo2_idx < lo2; lo2_idx++) {{
                        for (int lo3_idx = 0; lo3_idx < lo3; lo3_idx++) {{
"""
    for i in range(b):
        for j in range(8):
            unrolled += f"\t\t\t\t\t\t\t __m256 sum_b{i}_{j} =" + (
                " init_sum0;\n" if j % 8 == 0 else " _mm256_setzero_ps();\n"
            )

    unrolled += """
                            k1_start =
                                std::max(0, (padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                            k1_end = std::min(
                                k1, (li1 + padding1 - lo1_idx * stride1 + dilation1 - 1) / dilation1);
                            k2_start =
                                std::max(0, (padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                            k2_end = std::min(
                                k2, (li2 + padding2 - lo2_idx * stride2 + dilation2 - 1) / dilation2);
                            k3_start =
                                std::max(0, (padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                            k3_end = std::min(
                                k3, (li3 + padding3 - lo3_idx * stride3 + dilation3 - 1) / dilation3);
                            for (int ci_idx = 0; ci_idx < ci; ci_idx++) {
                                for (int k1_idx = k1_start; k1_idx < k1_end; k1_idx++) {
                                    li1_idx = lo1_idx * stride1 + k1_idx * dilation1 - padding1;
                                    for (int k2_idx = k2_start; k2_idx < k2_end; k2_idx++) {
                                        li2_idx = lo2_idx * stride2 + k2_idx * dilation2 - padding2;
                                        for (int k3_idx = k3_start; k3_idx < k3_end; k3_idx++) {
"""
    for i in range(b):
        unrolled += f"""
                                            a_b{i}_base_idx = (b_idx +{i} ) * x_stride_b + ci_idx * x_stride_ci +
                                                                 li1_idx * x_stride_li1 +
                                                                 li2_idx * x_stride_li2 +
                                                                 li3_idx * x_stride_li3;
                                            __m256 loaded_values_b{i} = _mm256_load_ps(x_ptr + a_b{i}_base_idx);

                                            alignas(32) float a_arr_b{i}[8]; // Ensure 32-byte alignment for __m256
                                            _mm256_store_ps(a_arr_b{i}, loaded_values_b{i});

"""
    unrolled += """
                                            b_base_idx = co_idx * w_stride_co + ci_idx * w_stride_ci +
                                                               k1_idx * w_stride_k1 + k2_idx * w_stride_k2 +
                                                               k3_idx;

                                            __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                                            __m256i element_offsets = _mm256_mullo_epi32(indices, _mm256_set1_epi32(w_stride_n));
                                            __m256 b_val = _mm256_i32gather_ps(w_ptr + b_base_idx, element_offsets, 4);


                                            alignas(32) float b_arr[8]; // Ensure 32-byte alignment for __m256
                                            _mm256_store_ps(b_arr, b_val );

"""
    for i in range(b):
        for j in range(8):
            unrolled += f"\t\t\t\t\t\t\t __m256 a_b{i}_{j} = _mm256_set1_ps(a_arr_b{i}[0 + {j}]);\n"
        unrolled += "\n"
        for j in range(8):
            unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{j} = _mm256_fmadd_ps(b_val,a_b{i}_{j}, sum_b{i}_{j});\n"
        unrolled += "\n"

    unrolled += """
                                        }
                                    }
                                }
                            }

"""
    for i in range(b):
        for j in range(8):
            unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{j} = _mm256_permutevar8x32_ps(sum_b{i}_{j}, perm_indices_b{j});\n"

    unrolled += "\n"

    for i in range(b):
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{3} = _mm256_mul_ps(sum_b{i}_{3},m_3);\n"
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{5} = _mm256_mul_ps(sum_b{i}_{5},m_5);\n"
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{7} = _mm256_mul_ps(sum_b{i}_{7},m_7);\n"

    unrolled += "\n"

    for i in range(b):
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{0} = _mm256_fmadd_ps(m_1,sum_b{i}_{1},sum_b{i}_{0});\n"
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{2} = _mm256_fmadd_ps(m_2,sum_b{i}_{2},sum_b{i}_{3});\n"
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{4} = _mm256_fmadd_ps(m_4,sum_b{i}_{4},sum_b{i}_{5});\n"
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{6} = _mm256_fmadd_ps(m_6,sum_b{i}_{6},sum_b{i}_{7});\n"

    for i in range(b):
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_0 = _mm256_add_ps(sum_b{i}_{0},sum_b{i}_{2});\n"
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_{4} = _mm256_add_ps(sum_b{i}_{4},sum_b{i}_{6});\n"
        unrolled += f"\t\t\t\t\t\t\t sum_b{i}_0 = _mm256_add_ps(sum_b{i}_{0},sum_b{i}_{4});\n"

    for i in range(b):
        unrolled += f"\t\t\t\t\t\t\t int out_b{i}_base_idx = (b_idx + {i}) * out_stride_b + co_idx * out_stride_co +\n"
        unrolled += f"\t\t\t\t\t\t\t\t\t\t\t\t lo1_idx * out_stride_lo1 + lo2_idx * out_stride_lo2 +\n"
        unrolled += f"\t\t\t\t\t\t\t\t\t\t\t\t lo3_idx * out_stride_lo3;\n"
        unrolled += f"\t\t\t\t\t\t\t _mm256_store_ps(&out_ptr[out_b{i}_base_idx], sum_b{i}_{0});\n"

    unrolled += """
                        }
                    }
                }
            }
        }
"""
    return code_header_new_t(b, f"{b}") + unrolled + last_batch + code_end


print(unroll_b(2))
print(unroll_b(4))
print(unroll_b(8))
print(unroll_b(16))
