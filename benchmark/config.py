
from cliffordlayers._backend._perf._cliffordlinear import _perf_cliffordlinear
from cliffordlayers._backend._perf._cliffordkernels import (
    _perf_get_1d_clifford_kernel,
    _perf_get_2d_clifford_kernel,
    _perf_get_3d_clifford_kernel,
)
from cliffordlayers._backend._perf._cliffordactivations import (
    _perf_clifford_g3_sum_vsilu,
    _perf_clifford_g3_mean_vsilu,
    _perf_clifford_g3_linear_vsilu,
)

FUNCTION_TO_BENCHMARK = {
    "clifford_linear": _perf_cliffordlinear,
    "get_1d_clifford_kernel": _perf_get_1d_clifford_kernel,
    "get_2d_clifford_kernel": _perf_get_2d_clifford_kernel,
    "get_3d_clifford_kernel": _perf_get_3d_clifford_kernel,
    "clifford_g3_sum_vsilu": _perf_clifford_g3_sum_vsilu,
    "clifford_g3_mean_vsilu": _perf_clifford_g3_mean_vsilu,
    "clifford_g3_linear_vsilu": _perf_clifford_g3_linear_vsilu,
}

# TODO: check this pls, do it for me
FUNCTION_TO_FLOPS = {
    "clifford_linear": lambda n: n * 8 * 8 * 4,  # batch_size * FEATURES_OUT * FEATURES_IN
    "get_1d_clifford_kernel": lambda n: 2 * n * n * 3,  # 2 * O * I * 3
    "get_2d_clifford_kernel": lambda n: 4 * n * n * 7,  # 4 * O * I * 7
    "get_3d_clifford_kernel": lambda n: 8 * n * n * 15,  # 8 * O * I * 15
    "clifford_g3_sum_vsilu": lambda n: n * n * 3,  # total_elements * 3
    "clifford_g3_mean_vsilu": lambda n: n * n * 3,  # total_elements * 3
    "clifford_g3_linear_vsilu": lambda n: n * n * n * n * 3 * (3 + 1),  # batch_size * channel_size * D * H * C * (C + 1)
}

assert FUNCTION_TO_BENCHMARK.keys() == FUNCTION_TO_FLOPS.keys()
