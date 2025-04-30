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
from cliffordlayers._backend._perf._cliffordnorms import _perf_clifford_g3_group_norm

DEBUG = False

FUNCTION_TO_BENCHMARK = {
    "clifford_linear": _perf_cliffordlinear,
    "get_1d_clifford_kernel": _perf_get_1d_clifford_kernel,
    "get_2d_clifford_kernel": _perf_get_2d_clifford_kernel,
    "get_3d_clifford_kernel": _perf_get_3d_clifford_kernel,
    "clifford_g3_sum_vsilu": _perf_clifford_g3_sum_vsilu,
    "clifford_g3_mean_vsilu": _perf_clifford_g3_mean_vsilu,
    "clifford_g3_linear_vsilu": _perf_clifford_g3_linear_vsilu,
    "clifford_g3_group_norm": _perf_clifford_g3_group_norm,
}


FUNCTION_TO_FLOPS = {
    # FLOP = batch_size * FEATURES_OUT * FEATURES_IN
    "clifford_linear": lambda n: n * 8 * 8 * 4,
    # FLOP = 2 * O * I * 3
    "get_1d_clifford_kernel": lambda n: 2 * n * n * 3,
    # FLOP = 4 * O * I * 7
    "get_2d_clifford_kernel": lambda n: 4 * n * n * 7,
    # FLOP = 8 * O * I * 15
    "get_3d_clifford_kernel": lambda n: 8 * n * n * 15,
    # FLOP = total_elements * 16 (14 for the sigmoid + 2 for other operations)
    "clifford_g3_sum_vsilu": lambda n: n * n * 16,
    # FLOP = total_elements * 16 + n / n
    "clifford_g3_mean_vsilu": lambda n: n * n * 16 + n / n,
    # FLOP = batch_size * channel_size * D * H * C * (3 + 14)
    "clifford_g3_linear_vsilu": lambda n: n * n * 10 * 10 * 3 * (3 + 14),
    # FLOP = n*10*10 (10 * 2 + 1) =  n*10*10 (10 * 2 + 1)
    "clifford_g3_group_norm": lambda n: n * 10 * 10 * (10 * 2 + 1),
}
assert FUNCTION_TO_BENCHMARK.keys() == FUNCTION_TO_FLOPS.keys()
