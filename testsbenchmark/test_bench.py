import time

from . import *

def something(duration=0.000001):
    """
    Function that needs some serious benchmarking.
    """
    time.sleep(duration)
    # You may return anything you want, like the result of a computation
    return 123

def test_b_clifford_conv_1d_forward_16(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_conv_1d_forward, warmup_rounds=0, rounds=5, args=(16,))

def test_b_clifford_conv_1d_forward_32(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_conv_1d_forward, warmup_rounds=0, rounds=5, args=(32,))

def test_b_clifford_conv_1d_forward_64(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_conv_1d_forward, warmup_rounds=0, rounds=5, args=(64,))

def test_b_clifford_conv_1d_forward_128(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_conv_1d_forward, warmup_rounds=0, rounds=5, args=(128,))

def test_b_clifford_conv_1d_forward_256(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_conv_1d_forward, warmup_rounds=0, rounds=5, args=(256,))

---

def test_b_clifford_conv_2d_forward(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_conv_2d_forward, warmup_rounds=0, rounds=5)

def test_b_clifford_conv_3d_forward(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_3d_forward, warmup_rounds=0, rounds=5)

def test_b_clifford_linear_1d_forward(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_linear_1d_forward, warmup_rounds=0, rounds=5, args=(512,))

def test_b_clifford_linear_2d_forward(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_linear_2d_forward, warmup_rounds=0, rounds=5, args=(512,))

def test_b_clifford_linear_3d_forward(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_linear_3d_forward, warmup_rounds=0, rounds=5, args=(512,))

def test_b_clifford_g3_conv_2d_forward(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_g3_conv_2d_forward, warmup_rounds=0, rounds=5, args=(512,))

def test_b_clifford_g3_conv_trans_2d_forward(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_g3_conv_trans_2d_forward, warmup_rounds=0, rounds=5, args=(512,))

def test_b_clifford_g3_linear_vsilu(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_g3_linear_vsilu, warmup_rounds=0, rounds=5, args=(512,))

def test_b_clifford_g3_sum_vsilu(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_g3_sum_vsilu, warmup_rounds=0, rounds=5, args=(512,))

def test_b_clifford_g3_mean_vsilu(benchmark):
    # benchmark something
    result = benchmark.pedantic(test_benchmark_clifford_g3_mean_vsilu, warmup_rounds=0, rounds=5, args=(512,))

# def test_b_clifford_conv_2d_forward(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_conv_2d_forward, warmup_rounds=0, rounds=5)

# def test_b_clifford_conv_3d_forward(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_conv_3d_forward, warmup_rounds=0, rounds=5)

# def test_b_clifford_linear_1d_forward(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_linear_1d_forward, warmup_rounds=0, rounds=5)  # batch_size=512


# def test_b_clifford_linear_2d_forward(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_linear_2d_forward, warmup_rounds=0, rounds=5)  # batch_size=512

# def test_b_clifford_linear_3d_forward(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_linear_3d_forward, warmup_rounds=0, rounds=5)  # batch_size=512


# def test_b_clifford_g3_conv_2d_forward(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_g3_conv_2d_forward, warmup_rounds=0, rounds=5)  # batch_size=512


# def test_b_clifford_g3_conv_trans_2d_forward(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_g3_conv_trans_2d_forward, warmup_rounds=0, rounds=5)  # batch_size=512

# def test_b_clifford_g3_linear_vsilu(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_g3_linear_vsilu, warmup_rounds=0, rounds=5)  # batch_size=512

# def test_b_clifford_g3_sum_vsilu(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_g3_sum_vsilu, warmup_rounds=0, rounds=5)  # batch_size=512

# def test_b_clifford_g3_mean_vsilu(benchmark):
#     # benchmark something
#     result = benchmark.pedantic(test_benchmark_clifford_g3_mean_vsilu, warmup_rounds=0, rounds=5)  # batch_size=512

