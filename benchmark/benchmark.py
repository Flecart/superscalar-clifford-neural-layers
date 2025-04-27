import os
import json
import random
import shutil
import argparse
from typing import List
from datetime import datetime

import torch
from tqdm import tqdm
from pydantic import BaseModel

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


class Config(BaseModel):
    n: list[int]
    burn_in_steps: int
    runs: int
    functions: List[str]


FUNCTIONS_TO_BENCHMARK = {
    "clifford_linear": _perf_cliffordlinear,
    "get_1d_clifford_kernel": _perf_get_1d_clifford_kernel,
    "get_2d_clifford_kernel": _perf_get_2d_clifford_kernel,
    "get_3d_clifford_kernel": _perf_get_3d_clifford_kernel,
    "clifford_g3_sum_vsilu": _perf_clifford_g3_sum_vsilu,
    "clifford_g3_mean_vsilu": _perf_clifford_g3_mean_vsilu,
    "clifford_g3_linear_vsilu": _perf_clifford_g3_linear_vsilu,
}


def benchmarks(config: Config):
    performance = {
        name: [func(config.runs, config.burn_in_steps, i) for i in config.n]
        for name, func in FUNCTIONS_TO_BENCHMARK.items()
        if name in config.functions
    }
    performance["config"] = config.model_dump()
    return performance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmarking script for Clifford Layers.")
    parser.add_argument("--burn_in_steps", type=int, default=10, help="Number of burn-in steps.")
    parser.add_argument("--runs", type=int, default=100, help="Number of runs for benchmarking.")
    parser.add_argument("--n_min", type=int, default=2, help="Minimum value of N.")
    parser.add_argument("--n_max", type=int, default=20, help="Maximum value of N.")
    parser.add_argument("--n_step", type=int, default=5, help="Maximum value of N.")
    parser.add_argument(
        "--functions", nargs="+", default=FUNCTIONS_TO_BENCHMARK.keys(), help="List of functions to benchmark."
    )
    args = parser.parse_args()

    function_to_benchmark = set()
    for fun in FUNCTIONS_TO_BENCHMARK.keys():
        for sub_fun in args.functions:
            if sub_fun in fun:
                function_to_benchmark.add(fun)
    function_to_benchmark = list(function_to_benchmark)

    config = Config(
        n=list(range(args.n_min, args.n_max, args.n_step)),
        burn_in_steps=args.burn_in_steps,
        runs=args.runs,
        functions=function_to_benchmark,
    )

    print(json.dumps(benchmarks(config), indent=4))
