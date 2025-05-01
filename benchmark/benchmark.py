import json
import time
import argparse
from typing import List

import torch  # noqa: F401

from performance_plot import generate_full_report, generate_report
from config import FUNCTION_TO_BENCHMARK, FUNCTION_TO_FLOPS, DEBUG
from datatypes import Config, Results,ResultsFull



def benchmark_function(config:Config, fun,name) -> List[List[float]]:
    start = time.time()
    res = []
    for n in config.n:
        res.append(fun(config.runs,config.burn_in_steps,n))
    if DEBUG:
        end = time.time()
        print(name," was executed in : ",end - start, "s")
    return res

def benchmarks(config: Config) -> ResultsFull:
    performance= ResultsFull(
        config=config,
        results={},
    )
    performance.results = {}
    for name, func in FUNCTION_TO_BENCHMARK.items():
        if name in config.functions:
            performance.results[name] = benchmark_function(
                config, func,name
            )

    return performance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmarking script for Clifford Layers.")
    parser.add_argument("--burn_in_steps", type=int, default=10, help="Number of burn-in steps.")
    parser.add_argument("--runs", type=int, default=100, help="Number of runs for benchmarking.")
    parser.add_argument("--n_min", type=int, default=10, help="Minimum value of N.")
    parser.add_argument("--n_max", type=int, default=100, help="Maximum value of N.")
    parser.add_argument("--n_step", type=int, default=10, help="Maximum value of N.")
    parser.add_argument("--debug", action="store_true", help="debug mode")
    parser.add_argument(
        "--functions", nargs="+", default=FUNCTION_TO_BENCHMARK.keys(), help="List of functions to benchmark."
    )
    parser.add_argument("--plot", action="store_true", help="Generate a performance plot after benchmarking.")
    args = parser.parse_args()
    if args.debug:
        DEBUG= True

    function_to_benchmark = set()
    for fun in FUNCTION_TO_BENCHMARK.keys():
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
    if not args.plot:
        print(json.dumps(benchmarks(config).model_dump(), indent=2))
    else:
        generate_full_report(
            benchmarks(config)
            .to_median_result()
            .from_performance_to_runtime()
        )
