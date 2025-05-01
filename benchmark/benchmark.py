import json
import yaml
import time
import argparse
from typing import List

import torch  # noqa: F401

from performance_plot import generate_full_report, generate_report
from config import FUNCTION_TO_BENCHMARK, FUNCTION_TO_FLOPS
from datatypes import Config, Results, ResultsFull,ResultsType


def benchmark_function(config: Config, fun, name) -> List[List[float]]:
    start = time.time()
    res = []
    for n in config.n[name]:
        res.append(fun(config.runs, config.burn_in_steps, n))
    if config.debug:
        end = time.time()
        print(name, " was executed in : ", end - start, "s")
    return res


def benchmarks(config: Config) -> ResultsFull:
    performance = ResultsFull(
        config=config,
        results={},
    )
    performance.results = {}
    for name, func in FUNCTION_TO_BENCHMARK.items():
        if name in config.n:
            performance.results[name] = benchmark_function(config, func, name)

    return performance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmarking script for Clifford Layers.")
    parser.add_argument("--debug", action="store_true", help="debug mode")
    parser.add_argument(
        "--functions", nargs="+", default=FUNCTION_TO_BENCHMARK.keys(),
        help="List of functions to benchmark."
    )
    parser.add_argument(
        "--config", type=str,  default = "benchmark/config.yaml",
        help="config file for the run"
    )
    parser.add_argument(
        "--plot", nargs="?", const=True, default=False,
        help="Generate a performance plot after benchmarking. If a path is provided, store the path."
    )
    parser.add_argument(
        "--performance", action="store_true",
        help="Performance plot"
    )
    parser.add_argument(
        "--runtime", action="store_true",
        help="Performance plot"
    )
    args = parser.parse_args()

    with open(args.config, "r") as file:
        config_data = yaml.safe_load(file)
    config = Config(**config_data)

    if args.debug:
        config.debug = args.debug

    if type(args.functions) == list[str]:
        for value in config.n.keys():
            if not any([value in f for f in args.function]):
                del config.n[value]
    if args.performance:
        config.result_type = ResultsType.PERFORMANCE

    if args.runtime:
        config.result_type = ResultsType.RUNTIME

    results= benchmarks(config).to_median_result()

    if config.result_type == ResultsType.PERFORMANCE:
        results = results.from_performance_to_runtime()


    if not args.plot:
        print(json.dumps(results.model_dump(), indent=2))
    else:
        generate_full_report(
            results
            #,(None if args.plot == True else args.plot )
        )
