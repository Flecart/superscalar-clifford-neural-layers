import yaml
import argparse
import torch  # noqa: F401
from performance_plot import generate_full_report, generate_single_report
from config import FUNCTIONS_VERSION
from datatypes import Config, ResultsType
from benchmark import benchmark_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmarking script for Clifford Layers.")
    parser.add_argument("--debug", action="store_true", help="debug mode")
    parser.add_argument(
        "--functions", nargs="+", default=FUNCTIONS_VERSION.keys(), help="List of functions to benchmark."
    )
    parser.add_argument("--config", type=str, default="benchmark/config.yaml", help="config file for the run")
    parser.add_argument(
        "--plot",
        nargs="?",
        const=True,
        default=False,
        help="Generate a performance plot after benchmarking. If a path is provided, store the path.",
    )
    parser.add_argument(
        "--save",
        nargs="?",
        default=None,
        type=str,
        help="Save the performance plot to the specified path.",
    )
    parser.add_argument("--performance", action="store_true", help="Performance plot")
    parser.add_argument("--runtime", action="store_true", help="Performance plot")
    args = parser.parse_args()

    with open(args.config) as file:
        config_data = yaml.safe_load(file)
    config = Config(**config_data)

    if args.debug:
        config.debug = args.debug

    if isinstance(args.functions, list):
        to_del = []
        for value in config.n.keys():
            if not any([f in value for f in args.functions]):
                to_del.append(value)
        for val in to_del:
            del config.n[val]

    if args.performance:
        config.result_type = ResultsType.PERFORMANCE

    if args.runtime:
        config.result_type = ResultsType.RUNTIME

    results = benchmark_config(config).to_median_result()

    if config.result_type == ResultsType.PERFORMANCE:
        results = results.from_performance_to_runtime()

    print("Results:")
    for fun, res in results.to_speedup().items():
        print(fun, end=" :\n")
        for version, val in res.items():
            print(f"- {version} : ", end="")
            print(" " * max((30 - len(f"- {version} : "), 0)), end="")
            print(", ".join([f"{n}: {v:.2f}x" for n, v in zip(config.n[fun], val)]))

    if not args.plot:
        if args.save:
            generate_single_report(results, args.save)
        else:
            generate_full_report(results)
