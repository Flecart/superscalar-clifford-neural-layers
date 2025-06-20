import yaml
import os
import argparse
import torch  # noqa: F401
from performance_plot import (
    generate_speedup_report_all,
    generate_speedup_report_single,
    roofline_single_plot,
    max_speedup,
    generate_roofline_for_report,
    generate_single_report_with_both_graph,
)
from config import FUNCTIONS_VERSION
from datatypes import Config, Results
from benchmark import benchmark_config
from pathlib import Path
from flops_counting import flops_analyze_save

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmarking script for Clifford Layers.")
    parser.add_argument("--debug", action="store_true", help="debug mode")
    parser.add_argument(
        "--functions", nargs="+", default=FUNCTIONS_VERSION.keys(), help="List of functions to benchmark."
    )
    parser.add_argument("--config", type=str, default="benchmark/config.yaml", help="config file for the run")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate a performance plot after benchmarking.",
    )
    parser.add_argument(
        "--rplot",
        action="store_true",
        help="Generate a roofline model plot after benchmarking.",
    )
    parser.add_argument("--save-result", type=str, help="Save the results in the results/{username} subdirectory")
    parser.add_argument("--load-result", type=str, help="Load the results in the results/{username} subdirectory")
    parser.add_argument(
        "--analyze-flops",
        action="store_true",
        help="Write the file flops analyze, so can be use by other to plot the roofline.",
    )
    parser.add_argument(
        "--save",
        nargs="?",
        default=None,
        type=str,
        help="Save the performance plot to the specified path.",
    )

    parser.add_argument(
        "--mperf",
        action="store_true",
        help="Use the linux perf library to get the performance of the CPU and other info (substitutes original version)",
    )

    args = parser.parse_args()

    with open(args.config) as file:
        config_data = yaml.safe_load(file)
    config = Config(**config_data)

    if args.debug:
        config.debug = args.debug
    if args.mperf:
        config.perf = args.mperf

    if isinstance(args.functions, list):
        to_del = []
        for value in config.n.keys():
            if not any([f in value for f in args.functions]):
                to_del.append(value)
        for val in to_del:
            del config.n[val]

    results = None
    if args.load_result:
        load_path = Path(f"benchmark/results/{args.load_result}.json")
        if load_path.exists():
            results = Results.parse_file(load_path)
        else:
            raise FileNotFoundError(f"Results file not found at {load_path}")
    else:
        results = benchmark_config(config).to_median_result()

    if args.analyze_flops:
        flops_analyze_save(results)

    for fun, res in results.to_speedup().items():
        print(fun, end=" :\n")
        maxi = max(res.values())
        for version, val in res.items():
            if fun not in config.n:
                continue
            if val == maxi:
                print("\x1b[6;30;42m", end="")
            print(f"- {version} : ", end="")
            if val == maxi:
                print("\x1b[0m", end="")
            print(" " * max((30 - len(f"- {version} : "), 0)), end="")
            print(", ".join([f"{n}: {v:.2f}x" for n, v in zip(config.n[fun], val)]))

    if args.save_result:
        save_path = Path(f"benchmark/results/{os.getlogin()}/{args.save_result}.json")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            f.write(results.model_dump_json())
    if args.plot:
        if args.save:
            generate_speedup_report_single(results, args.save)
        else:
            # max_speedup(results)
            generate_roofline_for_report(results)

    if args.rplot:
        if args.save:
            # roofline_single_plot(results, args.save)
            generate_single_report_with_both_graph(results, args.save)
        else:
            roofline_single_plot(results)
