import time
import torch  # noqa: F401

from config import FUNCTIONS_VERSION
from datatypes import Config, ResultsFull
import subprocess

from cliffordlayers._backend._perf._benchmark import (
    benchmark_function,
)


def benchmark_version(config: Config, name: str, version: str):
    res = []

    if not config.perf:
        for n in config.n[name]:
            start = time.time()
            res.append(benchmark_function(name, version, n, config.runs))
            if config.debug:
                end = time.time()
                print(name, "(" + version + ")", "was executed in", end - start, "s", "with n =", n)
    else:
        # Use perf to benchmark the function
        # Does not give much useful info, but it works to get the gist of some data for your function.
        for n in config.n[name]:
            start = time.time()
            if subprocess.run(["uname"], capture_output=True).stdout.decode().strip() != "Linux":
                print("perf is only available on Linux")
                continue
            program_string = (
                "import torch; from cliffordlayers._backend._perf._benchmark import benchmark_function; benchmark_function('"
                + name
                + "', '"
                + version
                + "', "
                + str(n)
                + ", "
                + str(config.runs)
                + ")"
            )

            out = subprocess.run(
                ["perf", "stat", "--", "taskset", "-c", "0", "python3", "-c", program_string], capture_output=True
            )
            end = time.time()
            print(name, "(" + version + ")", "was executed in", end - start, "s", "with n =", n)
            print(out.stderr.decode())

    return res


def benchmark_config(config: Config) -> ResultsFull:
    results = {}
    for name in config.n.keys():
        results[name] = {}
        for version in FUNCTIONS_VERSION[name]:
            results[name][version] = benchmark_version(config, name, version)

    return ResultsFull(
        config=config,
        cycles={
            name: {version: [item.cycles for item in objs] for version, objs in dict_versions.items()}
            for name, dict_versions in results.items()
        },
        flops={
            name: {version: [item.flop for item in objs] for version, objs in dict_versions.items()}
            for name, dict_versions in results.items()
        },
        bytes={
            name: {version: [item.bytes for item in objs] for version, objs in dict_versions.items()}
            for name, dict_versions in results.items()
        },
    )
