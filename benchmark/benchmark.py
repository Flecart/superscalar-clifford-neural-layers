import time
from typing import List

import torch  # noqa: F401

from config import FUNCTIONS_VERSION
from datatypes import Config, ResultsFull

from cliffordlayers._backend._perf._benchmark import (
    benchmark_function,
)



def benchmark_version(config: Config, name: str, version: str) :
    res = []
    for n in config.n[name]:
        start = time.time()
        res.append(benchmark_function(name, version, n, config.runs))
        if config.debug:
            end = time.time()
            print(name, "(" + version + ")", "was executed in", end - start, "s", "with n =", n)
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
            name: {
                version: [item.cycles for item in objs]
                for version, objs in dict_versions.items()
            }
            for name, dict_versions in results.items()
        },
        flops={
            name: {
                version: [item.flop for item in objs]
                for version, objs in dict_versions.items()
            }
            for name, dict_versions in results.items()
        },
        bytes={
            name: {
                version: [item.bytes for item in objs]
                for version, objs in dict_versions.items()
            }
            for name, dict_versions in results.items()
        }
    )
