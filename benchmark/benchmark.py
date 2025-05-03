import json
import yaml
import time
import argparse
from typing import List

import torch  # noqa: F401

from config import FUNCTIONS_VERSION
from datatypes import Config, Results, ResultsFull, ResultsType

from cliffordlayers._backend._perf._benchmark import (
    benchmark_function,
)


def benchmark_version(config: Config, name: str, version: str) -> List[List[float]]:
    res = []
    for n in config.n[name]:
        start = time.time()
        res.append(benchmark_function(name, version, config.runs, n))
        if config.debug:
            end = time.time()
            print(name, ":", version, " was executed in : ", end - start, "s"," with n :", n)
    return res


def benchmark_config(config: Config) -> ResultsFull:
    performance = ResultsFull(
        config=config,
        results={},
    )
    performance.results = {}
    for name in config.n.keys():
        performance.results[name] = {}
        for version in FUNCTIONS_VERSION[name]:
            performance.results[name][version] = benchmark_version(config, name, version)

    return performance
