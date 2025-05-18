import time
from typing import List

import torch  # noqa: F401

from config import FUNCTIONS_VERSION
from datatypes import Config, ResultsFull

from cliffordlayers._backend._perf._benchmark import (
    benchmark_function,
)

def benchmark_version_papi(config: Config, name: str, version: str) -> List[List[float]]:
    from pypapi import papi_low as papi
    from pypapi import events
    res = []
    for n in config.n[name]:
        start = time.time()
        papi.library_init()
        evs = papi.create_eventset()
        papi.add_event(evs, events.PAPI_FP_OPS)
        papi.start(evs)
        res.append(benchmark_function(name, version, n, config.runs))
        result = papi.stop(evs)
        if config.debug:
            end = time.time()
            print(name, "(" + version + ")", "was executed in", end - start, "s", "with n =", n)
        print(result)
        papi.cleanup_eventset(evs)
        papi.destroy_eventset(evs)
    return res

def benchmark_version_classic(config: Config, name: str, version: str) -> List[List[float]]:
    res = []
    for n in config.n[name]:
        start = time.time()
        res.append(benchmark_function(name, version, n, config.runs))
        if config.debug:
            end = time.time()
            print(name, "(" + version + ")", "was executed in", end - start, "s", "with n =", n)
    return res

def benchmark_version(config: Config, name: str, version: str) -> List[List[float]]:
    try:
        import pypapi
        return benchmark_version_papi(config,name,version)
    except Exception as e:
        print(e)
        return benchmark_version_classic(config,name,version)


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
