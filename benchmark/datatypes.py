from typing import List
from enum import Enum
from pydantic import BaseModel
from statistics import median, mean

class Config(BaseModel):
    n: dict[str, list[int]]
    burn_in_steps: int
    runs: int
    debug: bool = False


class Results(BaseModel):
    config: Config
    cycles: dict[str, dict[str, List[float]]]
    flops: dict[str, dict[str, List[float]]]
    bytes: dict[str, dict[str, List[float]]]

    def to_speedup(self):
        output = {}
        for fun,others in self.cycles.items():
            if 'baseline' not in others:
                continue
            cycle_baseline = others['baseline']
            output[fun] = {}
            for version,values in others.items():
                output[fun][version] = [
                   i/j for i,j in zip(cycle_baseline,values)
                ]
        return output


class ResultsFull(BaseModel):
    config: Config
    cycles: dict[str, dict[str, List[List[float]]]]
    flops: dict[str, dict[str, List[List[float]]]]
    bytes: dict[str, dict[str, List[float]]]

    def _aggregate_to_result(self, aggregate_fun) -> Results:
        results = {}
        flops = {}
        for name, versions in self.cycles.items():
            results[name] = {}
            flops[name] = {}
            for version_name, values in versions.items():
                results[name][version_name] = [
                    aggregate_fun(val) for val in values
                ]
                flops[name][version_name] = [
                    aggregate_fun(val) for val in self.flops[name][version_name]
                ]

        return Results(config=self.config,
            cycles=results, results_type=ResultsType.RUNTIME,
            flops=flops,bytes=self.bytes)

    def to_mean_result(self) -> Results:
        return self._aggregate_to_result(mean)

    def to_median_result(self) -> Results:
        return self._aggregate_to_result(median)
