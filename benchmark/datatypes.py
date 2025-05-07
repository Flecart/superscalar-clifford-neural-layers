from typing import List
from enum import Enum
from pydantic import BaseModel
from statistics import median, mean

# from config import FUNCTION_TO_FLOPS


class ResultsType(str, Enum):
    PERFORMANCE = "Performance"
    RUNTIME = "Runtime"

class Config(BaseModel):
    n: dict[str, list[int]]
    burn_in_steps: int
    runs: int
    result_type: ResultsType = ResultsType.RUNTIME
    debug: bool = False


class Results(BaseModel):
    config: Config
    results: dict[str, dict[str, List[float]]]
    results_type: ResultsType

    def to_speedup(self):
        output = {}
        for fun,others in self.results.items():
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
    results: dict[str, dict[str, List[List[float]]]]

    def _aggregate_to_result(self, aggregate_fun) -> Results:
        results = {}
        for name, versions in self.results.items():
            results[name] = {}
            for version_name, values in versions.items():
                results[name][version_name] = [aggregate_fun(val) for val in values]

        return Results(config=self.config, results=results, results_type=ResultsType.RUNTIME)

    def to_mean_result(self) -> Results:
        return self._aggregate_to_result(mean)

    def to_median_result(self) -> Results:
        return self._aggregate_to_result(median)
