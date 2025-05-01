from typing import List
from enum import Enum
from matplotlib.pyplot import switch_backend
from pydantic import BaseModel
from statistics import median,mean
from config import FUNCTION_TO_FLOPS

class Config(BaseModel):
    n: list[int]
    burn_in_steps: int
    runs: int
    functions: List[str]


class ResultsType(str, Enum):
    PERFORMANCE = "Performance"
    RUNTIME  = "Runtime"

class Results(BaseModel):
    config: Config
    results: dict[str, List[float]]
    results_type: ResultsType

    def check_integrity(self) -> bool:
        expected_length = len(self.config.n)
        for _, value in self.results.items():
            if not (value == expected_length):
                return False
        return True

    def from_performance_to_runtime(self) -> "Results":
        if self.results_type != ResultsType.RUNTIME:
            return self
        for name,value in FUNCTION_TO_FLOPS.items():
            for i,n in enumerate(self.config.n):
                    self.results[name][i]=  FUNCTION_TO_FLOPS[name](n)/self.results[name][i]

        self.results_type = ResultsType.PERFORMANCE
        return self



class ResultsFull(BaseModel):
    config: Config
    results: dict[str, List[List[float]]]

    def check_integrity(self) -> bool:
        expected_length = len(self.config.n)
        for name,value in self.results.items():
            if (len(value) == expected_length):
                for k in self.results[name]:
                    if len(k) == self.config.runs:
                        return False
            else:
                return False
        return True

    def _aggregate_to_result(self,aggregate_fun)-> Results:
        results = {}
        for name,values in self.results.items():
            results[name] = [aggregate_fun(val) for val in values ]

        return Results(
           config=self.config,
           results=results,
           results_type=ResultsType.RUNTIME
        )

    def to_mean_result(self)->Results:
        return self._aggregate_to_result(mean);

    def to_median_result(self)->Results:
        return self._aggregate_to_result(median);
