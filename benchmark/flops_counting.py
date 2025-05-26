import json
from enum import Enum
from datatypes import Results
from pydantic import BaseModel
from typing import Optional
from config import FILE_FLOPS


class AnalysisType(str, Enum):
    LINEAR = "linear"
    QUADRATIC_LINEAR = "quadratic_linear"


class AnalysisResult(BaseModel):
    function: str
    version: str
    type: AnalysisType
    coefficients: tuple[float, float]


class FlopReader:
    def __init__(self):
        self.data = self._load_data()

    def _load_data(self):
        with open(FILE_FLOPS) as f:
            return [AnalysisResult(**entry) for entry in json.load(f)]

    def check_flops(self, function, version):
        for entry in self.data:
            if entry.function == function and entry.version == version:
                return True
        return False

    def get_flops(self, function, version, n):
        for entry in self.data:
            if entry.function == function and entry.version == version:
                if entry.type == AnalysisType.LINEAR:
                    a, b = entry.coefficients
                    return a * n + b
                elif entry.type == AnalysisType.QUADRATIC_LINEAR:
                    a, b = entry.coefficients
                    return a * (n**2) + b
        return None


def check_linear(points: list[float], n_list: list[int]):
    a = (points[0] - points[1]) / (n_list[0] - n_list[1])
    b = points[0] - a * n_list[0]
    if all([n * a + b == p for p, n in zip(points, n_list)]):
        return a, b
    else:
        return None, None


def check_quadratic_linear(points: list[float], n_list: list[int]):
    a = (points[0] - points[1]) / (n_list[0] ** 2 - n_list[1] ** 2)
    b = points[0] - a * (n_list[0] ** 2)
    if all([((n**2) * a + b - p) < p / 100 for p, n in zip(points, n_list)]):
        return a, b
    else:
        return None, None


def analyze(points: list[float], n_list: list[int]):
    for fun, type_name in [
        (check_linear, AnalysisType.LINEAR),
        (check_quadratic_linear, AnalysisType.QUADRATIC_LINEAR),
    ]:
        a, b = fun(points, n_list)
        if a is not None:
            return type_name, (a, b)
    return None, (None, None)


def flops_analyze_save(res: Results):
    results = []
    for fun, dict_obj in res.flops.items():
        for version, flops in dict_obj.items():
            print(version, flops)
            type_name, coefficients = analyze(flops, res.config.n[fun])
            if None not in coefficients:
                results.append(
                    AnalysisResult(function=fun, version=version, type=type_name, coefficients=coefficients).dict()
                )

    with open(FILE_FLOPS, "w") as f:
        json.dump(results, f, indent=4)
