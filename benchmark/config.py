from cliffordlayers._backend._perf._benchmark import list_functions, list_function_versions
from pathlib import Path

FUNCTIONS_VERSION = {fun: [ver for ver in list_function_versions(fun)] for fun in list_functions()}
FILE_FLOPS = Path("benchmark", "results", "flops_analysis.json")
