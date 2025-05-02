from cliffordlayers._backend._perf._benchmark import (
    benchmark_function,
    list_functions,
    list_function_versions
)

FUNCTIONS_VERSION = {
    fun:[
        ver
        for ver in list_function_versions(fun)
    ]
    for fun in list_functions()
}
