import os
import platform
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension

# Bindings
cliffordkernels_bindings_path = os.path.join("src", "cliffordlayers-backend", "src", "bindings", "cliffordkernels.cpp")
cliffordlinear_bindings_path = os.path.join("src", "cliffordlayers-backend", "src", "bindings", "cliffordlinear.cpp")
cliffordactivations_bindings_path = os.path.join(
    "src", "cliffordlayers-backend", "src", "bindings", "cliffordactivations.cpp"
)
cliffordnorms_bindings_path = os.path.join("src", "cliffordlayers-backend", "src", "bindings", "cliffordnorms.cpp")
cliffordconv_bindings_path = os.path.join("src", "cliffordlayers-backend", "src", "bindings", "cliffordconv.cpp")

# Core
cliffordkernels_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordkernels.cpp")
cliffordlinear_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordlinear.cpp")
cliffordactivations_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordactivations.cpp")
cliffordnorms_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordnorms.cpp")
cliffordconv_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordconv.cpp")
linalg_utils_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "linalg_utils.cpp")


# Performance testing
cliffordlinear_perf_path = os.path.join("src", "cliffordlayers-backend", "src", "perf", "perf_cliffordlinear.cpp")
cliffordkernels_perf_path = os.path.join("src", "cliffordlayers-backend", "src", "perf", "perf_cliffordkernels.cpp")
cliffordactivations_pref_path = os.path.join(
    "src", "cliffordlayers-backend", "src", "perf", "perf_cliffordactivations.cpp"
)
cliffordnorms_pref_path = os.path.join("src", "cliffordlayers-backend", "src", "perf", "perf_cliffordnorms.cpp")

includes_path = os.path.abspath(os.path.join("src", "cliffordlayers-backend", "include"))

debug_compile_args = ["-g", "-O0", "-fsanitize=address", "-fno-omit-frame-pointer"]
debug_link_args = ["-fsanitize=address"]

# Enable PMU (only on mac M architecture)
benchmark_compile_args = None
if platform.system() == "Darwin" and platform.machine() == "arm64":
    benchmark_compile_args = ["-DPMU"]

setuptools.setup(
    ext_modules=[
        CppExtension(
            name="cliffordlayers._backend._cliffordkernels",
            sources=[cliffordkernels_bindings_path, cliffordkernels_core_path],
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordlinear",
            sources=[cliffordlinear_bindings_path, cliffordlinear_core_path],
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordactivations",
            sources=[cliffordactivations_bindings_path, cliffordactivations_core_path],
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordnorms",
            sources=[cliffordnorms_bindings_path, cliffordnorms_core_path, linalg_utils_path],
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._perf._cliffordlinear",
            sources=[cliffordlinear_perf_path, cliffordlinear_core_path],
            include_dirs=[includes_path],
            extra_compile_args=benchmark_compile_args,
        ),
        CppExtension(
            name="cliffordlayers._backend._perf._cliffordkernels",
            sources=[cliffordkernels_perf_path, cliffordkernels_core_path],
            include_dirs=[includes_path],
            extra_compile_args=benchmark_compile_args,
        ),
        CppExtension(
            name="cliffordlayers._backend._perf._cliffordactivations",
            sources=[cliffordactivations_pref_path, cliffordactivations_core_path],
            include_dirs=[includes_path],
            extra_compile_args=benchmark_compile_args,
        ),
        CppExtension(
            name="cliffordlayers._backend._perf._cliffordnorms",
            sources=[cliffordnorms_pref_path, cliffordnorms_core_path, linalg_utils_path],
            include_dirs=[includes_path],
            extra_compile_args=benchmark_compile_args,
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordconv",
            sources=[cliffordconv_bindings_path, cliffordconv_core_path],
            include_dirs=[includes_path],
        ),
    ][::-1],
    cmdclass={"build_ext": BuildExtension},
)
