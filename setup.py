import os
import platform
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension

cliffordactivations_bindings_path = os.path.join(
    "src", "cliffordlayers-backend", "src", "bindings", "cliffordactivations.cpp"
)
cliffordacrivation_dir = os.path.join("src", "cliffordlayers-backend", "src", "core", "activations")
cliffordactivations_core_paths = [
    os.path.join(cliffordacrivation_dir, file) for file in os.listdir(cliffordacrivation_dir)
]
includes_path = os.path.abspath(os.path.join("src", "cliffordlayers-backend", "include"))


clifford_perf = os.path.join("src", "cliffordlayers-backend", "src", "perf", "benchmark.cpp")

debug_compile_args = ["-g", "-O0", "-fsanitize=address", "-fno-omit-frame-pointer"]
debug_link_args = ["-fsanitize=address"]

setuptools.setup(
    ext_modules=[
        CppExtension(
            name="cliffordlayers._backend._cliffordkernels",
            sources=[
                cliffordactivations_bindings_path,
            ]
            + cliffordactivations_core_paths,
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._perf._benchmark",
            sources=[clifford_perf] + cliffordactivations_core_paths,
            include_dirs=[includes_path],
            # extra_compile_args=debug_compile_args,
        ),
    ][::-1],
    cmdclass={"build_ext": BuildExtension},
)
