import platform
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension
from pathlib import Path

# debug_compile_args = ["-g", "-O0", "-fno-omit-frame-pointer"]
# debug_link_args = ["-fsanitize=address"]
compile_args = ["-O3", "-march=native", "-ffast-math", "-fno-tree-vectorize", "-mfma"]
benchmark_compile_args = []
if platform.system() == "Darwin" and platform.machine() == "arm64":
    benchmark_compile_args = ["-DPMU"]  # Enable PMU (only on mac M architecture)

if platform.system() == "Linux":
    compiler = setuptools.distutils.ccompiler.new_compiler()
    if compiler.compiler_type == "unix":
        compiler = compiler.compiler[0]
        if "clang" in compiler:
            compile_args += ["-fno-slp-vectorize"]
else:
    compile_args = ["-O3", "-march=native", "-ffast-math", "-fno-tree-vectorize", ""]

if platform.system() == "Linux":
    compiler = setuptools.distutils.ccompiler.new_compiler()
    if compiler.compiler_type == "unix":
        compiler = compiler.compiler[0]
        if "clang" in compiler:
            compile_args += ["-fno-slp-vectorize"]
    # add avx512 flags
    # compile_args += ["-mavx512f", "-mavx512vl", "-mavx512dq", "-mavx512bw", "-mavx512cd"]

# if platform.uname().node == "nixos-gio":.
if platform.system() == "Linux":
    benchmark_compile_args.append("-DCOUNT_FLOPS")

base_dir = Path("src", "cliffordlayers-backend", "src")
include_dir = [str(Path("src", "cliffordlayers-backend", "include").resolve())]

ext_module = []

for binding in (base_dir / "bindings").iterdir():
    if (base_dir / "core" / binding.name).exists():
        core = [str(base_dir / "core" / binding.name)]
    else:
        core = list(str(file) for file in (base_dir / "core" / binding.stem).iterdir())

    if binding.stem in ("cliffordlinear", "cliffordconv", "cliffordg3conv"):
        core.append(str(base_dir / "core" / "cliffordkernels.cpp"))

    ext_module.append(
        CppExtension(
            name="cliffordlayers._backend._" + binding.stem,
            sources=[str(binding)] + core,
            include_dirs=include_dir,
            extra_compile_args=compile_args,
        )
    )

all_core = list(
    str(file) for core_sub in (base_dir / "core").iterdir() if core_sub.is_dir() for file in core_sub.iterdir()
)
all_core += list(str(core_sub) for core_sub in (base_dir / "core").iterdir() if core_sub.is_file())
perf_file = list(str(file) for file in (base_dir / "perf").iterdir())
ext_module.append(
    CppExtension(
        name="cliffordlayers._backend._perf._benchmark",
        sources=perf_file + all_core,
        include_dirs=include_dir,
        extra_compile_args=compile_args + benchmark_compile_args,
    )
)

setuptools.setup(
    ext_modules=ext_module[::-1],
    cmdclass={"build_ext": BuildExtension},
)
