import os
import platform
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension, include_paths
import pathlib
from pathlib import Path


base_dir = Path( "src", "cliffordlayers-backend", "src")
include_dir =[ str(Path("src", "cliffordlayers-backend", "include").resolve())]

ext_module = []

for binding in (base_dir/"bindings").iterdir():
    if (base_dir/"core"/binding.name).exists():
        core = [str(base_dir/"core"/binding.name)]
    else:
        core = list([
            str(file)
            for file in (base_dir/"core"/binding.stem).iterdir()
        ])
    ext_module.append(
        CppExtension(
            name="cliffordlayers._backend._"+binding.stem,
            sources=[str(binding)]+core,
            include_dirs=include_dir,
        )
    )


all_core = list([ str(file)
    for core_sub in (base_dir/"core").iterdir()
    if core_sub.is_dir()
    for file in core_sub.iterdir()
])
perf_file = list([str(file) for file in(base_dir / "perf").iterdir()])
ext_module.append(
    CppExtension(
        name="cliffordlayers._backend._perf._benchmark",
        sources=perf_file+all_core,
        include_dirs=include_dir,
    )
)

debug_compile_args = ["-g", "-O0", "-fsanitize=address", "-fno-omit-frame-pointer"]
debug_link_args = ["-fsanitize=address"]

setuptools.setup(
    ext_modules=ext_module ,
    cmdclass={"build_ext": BuildExtension},
)
