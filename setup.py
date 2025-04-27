import os
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension

cliffordkernels_backend_path = os.path.join("src", "cliffordlayers-backend", "src", "bindings", "cliffordkernels.cpp")
cliffordlinear_backend_path = os.path.join("src", "cliffordlayers-backend", "src", "bindings", "cliffordlinear.cpp")
cliffordactivations_backend_path = os.path.join(
    "src", "cliffordlayers-backend", "src", "bindings", "cliffordactivations.cpp"
)
cliffordnorms_backend_path = os.path.join("src", "cliffordlayers-backend", "src", "bindings", "cliffordnorms.cpp")

cliffordkernels_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordkernels.cpp")
cliffordlinear_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordlinear.cpp")
cliffordactivations_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordactivations.cpp")
cliffordnorms_core_path = os.path.join("src", "cliffordlayers-backend", "src", "core", "cliffordnorms.cpp")

includes_path = os.path.join("src", "cliffordlayers-backend", "include")

debug_compile_args = ["-g", "-O0", "-fsanitize=address", "-fno-omit-frame-pointer"]
debug_link_args = ["-fsanitize=address"]

setuptools.setup(
    ext_modules=[
        CppExtension(
            name="cliffordlayers._backend._cliffordkernels",
            sources=[cliffordkernels_backend_path, cliffordkernels_core_path],
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordlinear",
            sources=[cliffordlinear_backend_path, cliffordlinear_core_path],
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordactivations",
            sources=[cliffordactivations_backend_path, cliffordactivations_core_path],
            include_dirs=[includes_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordnorms",
            sources=[cliffordnorms_backend_path, cliffordnorms_core_path],
            include_dirs=[includes_path],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
