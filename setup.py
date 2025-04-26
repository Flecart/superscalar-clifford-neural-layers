import os
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension

cliffordkernels_backend_path = os.path.join(
    "src", "cliffordlayers-backend", "cliffordkernels.cpp"
)
cliffordlinear_backend_path = os.path.join(
    "src", "cliffordlayers-backend", "cliffordlinear.cpp"
)
cliffordactivations_backend_path = os.path.join(
    "src", "cliffordlayers-backend", "cliffordactivations.cpp"
)
cliffordnorms_backend_path = os.path.join(
    "src", "cliffordlayers-backend", "cliffordnorms.cpp"
)

debug_compile_args = ["-g", "-O0", "-fsanitize=address", "-fno-omit-frame-pointer"]
debug_link_args = ["-fsanitize=address"]

if not os.path.exists(cliffordkernels_backend_path):
    raise FileNotFoundError(
        f"C++ source file not found at: {cliffordkernels_backend_path}"
    )

setuptools.setup(
    ext_modules=[
        CppExtension(
            name="cliffordlayers._backend._cliffordkernels",
            sources=[cliffordkernels_backend_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordlinear",
            sources=[cliffordlinear_backend_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordactivations",
            sources=[cliffordactivations_backend_path],
        ),
        CppExtension(
            name="cliffordlayers._backend._cliffordnorms",
            sources=[cliffordnorms_backend_path],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
