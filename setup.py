import os
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension

cliffordkernels_backend_path = os.path.join(
    'src', 'cliffordlayers-backend', 'cliffordkernels.cpp')

if not os.path.exists(cliffordkernels_backend_path):
    raise FileNotFoundError(
        f"C++ source file not found at: {cliffordkernels_backend_path}")

setuptools.setup(
    ext_modules=[
        CppExtension(
            name='cliffordlayers._backend._cliffordkernels',
            sources=[cliffordkernels_backend_path],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
