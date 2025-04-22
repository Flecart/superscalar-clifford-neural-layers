import os
import setuptools
from torch.utils.cpp_extension import BuildExtension, CppExtension

cpp_source_path = os.path.join('src', 'backend', 'src', 'cliffordkernels.cpp')

if not os.path.exists(cpp_source_path):
    raise FileNotFoundError(f"C++ source file not found at: {cpp_source_path}")

setuptools.setup(
    ext_modules=[
        CppExtension(
            name='cliffordlayers._backend._cliffordkernels',
            sources=[cpp_source_path],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)

# Recompile the extension
# os.system('python setup.py build_ext --inplace')
