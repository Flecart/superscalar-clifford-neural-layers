from setuptools import setup, Extension
import pybind11
import sys
import setuptools

__version__ = "0.0.1"

# Create the extension module
ext_modules = [
    Extension(
        "animal_module",
        ["src/animal.cpp"],
        include_dirs=[pybind11.get_include()],
        language='c++',
        extra_compile_args=['-std=c++11'],
    ),
]

setup(
    name="animal_module",
    version=__version__,
    author="Your Name",
    author_email="your.email@example.com",
    description="A simple example of Python bindings for C++",
    long_description="",
    ext_modules=ext_modules,
    python_requires=">=3.6",
    setup_requires=["pybind11>=2.5.0"],
    install_requires=["pybind11>=2.5.0"],
    zip_safe=False,
) 