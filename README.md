# Clifford Layers

This is a CPU optimized version of [cliffordlayers](https://github.com/microsoft/cliffordlayers).

## Structure of the project

As previously mentioned, we kept the structure of the repository as close as possible to the original project. By doing so, we maintained compatibility with both the tests and the library interface, allowing it to be used as a drop-in replacement for the original.

We modified the `setup.py` file, the C code with the Python bindings, and created a new directory `src/cliffordlayers-backend/`, where the C source files are placed. When compiled, these files produce a shared library located in `src/cliffordlayers/_backend`, which is imported by the original code in the repository.

More precisely, the directory `src/cliffordlayers-backend/src` contains:

- **core**: where all versions of the implemented functions are placed.
- **bindings**: contains the bindings between PyTorch and the C implementations.
- **perf**: contains code for benchmarking and profiling the functions.

In addition to these changes, a new directory `benchmarking` has been added. It contains the scripts used to evaluate the different versions of the functions and to generate benchmarking reports and plots.


## Installation (Development Mode)

```bash
conda create -n cliffordlayers python=3.10
conda activate cliffordlayers
pip install -e .[dev] # run with -e flag (editable mode)!
pre-commit install # configure pre-commit hooks
```

To recompile the backend:

```bash
python setup.py build_ext --inplace
```

## Run Tests
```bash
pytest
```

## Run Benchmark
```bash
python benchmark/main.py --plot --debug
```

If you want to benchmark a single function you can run something like:
```bash
python benchmark/main.py --plot --debug --functions clifford_conv_2d_forward
```
