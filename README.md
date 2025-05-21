# Clifford Layers

This is a CPU optimized version of [cliffordlayers](https://github.com/microsoft/cliffordlayers).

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
