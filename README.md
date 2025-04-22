
# Clifford Layers
This is a CPU optimized version of [cliffordlayers](https://github.com/microsoft/cliffordlayers).

## Installation (Development Mode)
```bash
conda create -n cliffordlayers python=3.10
conda activate cliffordlayers
pip install -e .[dev]
```
Make sure to compile with `-e` flag if not you won't be able to edit and test it!


## Run Tests
```bash
pytest
```
