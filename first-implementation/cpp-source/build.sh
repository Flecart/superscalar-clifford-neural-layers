#!/bin/bash
rm -rf build
mkdir -p build
cd build
cmake .. \
    -DUSE_CUDA=OFF \
    -DTORCH_CUDA_ARCH_LIST=""
cmake --build . --config Release