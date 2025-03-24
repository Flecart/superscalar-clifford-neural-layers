cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(clifford_linear_module LANGUAGES CXX)

# Find Python and pybind11
find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Disable CUDA
set(USE_CUDA OFF CACHE BOOL "Use CUDA")
set(TORCH_CUDA_ARCH_LIST "" CACHE STRING "CUDA architectures")

# Set Torch_DIR to point to our Poetry environment's libtorch
set(Torch_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/lib/python3.11/site-packages/torch/share/cmake/Torch")

# Find PyTorch
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS} -g")

# Create the pybind11 module
# pybind11_add_module(clifford_linear clifford-linear.cpp)

# # Link against PyTorch
# target_link_libraries(clifford_linear PRIVATE "${TORCH_LIBRARIES}")

# # Set C++ standard
# set_property(TARGET clifford_linear PROPERTY CXX_STANDARD 17)

# # Include directories
# target_include_directories(clifford_linear PRIVATE
#     ${TORCH_INCLUDE_DIRS}
#     ${pybind11_INCLUDE_DIRS}
# )

# # The following code block is suggested to be used on Windows
# if (MSVC)
#   file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
#   add_custom_command(TARGET clifford_linear
#                      POST_BUILD
#                      COMMAND ${CMAKE_COMMAND} -E copy_if_different
#                      ${TORCH_DLLS}
#                      $<TARGET_FILE_DIR:clifford_linear>)
# endif (MSVC)

# # Set output directory to be in the Python package directory
# set_target_properties(clifford_linear PROPERTIES
#     LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../tests"
#     RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../tests"
# )

# Note: below: somehow doesn't work with pybind, but if you remove this
# then you can run torch on c++, which is quite fast and okey :D
# Add executable target (just to test linkage)
add_executable(clifford_linear_exec clifford-linear.cpp)
target_link_libraries(clifford_linear_exec PRIVATE "${TORCH_LIBRARIES}")
set_property(TARGET clifford_linear_exec PROPERTY CXX_STANDARD 17)
target_include_directories(clifford_linear_exec PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${pybind11_INCLUDE_DIRS}
)

