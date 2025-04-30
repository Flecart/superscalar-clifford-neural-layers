#ifndef UTILS_H
#define UTILS_H

#include <torch/torch.h>

template <typename Tensor>
void enforce_cpu_and_contiguous_single(Tensor&& tensor) {
    TORCH_CHECK(!tensor.is_cuda(), "Tensor must be on CPU, but tensor with shape ", tensor.sizes(),
                " is on CUDA.");
    // Make the tensor contiguous if necessary
    tensor = tensor.contiguous();
}

// Variadic template to apply the checks to multiple tensors
template <typename... Tensors>
void enforce_cpu_and_contiguous(Tensors&&... tensors) {
    (enforce_cpu_and_contiguous_single(std::forward<Tensors>(tensors)), ...);
}

#endif  // UTILS_H
