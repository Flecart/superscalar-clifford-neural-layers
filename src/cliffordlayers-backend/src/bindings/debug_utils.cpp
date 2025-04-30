#include <torch/extension.h>

void debug_tensor(torch::Tensor &x, const std::string &name = "x") {
    std::cout << "Tensor: " << name << std::endl;
    std::cout << "size: " << x.sizes() << std::endl;
    std::cout << "dtype: " << x.dtype() << std::endl;
    std::cout << "device: " << x.device() << std::endl;
    std::cout << "numel: " << x.numel() << std::endl;
    std::cout << "is contiguous: " << x.is_contiguous() << std::endl;
    std::cout << "is_cuda: " << x.is_cuda() << std::endl;
    std::cout << "is_mkldnn: " << x.is_mkldnn() << std::endl;
    std::cout << "is_sparse: " << x.is_sparse() << std::endl;
    std::cout << "is_quantized: " << x.is_quantized() << std::endl;
    std::cout << "is_pinned: " << x.is_pinned() << std::endl;
}
