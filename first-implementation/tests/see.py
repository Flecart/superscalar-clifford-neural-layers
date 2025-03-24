try:
    from clifford_linear import CliffordLinear
except ImportError as e:
    print(e)
    print("Please build the extension first in the cpp-source directory using: bash build.sh")
    import sys
    sys.exit(1)
import torch

def main():
    # Create a proper tensor
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    print("Input tensor info:")
    print("- Shape:", x.shape)
    print("- Type:", x.dtype)
    print("- Device:", x.device)
    print("- Is contiguous:", x.is_contiguous())
    print("- Tensor data:", x)

    layer = CliffordLinear(3, 4, [-1], True)
    # try:
    #     x = x.unsqueeze(0)  # Ensure x is 2D: [1, 3]
    #     output = layer.forward([1,2,3], 1)
    #     print("\nOutput tensor info:")
    #     print("- Output:", output)
    # except Exception as e:
    #     print("\nError during forward pass:", str(e))
    #     raise

if __name__ == "__main__":
    main()