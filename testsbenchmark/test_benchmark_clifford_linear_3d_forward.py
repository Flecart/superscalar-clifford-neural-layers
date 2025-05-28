import torch
from cliffordlayers.nn.modules.cliffordlinear import CliffordLinear


def test_benchmark_clifford_linear_2d_forward():
    in_dim = 256
    out_dim = 128
    batch_size = 256
    number_of_iterations = 10
    clifford_linear = CliffordLinear(g=[-1, -1, -1], in_channels=in_dim, out_channels=out_dim)
    for _ in range(number_of_iterations):
        x = torch.randn(batch_size, in_dim, 8)
        _ = clifford_linear(x)
