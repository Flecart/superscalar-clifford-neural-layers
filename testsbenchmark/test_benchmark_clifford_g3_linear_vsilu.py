import torch
from cliffordlayers.nn.modules.gcan import CliffordG3LinearVSiLU


def test_benchmark_clifford_g3_linear_vsilu(batch_size=256):
    in_channels = 8
    batch_size = batch_size
    sequence_length = 32
    number_of_iterations = 10
    g3vectorlinear = CliffordG3LinearVSiLU(8)
    for _ in range(number_of_iterations):
        x = torch.randn(batch_size, in_channels, sequence_length, sequence_length, 3)
        _ = g3vectorlinear(x)
