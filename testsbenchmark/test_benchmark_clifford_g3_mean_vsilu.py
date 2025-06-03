import torch
from cliffordlayers.nn.modules.gcan import CliffordG3MeanVSiLU


def test_benchmark_clifford_g3_mean_vsilu(batch_size=256):
    in_channels = 8
    batch_size = batch_size
    sequence_length = 32
    number_of_iterations = 10
    g3meansum = CliffordG3MeanVSiLU()
    for _ in range(number_of_iterations):
        x = torch.randn(batch_size, in_channels, sequence_length, sequence_length, 3)
        _ = g3meansum(x)
