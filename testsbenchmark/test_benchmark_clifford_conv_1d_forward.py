import torch
from cliffordlayers.nn.modules.cliffordconv import (
    CliffordConv1d,
)


def test_benchmark_clifford_conv_1d_forward():
    in_channels = 8
    out_channels = 16
    sequence_lenght = 256
    batch_size = 256
    number_of_iterations = 10
    clifford_conv = CliffordConv1d(g=[-1], in_channels=in_channels, out_channels=out_channels, kernel_size=3)
    for _ in range(number_of_iterations):
        x = torch.randn(batch_size, in_channels, sequence_lenght, 2)
        _ = clifford_conv(x)
