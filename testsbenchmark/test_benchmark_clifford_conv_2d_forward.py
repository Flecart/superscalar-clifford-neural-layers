import torch
from cliffordlayers.nn.modules.cliffordconv import (
    CliffordConv2d,
)


def test_benchmark_clifford_conv_2d_forward(batch_size=256):
    in_channels = 16
    out_channels = 16
    sequence_lenght = 20
    batch_size = batch_size
    number_of_iterations = 10
    clifford_conv = CliffordConv2d(g=[-1, -1], in_channels=in_channels, out_channels=out_channels, kernel_size=16)
    for _ in range(number_of_iterations):
        x = torch.randn(batch_size, in_channels, sequence_lenght, sequence_lenght, 4)
        _ = clifford_conv(x)
