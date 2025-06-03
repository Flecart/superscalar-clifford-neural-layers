import torch
from cliffordlayers.nn.modules.gcan import (
    CliffordG3ConvTranspose2d,
)


def test_benchmark_clifford_g3_conv_trans_2d_forward(batch_size=256):
    batch_size = batch_size
    in_channels = 8
    out_channels = 16
    sequence_length = 32
    number_of_iterations = 10
    g3convtranspose2d = CliffordG3ConvTranspose2d(in_channels, out_channels, bias=True, stride=2, padding=2)
    for _ in range(number_of_iterations):
        x = torch.randn(batch_size, in_channels, sequence_length, sequence_length, 3)
        _ = g3convtranspose2d(x)
