import torch
from cliffordlayers.nn.modules.gcan import (
    CliffordG3ConvTranspose2d,
    CliffordG3GroupNorm,
    CliffordG3Conv2d,
    CliffordG3LinearVSiLU,
    CliffordG3MeanVSiLU,
    CliffordG3SumVSiLU,
    PGAConjugateLinear,
    MultiVectorAct,
)
from cliffordlayers.cliffordalgebra import CliffordAlgebra


def test_g3convtranspose2d():
    g3convtranspose2d = CliffordG3ConvTranspose2d(8, 8, bias=True, stride=2, padding=2)
    x = torch.randn(4, 8, 32, 32, 3)
    output_clifford_g3_conv_trans_true = g3convtranspose2d(x)
    output_clifford_g3_conv_trans = g3convtranspose2d.forward_backend(x)

    assert output_clifford_g3_conv_trans_true.shape == (4, 8, 59, 59, 3)
    assert output_clifford_g3_conv_trans.shape == output_clifford_g3_conv_trans_true.shape
    torch.testing.assert_close(output_clifford_g3_conv_trans_true, output_clifford_g3_conv_trans)


def test_g3groupnorm():
    g3groupnorm = CliffordG3GroupNorm(8, 8, 3)
    x = torch.randn(4, 8, 3)
    y = g3groupnorm(x)
    assert y.shape == (4, 8, 3)


def test_g3vector_activations():
    g3vectorlinear = CliffordG3LinearVSiLU(8)
    g3vectorsum = CliffordG3SumVSiLU()
    g3vectormean = CliffordG3MeanVSiLU()
    x = torch.randn(4, 8, 32, 32, 3)

    y = g3vectorlinear(x)
    conv = g3vectorlinear.conv
    y_true = x * torch.sigmoid(conv(x))
    assert torch.allclose(y, y_true, atol=1e-6)

    y = g3vectorsum(x)
    y_true = torch.sigmoid(x.sum(-1, keepdim=True)) * x
    assert torch.allclose(y, y_true, atol=1e-6)

    y = g3vectormean(x)
    y_true = torch.sigmoid(x.mean(-1, keepdim=True)) * x
    assert torch.allclose(y, y_true, atol=1e-6)


def test_g3vector_act():
    g3vectorlinear = CliffordG3LinearVSiLU(8)
    g3vectorsum = CliffordG3SumVSiLU()
    g3vectormean = CliffordG3MeanVSiLU()
    x = torch.randn(4, 8, 32, 32, 3)

    y_lin_true = g3vectorlinear(x)
    y_lin = g3vectorlinear.forward_backend(x)
    assert y_lin_true.shape == (4, 8, 32, 32, 3)
    torch.testing.assert_close(y_lin_true, y_lin)

    y_sum_true = g3vectorsum(x)
    y_sum = g3vectorsum.forward_backend(x)
    assert y_sum_true.shape == (4, 8, 32, 32, 3)
    torch.testing.assert_close(y_sum_true, y_sum)

    y_mean_true = g3vectormean(x)
    y_mean = g3vectormean.forward_backend(x)
    assert y_mean_true.shape == (4, 8, 32, 32, 3)
    torch.testing.assert_close(y_mean_true, y_mean)


def test_g3conv2d():
    conv = CliffordG3Conv2d(
        in_channels=8,
        out_channels=16,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        groups=2,
        bias=True,
    )

    x = torch.randn(4, 8, 32, 32, 3)
    output_clifford_g3_conv_true = conv(x)
    output_clifford_g3_conv = conv.forward_backend(x)

    assert output_clifford_g3_conv_true.shape == output_clifford_g3_conv.shape == (4, 16, 32, 32, 3)
    torch.testing.assert_close(output_clifford_g3_conv, output_clifford_g3_conv_true)


def test_pga_conjugate_linear():
    in_features = 8
    out_features = 16
    algebra = CliffordAlgebra([0, 1, 1, 1])

    linear = PGAConjugateLinear(
        algebra=algebra,
        in_features=in_features,
        out_features=out_features,
        input_blades=(1, 2, 3),  # (11, 12, 13) for points.
    )

    vector = torch.randn(4, in_features, 3)
    output = linear(vector)
    assert output.shape == (4, out_features, 3)


def test_multivectoract():
    algebra = CliffordAlgebra([0, 1, 1, 1])
    input = torch.randn(4, 3, 3)
    act = MultiVectorAct(channels=3, algebra=algebra, input_blades=(1, 2, 3))
    output = act(input)
    assert output.shape == (4, 3, 3)


if __name__ == "__main__":
    test_pga_conjugate_linear()
    test_multivectoract()
    test_g3conv2d()
    test_g3vector_act()
    test_g3groupnorm()
    test_g3convtranspose2d()
