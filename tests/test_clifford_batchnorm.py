# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Optional

import torch

from cliffordlayers.nn.functional.batchnorm import (
    clifford_batch_norm,
    complex_batch_norm,
    whiten_data,
)
from cliffordlayers.nn.modules.batchnorm import (
    CliffordBatchNorm1d,
    CliffordBatchNorm2d,
    CliffordBatchNorm3d,
    ComplexBatchNorm1d,
)
from cliffordlayers.signature import CliffordSignature

from cliffordlayers._backend._cliffordnorms import _matmul


def test_backend_matmul_vs_torch_matmul():
    """
    Generate vectors of size:
    torch.Size([1, 32, 1, 1, 2, 2]) torch.Size([1, 32, 2, 8, 2, 1]) torch.Size([1, 32, 1, 1, 2])
    """
    weight = torch.randn(1, 32, 1, 1, 2, 2)
    x = torch.randn(4, 32, 2, 8, 2)
    bias = torch.randn(1, 32, 1, 1, 2)

    # Check that the output shape is correct
    out = _matmul(weight, x, bias)

    assert out.shape == (4, 32, 2, 8, 2)

    out_true = torch.matmul(weight, x.unsqueeze(-1)).squeeze(-1) + bias
    assert out.shape == out_true.shape
    torch.testing.assert_close(out, out_true)

    weight = torch.randn([1, 32, 1, 1, 2, 2])
    x = torch.randn([1, 32, 2, 8, 2])

    out = _matmul(weight, x, bias)
    out_true = weight.matmul(x.unsqueeze(-1)).squeeze(-1) + bias
    torch.testing.assert_close(out, out_true)


def whiten_data_torch(
    x: torch.Tensor,
    training: bool = True,
    running_mean: Optional[torch.Tensor] = None,
    running_cov: Optional[torch.Tensor] = None,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Jointly whiten features in tensors `(B, C, *D, I)`: take n_blades(I)-dim vectors
    and whiten individually for each channel dimension C over `(B, *D)`.
    I is the number of blades in the respective Clifford algebra, e.g. I = 2 for complex numbers.

    Args:
        x (torch.Tensor): The tensor to whiten.
        training (bool, optional): Wheter to update the running mean and covariance. Defaults to `True`.
        running_mean (torch.Tensor, optional): The running mean of shape `(I, C). Defaults to `None`.
        running_cov (torch.Tensor, optional): The running covariance of shape `(I, I, C)` Defaults to `None`.
        momentum (float, optional): The momentum to use for the running mean and covariance. Defaults to `0.1`.
        eps (float, optional): A small number to add to the covariance. Defaults to 1e-5.

    Returns:
        (torch.Tensor): Whitened data of shape `(B, C, *D, I)`.
    """

    assert x.dim() >= 3
    # Get whitening shape of [1, C, ...]
    _, C, *_, I = x.shape
    B_dim, C_dim, *D_dims, I_dim = range(len(x.shape))
    shape = 1, C, *([1] * (x.dim() - 3))

    # Get feature mean.
    if not (running_mean is None or running_mean.shape == (I, C)):
        raise ValueError(f"Running_mean expected to be none, or of shape ({I}, {C}).")
    if training or running_mean is None:
        mean = x.mean(dim=(B_dim, *D_dims))
        if running_mean is not None:
            running_mean += momentum * (mean.data.permute(1, 0) - running_mean)
    else:
        mean = running_mean.permute(1, 0)

    # Get feature covariance.
    x = x - mean.reshape(*shape, I)
    if not (running_cov is None or running_cov.shape == (I, I, C)):
        raise ValueError(f"Running_cov expected to be none, or of shape ({I}, {I}, {C}).")
    if training or running_cov is None:
        # B, C, *D, I -> C, I, B, *D
        X = x.permute(C_dim, I_dim, B_dim, *D_dims).flatten(2, -1)
        # Covariance XX^T matrix of shape C x I x I
        cov = torch.matmul(X, X.transpose(-1, -2)) / X.shape[-1]
        if running_cov is not None:
            running_cov += momentum * (cov.data.permute(1, 2, 0) - running_cov)

    else:
        cov = running_cov.permute(2, 0, 1)

    # Upper triangle Cholesky decomposition of covariance matrix: U^T U = Cov
    # eye = eps * torch.eye(I, device=cov.device, dtype=cov.dtype).unsqueeze(0)
    # Modified the scale of eps to help prevent the occurence of negative-definite matrices
    # 1e-5 may not fit the scale of matrices with large numbers
    max_values = torch.amax(cov, dim=(1, 2))
    A = torch.eye(cov.shape[-1], device=cov.device, dtype=cov.dtype)
    eye = eps * torch.einsum("ij,k->kij", A, max_values)
    U = torch.linalg.cholesky(cov + eye).mH
    # Invert Cholesky decomposition, returns tensor of shape [B, C, *D, I]
    x_whiten = torch.linalg.solve_triangular(
        U.reshape(*shape, I, I),
        x.unsqueeze(-1),
        upper=True,
    ).squeeze(-1)
    return x_whiten


def test_whiten_data_backend_vs_whiten_data_torch():
    channels = 16
    x = torch.randn(1, channels, 64, 2)

    x_norm_valid = whiten_data_torch(
        x,
        training=False,
    )
    x_norm = whiten_data(
        x,
        training=False,
    )

    torch.testing.assert_close(x_norm, x_norm_valid)


def test_clifford_batchnorm1d_vs_complex_batchnorm():
    """Test Clifford1d batchnorm function against complex batchnorm function using g = [-1]."""
    x = torch.randn(4, 16, 8, 2)
    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature(
            [
                -1,
            ]
        ).n_blades,
    )
    x_norm_complex = complex_batch_norm(torch.view_as_complex(x))

    torch.testing.assert_close(x_norm_clifford, torch.view_as_real(x_norm_complex))


def test_clifford_batchnorm1d_vs_complex_batchnorm_scaled():
    """Test Clifford1d batchnorm function against complex batchnorm function using g = [-1],
    where an affine transformation is applied.
    """
    x = torch.randn(4, 16, 8, 2)
    w = torch.randn(2, 2, 16)
    b = torch.randn(2, 16)

    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature(
            [
                -1,
            ]
        ).n_blades,
        weight=w,
        bias=b,
    )
    x_norm_complex = complex_batch_norm(
        torch.view_as_complex(x),
        weight=w,
        bias=b,
    )

    torch.testing.assert_close(x_norm_clifford, torch.view_as_real(x_norm_complex))


def test_clifford_batchnorm1d_vs_complex_batchnorm_scaled_validation():
    """Test Clifford1d batchnorm function against complex batchnorm function in the validation setting using g = [-1],
    where an affine transformation is applied.
    """
    x = torch.randn(4, 16, 8, 2)
    w = torch.randn(2, 2, 16)
    b = torch.randn(2, 16)

    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature(
            [
                -1,
            ]
        ).n_blades,
        weight=w,
        bias=b,
        training=False,
    )
    x_norm_complex = complex_batch_norm(
        torch.view_as_complex(x),
        weight=w,
        bias=b,
        training=False,
    )

    torch.testing.assert_close(x_norm_clifford, torch.view_as_real(x_norm_complex))


def test_clifford_batchnorm1d_vs_complex_batchnorm_running_mean():
    """Test Clifford1d batchnorm function against complex batchnorm function using g = [-1],
    where running mean is provided.
    """
    x = torch.randn(4, 16, 8, 2)
    mean = torch.randn(2, 16)
    # For the running covariance matrix, we need a positive definite form.
    X = torch.randn(16, 2, 2)
    cov = X @ X.mT
    cov = cov.add_(torch.eye(2)).permute(1, 2, 0)

    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature(
            [
                -1,
            ]
        ).n_blades,
        running_mean=mean,
        running_cov=cov,
        training=True,
    )
    x_norm_complex = complex_batch_norm(
        torch.view_as_complex(x),
        running_mean=mean,
        running_cov=cov,
        training=True,
    )

    torch.testing.assert_close(x_norm_clifford, torch.view_as_real(x_norm_complex))


def test_modules_clifford_batchnorm1d_vs_complex_batchnorm1d():
    """Test Clifford1d batchnorm module against complex batchnorm module using g = [-1]."""
    x = torch.randn(4, 16, 8, 2)
    complex_norm = ComplexBatchNorm1d(
        channels=16,
    )
    x_norm_complex = complex_norm(torch.view_as_complex(x))
    clifford_norm = CliffordBatchNorm1d(
        [
            -1,
        ],
        channels=16,
    )
    x_norm_clifford = clifford_norm(x)

    torch.testing.assert_close(x_norm_clifford, torch.view_as_real(x_norm_complex))


def test_clifford_batchnorm2d():
    """Test Clifford2d batchnorm function for correct outputs using g = [1, 1]."""
    x = torch.randn(4, 16, 8, 4)
    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature([1, 1]).n_blades,
    )

    assert x_norm_clifford.shape == x.shape


def test_clifford_batchnorm2d_scaled():
    """Test Clifford2d batchnorm function for correct outputs using g = [1, 1],
    where an affine transformation is applied.
    """
    x = torch.randn(4, 16, 8, 4)
    w = torch.randn(4, 4, 16)
    b = torch.randn(4, 16)

    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature([1, 1]).n_blades,
        weight=w,
        bias=b,
    )

    assert x_norm_clifford.shape == x.shape


def test_clifford_batchnorm3d():
    """Test Clifford3d batchnorm function for correct outputs using g = [1, 1, 1]."""
    x = torch.randn(4, 16, 32, 32, 32, 8)

    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature([1, 1, 1]).n_blades,
    )

    assert x_norm_clifford.shape == x.shape


def test_clifford_batchnorm3d_scaled():
    """Test Clifford3d batchnorm function for correct outputs using g = [1, 1, 1],
    where an affine transformation is applied.
    """
    x = torch.randn(4, 16, 32, 32, 32, 8)
    w = torch.randn(8, 8, 16)
    b = torch.randn(8, 16)

    x_norm_clifford = clifford_batch_norm(
        x,
        CliffordSignature([1, 1, 1]).n_blades,
        weight=w,
        bias=b,
    )

    assert x_norm_clifford.shape == x.shape


def test_module_clifford_batchnorm2d():
    """Test Clifford2d batchnorm module for correct outputs using g = [1, 1]."""
    x = torch.randn(4, 16, 64, 64, 4)
    clifford_norm = CliffordBatchNorm2d(
        [-1, -1],
        channels=16,
    )
    x_norm_clifford = clifford_norm(x)

    assert x.shape == x_norm_clifford.shape


def test_module_clifford_batchnorm3d():
    """Test Clifford3d batchnorm module for correct outputs using g = [1, 1]."""
    x = torch.randn(4, 16, 32, 32, 32, 8)
    clifford_norm = CliffordBatchNorm3d(
        [-1, -1, -1],
        channels=16,
    )
    x_norm_clifford = clifford_norm(x)

    assert x.shape == x_norm_clifford.shape
