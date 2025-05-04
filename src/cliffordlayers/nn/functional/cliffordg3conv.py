from typing import List

from cliffordlayers.nn.functional.utils import _w_assert
from cliffordlayers._backend._cliffordkernels import (
    _get_clifford_g3_kernel,
)


def get_clifford_g3_kernel(weights: List):
    assert len(weights) == 6
    weights = _w_assert(weights)
    kernel = _get_clifford_g3_kernel(weights)
    return kernel


# def clifford_g3convnd(
#     input,
#     weights,
#     bias=None,
#     stride=1,
#     padding=0,
#     dilation=1,
#     groups=1,
#     transposed=False,
# ):
#     kernel = get_clifford_g3_kernel(weights)
#     if bias is not None:
#         bias = torch.cat([bias[0], bias[1], bias[2]], dim=0)
#
#     if input.dim() == 3:
#         convfunc = F.conv_transpose1d if transposed else F.conv1d
#         padding = _single(padding)
#         dilation = _single(dilation)
#         stride = _single(stride)
#     elif input.dim() == 4:
#         convfunc = F.conv_transpose2d if transposed else F.conv2d
#         padding = padding if isinstance(padding, str) else _pair(padding)
#         dilation = _pair(dilation)
#         stride = _pair(stride)
#     elif input.dim() == 5:
#         convfunc = F.conv_transpose3d if transposed else F.conv3d
#         padding = _triple(padding)
#         dilation = _triple(dilation)
#         stride = _triple(stride)
#     else:
#         raise NotImplementedError("input must be 3D, 4D or 5D")
#
#     return convfunc(input, kernel, bias, stride, padding=padding, dilation=dilation, groups=groups)
