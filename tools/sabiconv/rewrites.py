"""Source rewrites on torch modules for export (the math is the torch forward's):

  R1  every nn.GLU as two Slices: DirectML's fused graph computes torch's unsized Split wrong.
  R5  GroupNorm(1, C) with means reduced one axis at a time (ORT CPU InstanceNorm loses precision).
  R6  Concats at most CAT_WIDTH wide (the WebGPU EP binds every tensor of a node as a storage buffer, at most 16
      per shader).

Family-specific rewrites (R2-R4, R9, A1, V1) live with the family's model code.
"""

import contextlib

import torch
from torch import nn

CAT_WIDTH = 8  # R6: inputs per Concat, well under WebGPU's 16 storage buffers per shader


def _glu_sliced(self, x):
    """R1: nn.GLU as Slice + Sigmoid + Mul."""
    h = x.shape[self.dim] // 2
    return x.narrow(self.dim, 0, h) * torch.sigmoid(x.narrow(self.dim, h, h))


def _mean_axiswise(t):
    for d in range(t.dim() - 1, 0, -1):
        t = t.mean(dim=d, keepdim=True)
    return t


_groupnorm_forward = nn.GroupNorm.forward


def _groupnorm_axiswise(self, x):
    """R5: GroupNorm(1, C) with each mean reduced one axis at a time (T, then F, then C)."""
    if self.num_groups != 1:
        return _groupnorm_forward(self, x)
    xc = x - _mean_axiswise(x)
    y = xc / torch.sqrt(_mean_axiswise(xc * xc) + self.eps)
    shape = (1, -1) + (1,) * (x.dim() - 2)
    return y * self.weight.view(shape) + self.bias.view(shape)


@contextlib.contextmanager
def export_rewrites():
    """R1 and R5 on every module while exporting."""
    saved = (nn.GLU.forward, nn.GroupNorm.forward)
    nn.GLU.forward = _glu_sliced
    nn.GroupNorm.forward = _groupnorm_axiswise
    try:
        yield
    finally:
        nn.GLU.forward, nn.GroupNorm.forward = saved


def cat_tree(ts, dim):
    """R6: torch.cat(ts, dim) as a tree of Concats with at most CAT_WIDTH inputs each."""
    while len(ts) > 1:
        ts = [torch.cat(ts[i : i + CAT_WIDTH], dim=dim) if len(ts[i : i + CAT_WIDTH]) > 1 else ts[i]
              for i in range(0, len(ts), CAT_WIDTH)]
    return ts[0]
