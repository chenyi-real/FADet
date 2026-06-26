"""Visualization helpers for FADet frequency maps."""

import torch
from torch import Tensor


def normalize_to_uint8(x: Tensor) -> Tensor:
    x = x.detach().float().cpu()
    if x.dim() == 3:
        x = x.mean(0)
    x = x - x.min()
    x = x / x.max().clamp_min(1e-6)
    return (x * 255).byte()
