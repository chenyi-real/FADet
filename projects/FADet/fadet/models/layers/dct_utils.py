"""Differentiable DCT utilities for FADet frequency decomposition."""

from functools import lru_cache
from typing import Tuple

import torch
from torch import Tensor


@lru_cache(maxsize=16)
def _cpu_dct_matrix(n: int) -> Tensor:
    k = torch.arange(n, dtype=torch.float32).view(n, 1)
    i = torch.arange(n, dtype=torch.float32).view(1, n)
    mat = torch.cos(torch.pi / n * (i + 0.5) * k)
    mat[0, :] *= (1.0 / n) ** 0.5
    mat[1:, :] *= (2.0 / n) ** 0.5
    return mat


def build_dct_matrix(n: int, device=None, dtype=None) -> Tensor:
    """Build an orthonormal DCT-II matrix with shape [n, n]."""
    if n <= 0:
        raise ValueError('n must be positive.')
    return _cpu_dct_matrix(n).to(device=device, dtype=dtype)


def dct_2d(x: Tensor, dct_mat: Tensor) -> Tensor:
    """Apply 2D DCT to the last two dims.

    Args:
        x (Tensor): Input tensor with shape [..., H, W].
        dct_mat (Tensor): Orthonormal DCT matrix with shape [H, H].
    """
    return torch.matmul(torch.matmul(dct_mat, x), dct_mat.transpose(-1, -2))


def idct_2d(x: Tensor, dct_mat: Tensor) -> Tensor:
    """Apply inverse 2D DCT to the last two dims."""
    return torch.matmul(
        torch.matmul(dct_mat.transpose(-1, -2), x), dct_mat)


def zigzag_indices(n: int) -> Tensor:
    """Return zigzag order indices with shape [n * n, 2]."""
    if n <= 0:
        raise ValueError('n must be positive.')
    order = []
    for s in range(2 * n - 1):
        coords = []
        for i in range(max(0, s - n + 1), min(n, s + 1)):
            j = s - i
            if j < n:
                coords.append((i, j))
        if s % 2 == 0:
            coords.reverse()
        order.extend(coords)
    return torch.tensor(order, dtype=torch.long)


def build_low_high_binary_masks(
        patch_size: int = 8,
        low_ratio: float = 1 / 8,
        mode: str = 'zigzag') -> Tuple[Tensor, Tensor]:
    """Build low/high binary frequency masks, each shape [patch, patch]."""
    if not 0 < low_ratio < 1:
        raise ValueError('low_ratio must be in (0, 1).')
    if mode not in ('zigzag', 'top_left'):
        raise ValueError("mode must be 'zigzag' or 'top_left'.")

    num_low = max(1, int(round(patch_size * patch_size * low_ratio)))
    low = torch.zeros(patch_size, patch_size, dtype=torch.float32)
    if mode == 'zigzag':
        order = zigzag_indices(patch_size)
        low[order[:num_low, 0], order[:num_low, 1]] = 1.0
    else:
        side = max(1, int(round(num_low**0.5)))
        count = 0
        for i in range(patch_size):
            for j in range(patch_size):
                if i < side and j < side and count < num_low:
                    low[i, j] = 1.0
                    count += 1
        if count < num_low:
            order = zigzag_indices(patch_size)
            for i, j in order:
                if low[i, j] == 0:
                    low[i, j] = 1.0
                    count += 1
                    if count == num_low:
                        break
    high = 1.0 - low
    return low, high
