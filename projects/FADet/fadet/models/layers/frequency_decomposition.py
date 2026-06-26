"""Frequency Decomposition from the FADet paper.

The default route applies patch DCT/IDCT to feature maps for MMDetection
compatibility. The RGB route is kept for image-level visualization.
"""

import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import Tensor, nn

from mmdet.registry import MODELS
from .dct_utils import build_dct_matrix, build_low_high_binary_masks, dct_2d, idct_2d


@MODELS.register_module()
class FrequencyDecomposition(BaseModule):
    """8x8 DCT low/high frequency decomposition with adaptive masks."""

    def __init__(self,
                 channels: int,
                 patch_size: int = 8,
                 low_ratio: float = 1 / 8,
                 mask_mode: str = 'zigzag',
                 input_mode: str = 'feature',
                 learnable_filter: bool = True,
                 channel_wise_mask: bool = False,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if input_mode not in ('feature', 'rgb'):
            raise ValueError("input_mode must be 'feature' or 'rgb'.")
        self.channels = channels
        self.patch_size = patch_size
        self.input_mode = input_mode
        self.learnable_filter = learnable_filter
        self.channel_wise_mask = channel_wise_mask
        low, high = build_low_high_binary_masks(patch_size, low_ratio, mask_mode)
        self.register_buffer('binary_masks', torch.stack([low, high]).view(2, 1, patch_size, patch_size))
        self.register_buffer('dct_mat', build_dct_matrix(patch_size), persistent=False)
        mask_channels = channels if channel_wise_mask else 1
        self.mask_param = nn.Parameter(torch.zeros(2, mask_channels, patch_size, patch_size))

    @staticmethod
    def rgb_to_ycbcr(x: Tensor) -> Tensor:
        """Convert RGB tensor [B, 3, H, W] in any linear scale to YCbCr."""
        if x.dim() != 4 or x.size(1) != 3:
            raise ValueError('rgb_to_ycbcr expects [B, 3, H, W].')
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return torch.cat([y, cb, cr], dim=1)

    def _masks(self, x: Tensor) -> Tensor:
        base = self.binary_masks.to(device=x.device, dtype=x.dtype)
        if not self.learnable_filter:
            return base
        adaptive = -torch.tanh(self.mask_param.to(dtype=x.dtype) / 2)
        return base + adaptive

    def forward(self, x: Tensor):
        """Return low/high features, both with shape [B, C, H, W]."""
        if x.dim() != 4:
            raise ValueError('FrequencyDecomposition expects [B, C, H, W].')
        if self.input_mode == 'rgb':
            x = self.rgb_to_ycbcr(x)
        b, c, h, w = x.shape
        if c != self.channels:
            raise ValueError(f'Expected {self.channels} channels, got {c}.')

        p = self.patch_size
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate') if pad_h or pad_w else x
        hp, wp = x_pad.shape[-2:]
        # [B, C, H/P, W/P, P, P] -> [B, C, Nh, Nw, P, P]
        patches = x_pad.unfold(2, p, p).unfold(3, p, p)
        mat = self.dct_mat.to(device=x.device, dtype=x.dtype)
        coeff = dct_2d(patches, mat)
        masks = self._masks(x)
        if masks.size(1) not in (1, c):
            raise ValueError('Channel-wise mask channels do not match input.')
        outs = []
        for idx in range(2):
            masked = coeff * masks[idx].view(1, masks.size(1), 1, 1, p, p)
            recon = idct_2d(masked, mat)
            recon = recon.permute(0, 1, 2, 4, 3, 5).contiguous()
            recon = recon.view(b, c, hp, wp)
            outs.append(recon[:, :, :h, :w])
        return outs[0], outs[1]
