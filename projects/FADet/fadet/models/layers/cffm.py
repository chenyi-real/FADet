"""Cross-Domain Frequency Fusion Module (CFFM) for FADet."""

import torch
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor, nn

from mmdet.registry import MODELS


class _ResidualBlock(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvModule(
            channels, channels, 3, padding=1, norm_cfg=dict(type='BN'), act_cfg=dict(type='ReLU'))
        self.conv2 = ConvModule(
            channels, channels, 3, padding=1, norm_cfg=dict(type='BN'), act_cfg=None)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv2(self.conv1(x))


@MODELS.register_module()
class CFFM(BaseModule):
    """CFFM with FAM, APCF, and GLR from the FADet paper."""

    def __init__(self,
                 channels: int,
                 fusion_mode: str = 'full',
                 eps: float = 1e-6,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if fusion_mode not in ('full', 'concat', 'add', 'fam_glr'):
            raise ValueError('Unsupported fusion_mode.')
        self.channels = channels
        self.fusion_mode = fusion_mode
        self.eps = eps
        self.gamma_l = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.gamma_h = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.phi_A_l = nn.Conv2d(channels, channels, 1)
        self.phi_P_l = nn.Conv2d(channels, channels, 1)
        self.phi_A_h = nn.Conv2d(channels, channels, 1)
        self.phi_P_h = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Conv2d(channels * 2, channels, 1)
        self.reconstruction_conv = ConvModule(
            channels, channels, 3, padding=1, norm_cfg=dict(type='BN'), act_cfg=dict(type='ReLU'))
        self.residual_block = _ResidualBlock(channels)
        self.concat_proj = ConvModule(
            channels * 2, channels, 1, norm_cfg=dict(type='BN'), act_cfg=dict(type='ReLU'))

    def _norm(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(self.eps)
        return (x - mean) / std

    def forward(self, Gl: Tensor, Gh: Tensor) -> Tensor:
        if Gl.shape != Gh.shape:
            raise ValueError('CFFM expects low/high features with identical shape.')
        if self.fusion_mode == 'add':
            return Gl + Gh
        if self.fusion_mode == 'concat':
            return self.concat_proj(torch.cat([Gl, Gh], dim=1))

        # FAM: FFT, amplitude/phase split, channel-wise normalization/scaling.
        fft_l = torch.fft.fft2(Gl, dim=(-2, -1))
        fft_h = torch.fft.fft2(Gh, dim=(-2, -1))
        zl_amp = self._norm(torch.abs(fft_l)) * self.gamma_l
        zh_amp = self._norm(torch.abs(fft_h)) * self.gamma_h
        zl_phase = self._norm(torch.angle(fft_l)) * self.gamma_l
        zh_phase = self._norm(torch.angle(fft_h)) * self.gamma_h

        AL = self.phi_A_l(zl_amp)
        PL = self.phi_P_l(zl_phase)
        AH = self.phi_A_h(zh_amp)
        PH = self.phi_P_h(zh_phase)
        if self.fusion_mode == 'fam_glr':
            fused_complex = torch.complex((AL + AH) * 0.5, (PL + PH) * 0.5)
        else:
            lam = torch.sigmoid(self.gate(torch.cat([AL, AH], dim=1)))
            fused_real = lam * (AL * torch.cos(PH)) + (1 - lam) * (AH * torch.cos(PL))
            fused_imag = lam * (AL * torch.sin(PH)) + (1 - lam) * (AH * torch.sin(PL))
            fused_complex = torch.complex(fused_real, fused_imag)

        Fe = torch.fft.ifft2(fused_complex, dim=(-2, -1)).real
        return self.reconstruction_conv(Fe) + self.residual_block(Gl + Gh)
