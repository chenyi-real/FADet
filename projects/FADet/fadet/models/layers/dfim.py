"""Dual-Path Frequency Interaction Mechanism (DFIM) for FADet."""

import torch
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS
from .attention import (AtrousContextBlock, ChannelAttention,
                        EfficientCrossAttention, EfficientSelfAttention,
                        FeedForwardNetwork, TransitionLayer)


@MODELS.register_module()
class DFIM(BaseModule):
    """DFIM corresponding to FADet Fig. 2 and bidirectional formulas."""

    def __init__(self,
                 channels: int,
                 num_heads: int = 4,
                 ffn_ratio: int = 4,
                 sr_ratio: int = 2,
                 dropout: float = 0.0,
                 attn_drop: float = 0.0,
                 dilation: int = 2,
                 dual_path: bool = True,
                 low_path_only: bool = False,
                 high_path_only: bool = False,
                 use_bim: bool = True,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if low_path_only and high_path_only:
            raise ValueError('Only one of low_path_only/high_path_only can be true.')
        self.dual_path = dual_path
        self.low_path_only = low_path_only
        self.high_path_only = high_path_only
        self.use_bim = use_bim

        self.high_ca = ChannelAttention(channels)
        self.high_self_attn = EfficientSelfAttention(
            channels, num_heads, sr_ratio, dropout, attn_drop)
        self.low_to_high = EfficientCrossAttention(
            channels, num_heads, sr_ratio, dropout, attn_drop)
        self.high_ffn = FeedForwardNetwork(channels, ffn_ratio, dropout)
        self.high_transition = TransitionLayer(channels, channels)

        self.low_atrous = AtrousContextBlock(channels, dilation)
        self.low_proj = ConvModule(
            channels * 2,
            channels,
            1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU'))
        self.high_to_low = EfficientCrossAttention(
            channels, num_heads, sr_ratio, dropout, attn_drop)
        self.low_ffn = FeedForwardNetwork(channels, ffn_ratio, dropout)
        self.low_transition = TransitionLayer(channels, channels)

    def forward(self, Fl: Tensor, Fh: Tensor):
        if Fl.shape != Fh.shape:
            raise ValueError('DFIM expects low/high features with identical shape.')
        if not self.dual_path:
            return Fl, Fh

        if not self.low_path_only:
            yh = self.high_ca(Fh)
            yh = self.high_self_attn(yh)
            if self.use_bim and not self.high_path_only:
                yh = self.low_to_high(yh, Fl)
            yh = self.high_ffn(yh)
            Gh = self.high_transition(yh)
        else:
            yh = Fh
            Gh = Fh

        if not self.high_path_only:
            atr = self.low_atrous(Fl)
            yl = self.low_proj(torch.cat([Fl, atr], dim=1))
            if self.use_bim and not self.low_path_only:
                yl = self.high_to_low(yl, yh)
            yl = self.low_ffn(yl)
            Gl = self.low_transition(yl)
        else:
            Gl = Fl
        return Gl, Gh
