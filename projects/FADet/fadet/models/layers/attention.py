"""Attention and projection blocks used by FADet DFIM."""

import torch
from mmcv.cnn import ConvModule
from torch import Tensor, nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Lightweight SE-style channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.net(x)


class FeedForwardNetwork(nn.Module):
    """Conv FFN with residual-compatible [B, C, H, W] I/O."""

    def __init__(self, channels: int, ffn_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        hidden = int(channels * ffn_ratio)
        self.norm = nn.LayerNorm(channels)
        self.fc1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        y = x.flatten(2).transpose(1, 2)
        y = self.fc2(self.drop(self.act(self.fc1(self.norm(y)))))
        y = self.drop(y).transpose(1, 2).reshape(b, c, h, w)
        return x + y


class _SpatialReducer(nn.Module):

    def __init__(self, channels: int, sr_ratio: int):
        super().__init__()
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.reduce = nn.Conv2d(channels, channels, sr_ratio, sr_ratio)
            self.norm = nn.LayerNorm(channels)

    def forward(self, x: Tensor) -> Tensor:
        if self.sr_ratio <= 1:
            return x
        y = self.reduce(x)
        b, c, h, w = y.shape
        y = self.norm(y.flatten(2).transpose(1, 2))
        return y.transpose(1, 2).reshape(b, c, h, w)


class EfficientSelfAttention(nn.Module):
    """Self-attention with optional spatial reduction for keys/values."""

    def __init__(self,
                 channels: int,
                 num_heads: int = 4,
                 sr_ratio: int = 2,
                 dropout: float = 0.0,
                 attn_drop: float = 0.0):
        super().__init__()
        self.q_norm = nn.LayerNorm(channels)
        self.kv_norm = nn.LayerNorm(channels)
        self.reducer = _SpatialReducer(channels, sr_ratio)
        self.attn = nn.MultiheadAttention(
            channels, num_heads, dropout=attn_drop, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        kv_feat = self.reducer(x)
        q = self.q_norm(x.flatten(2).transpose(1, 2))
        kv = self.kv_norm(kv_feat.flatten(2).transpose(1, 2))
        y, _ = self.attn(q, kv, kv, need_weights=False)
        y = self.drop(y).transpose(1, 2).reshape(b, c, h, w)
        return x + y


class EfficientCrossAttention(nn.Module):
    """Cross-attention from query feature to context feature."""

    def __init__(self,
                 channels: int,
                 num_heads: int = 4,
                 sr_ratio: int = 2,
                 dropout: float = 0.0,
                 attn_drop: float = 0.0):
        super().__init__()
        self.q_norm = nn.LayerNorm(channels)
        self.kv_norm = nn.LayerNorm(channels)
        self.reducer = _SpatialReducer(channels, sr_ratio)
        self.attn = nn.MultiheadAttention(
            channels, num_heads, dropout=attn_drop, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        if query.shape[:2] != context.shape[:2]:
            raise ValueError('Query/context batch and channels must match.')
        b, c, h, w = query.shape
        context = self.reducer(context)
        q = self.q_norm(query.flatten(2).transpose(1, 2))
        kv = self.kv_norm(context.flatten(2).transpose(1, 2))
        y, _ = self.attn(q, kv, kv, need_weights=False)
        y = self.drop(y).transpose(1, 2).reshape(b, c, h, w)
        return query + y


class AtrousContextBlock(nn.Module):
    """3x3 atrous convolution context block."""

    def __init__(self, channels: int, dilation: int = 2):
        super().__init__()
        self.conv = ConvModule(
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU'))

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class TransitionLayer(nn.Module):
    """Project features back to target channels with a 1x1 convolution."""

    def __init__(self, in_channels: int, out_channels: int = None):
        super().__init__()
        out_channels = out_channels or in_channels
        self.proj = ConvModule(
            in_channels,
            out_channels,
            1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU'))

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)
