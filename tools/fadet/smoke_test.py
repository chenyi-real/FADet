#!/usr/bin/env python
"""Smoke tests for FADet modules using random tensors only."""

import torch

from projects.FADet.fadet.models.layers.frequency_decomposition import FrequencyDecomposition
from projects.FADet.fadet.models.layers.dfim import DFIM
from projects.FADet.fadet.models.layers.cffm import CFFM
from projects.FADet.fadet.models.layers.fadet_block import FADetBlock
from projects.FADet.fadet.models.necks.fadet_fpn import FADetFPN


def main():
    torch.manual_seed(0)
    x = torch.randn(1, 16, 16, 16)
    fd = FrequencyDecomposition(channels=16).eval()
    fl, fh = fd(x)
    assert fl.shape == x.shape and fh.shape == x.shape
    print('FrequencyDecomposition OK')

    dfim = DFIM(channels=16, num_heads=4, sr_ratio=2).eval()
    gl, gh = dfim(fl, fh)
    assert gl.shape == x.shape and gh.shape == x.shape
    print('DFIM OK')

    cffm = CFFM(channels=16).eval()
    y = cffm(gl, gh)
    assert y.shape == x.shape
    print('CFFM OK')

    block = FADetBlock(channels=16, num_heads=4, sr_ratio=2).eval()
    y = block(x)
    assert y.shape == x.shape
    print('FADetBlock OK')

    neck = FADetFPN(
        in_channels=[8, 16, 32, 64],
        out_channels=16,
        num_outs=5,
        start_level=0,
        add_extra_convs='on_output',
        fadet_cfg=dict(num_heads=4, sr_ratio=2)).eval()
    feats = (
        torch.randn(1, 8, 32, 32),
        torch.randn(1, 16, 16, 16),
        torch.randn(1, 32, 8, 8),
        torch.randn(1, 64, 4, 4))
    outs = neck(feats)
    assert len(outs) == 5 and all(o.dim() == 4 for o in outs)
    print('FADet neck OK')


if __name__ == '__main__':
    main()
