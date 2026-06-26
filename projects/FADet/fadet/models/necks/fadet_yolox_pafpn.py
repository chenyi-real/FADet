"""YOLOX PAFPN wrapper with per-level FADet enhancement."""

from mmengine.model import BaseModule
from torch import Tensor, nn

from mmdet.registry import MODELS
from ..layers import FADetBlock


@MODELS.register_module()
class FADetYOLOXPAFPN(BaseModule):
    """Build native YOLOXPAFPN, then enhance each output with FADetBlock."""

    def __init__(self,
                 base_neck_cfg: dict,
                 enhance_channels,
                 fadet_cfg: dict = None,
                 enable_fadet: bool = True,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.base_neck = MODELS.build(base_neck_cfg)
        self.enable_fadet = enable_fadet
        self.enhance_channels = list(enhance_channels)
        fadet_cfg = dict(fadet_cfg or {})
        if len(self.enhance_channels) == 0:
            raise ValueError('enhance_channels must not be empty.')
        self.blocks = nn.ModuleList([
            FADetBlock(channels=channels, **fadet_cfg)
            for channels in self.enhance_channels
        ])

    def forward(self, inputs):
        outs = self.base_neck(inputs)
        if not self.enable_fadet:
            return outs
        if len(outs) != len(self.blocks):
            raise ValueError('Number of neck outputs and FADet blocks differs.')
        enhanced = []
        for feat, block in zip(outs, self.blocks):
            if feat.size(1) != block.decomposition.channels:
                raise ValueError('Feature channel does not match FADetBlock.')
            enhanced.append(block(feat))
        return tuple(enhanced)
