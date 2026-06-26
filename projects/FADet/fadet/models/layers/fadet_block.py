"""Composable FADet block: Frequency Decomposition -> DFIM -> CFFM."""

from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS
from .cffm import CFFM
from .dfim import DFIM
from .frequency_decomposition import FrequencyDecomposition


@MODELS.register_module()
class FADetBlock(BaseModule):
    """Enhance one feature level with the core FADet pipeline."""

    def __init__(self,
                 channels: int,
                 patch_size: int = 8,
                 low_ratio: float = 1 / 8,
                 mask_mode: str = 'zigzag',
                 learnable_filter: bool = True,
                 input_mode: str = 'feature',
                 channel_wise_mask: bool = False,
                 num_heads: int = 4,
                 ffn_ratio: int = 4,
                 sr_ratio: int = 2,
                 dropout: float = 0.0,
                 attn_drop: float = 0.0,
                 dilation: int = 2,
                 fusion_mode: str = 'full',
                 residual: bool = True,
                 use_dfim: bool = True,
                 use_cffm: bool = True,
                 dual_path: bool = True,
                 low_path_only: bool = False,
                 high_path_only: bool = False,
                 use_bim: bool = True,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.residual = residual
        self.use_dfim = use_dfim
        self.use_cffm = use_cffm
        self.decomposition = FrequencyDecomposition(
            channels=channels,
            patch_size=patch_size,
            low_ratio=low_ratio,
            mask_mode=mask_mode,
            input_mode=input_mode,
            learnable_filter=learnable_filter,
            channel_wise_mask=channel_wise_mask)
        self.dfim = DFIM(
            channels=channels,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            sr_ratio=sr_ratio,
            dropout=dropout,
            attn_drop=attn_drop,
            dilation=dilation,
            dual_path=dual_path,
            low_path_only=low_path_only,
            high_path_only=high_path_only,
            use_bim=use_bim)
        self.cffm = CFFM(channels=channels, fusion_mode=fusion_mode)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4:
            raise ValueError('FADetBlock expects [B, C, H, W].')
        Fl, Fh = self.decomposition(x)
        if self.use_dfim:
            Gl, Gh = self.dfim(Fl, Fh)
        else:
            Gl, Gh = Fl, Fh
        out = self.cffm(Gl, Gh) if self.use_cffm else (Gl + Gh)
        return out + x if self.residual else out
