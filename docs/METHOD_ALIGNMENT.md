# Method Alignment

The FADet paper describes image-level frequency decomposition: RGB input is converted to YCbCr, split into non-overlapping 8x8 patches, transformed with DCT, filtered into low/high bands, and reconstructed with IDCT.

This repository defaults to route A for MMDetection compatibility. Instead of changing detector inputs and backbones, `FADetBlock` is applied to multi-scale feature maps produced by the backbone/neck. The detection head remains the standard MMDetection head, such as `YOLOXHead` or `RetinaHead`.

The implementation still keeps the paper's key operations: DCT/IDCT, binary low/high filters, learnable adaptive masks, DFIM dual-path interaction, and CFFM frequency-domain fusion. The image-level RGB route is available through `FrequencyDecomposition(input_mode='rgb')` and `tools/fadet/visualize_frequency.py`.

Configurable defaults not explicitly fixed by the paper include `num_heads`, `ffn_ratio`, `sr_ratio`, `dilation`, `fusion_mode`, and enhanced feature levels. They are exposed in `fadet_cfg` for reproducibility and ablation.

A future route can implement an image-level two-branch backbone pipeline, but this first version is intentionally MMDetection-friendly and keeps detector heads unchanged.
