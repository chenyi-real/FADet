# Baseline Implementations and Training Configurations

This document provides the implementation sources, public repositories, model configurations, and training settings used for the baseline methods evaluated in the FADet paper. It supplements the experimental description in the manuscript and is intended to improve the transparency and reproducibility of the reported comparisons.

## Common Evaluation Protocol

To ensure a fair comparison, all methods were evaluated under the following common conditions:

- The same training, validation, and test splits were used for each dataset.
- The evaluation input resolution was fixed at `640 × 640`.
- The same object categories and annotation definitions were used.
- All detection results were calculated using the same evaluation scripts and metrics.
- mAP, AP for different object scales, and recall followed the same COCO-style evaluation protocol.
- Dataset-dependent modifications were limited to necessary changes such as dataset paths, annotation formats, class numbers, and input resolution.
- No additional method-specific tuning was introduced to favor FADet.

Because the compared methods belong to different detector families, forcing all models to use the same optimizer, learning rate, batch size, and training schedule could disadvantage architectures designed for different training recipes. We therefore retained the official or author-recommended training recipe for each method whenever available.

## Implementation and Training Configuration Summary

| Method | Implementation / Repository | Model Configuration | Optimizer | Initial Learning Rate | Training Schedule | Global Batch Size |
|---|---|---|---|---:|---:|---:|
| Inception Transformer | Official [iFormer](https://github.com/sail-sg/iFormer) implementation | iFormer-S backbone with the official detection framework | AdamW | `1.0e-4` | 12 epochs | 16 |
| DETR | Official [facebookresearch/detr](https://github.com/facebookresearch/detr) implementation | DETR-R50 | AdamW | `1.0e-4` / `1.0e-5`* | 300 epochs | 16 |
| DPR | Official [destiny301/dpr](https://github.com/destiny301/dpr) implementation | Official BDD100K configuration | AdamW | `1.0e-4` | 300 epochs | 16 |
| E2EDET | Official [Iter-E2EDET](https://github.com/megvii-research/Iter-E2EDET) implementation | Iterative E2EDET with ResNet-50 backbone | AdamW | `5.0e-5` | 50 epochs | 16 |
| Faster R-CNN | [MMDetection](https://github.com/open-mmlab/mmdetection) implementation | Faster R-CNN R50-FPN, 1× schedule | SGD | `2.0e-2` | 12 epochs | 16 |
| YOLOX | Official [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) implementation | YOLOX-S | SGD | `1.0e-2` | 300 epochs | 64 |
| YOLOv8 | [Ultralytics](https://github.com/ultralytics/ultralytics) implementation | YOLOv8-S | Auto (SGD)** | `1.0e-2` | 100 epochs | 16 |
| IterDet | [filaPro/iterdet](https://github.com/filaPro/iterdet) MMDetection-based implementation | Faster R-CNN R50-FPN with the IterDet scheme, 2× schedule | SGD | `2.0e-2` | 24 epochs | 16 |
| Sparse R-CNN | Official [PeizeSun/SparseR-CNN](https://github.com/PeizeSun/SparseR-CNN) implementation | R50-FPN, 100 proposals, 3× schedule | AdamW | `2.5e-5` | 270k iterations | 16 |
| OneNet | Official [PeizeSun/OneNet](https://github.com/PeizeSun/OneNet) implementation | OneNet R50-DCN | AdamW | `5.0e-5` | 270k iterations | 64 |
| YOLOv8n | [Ultralytics](https://github.com/ultralytics/ultralytics) implementation | YOLOv8n | Auto (SGD)** | `1.0e-2` | 100 epochs | 16 |
| YOLOv10n | Official [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) implementation | YOLOv10n | Auto (SGD)** | `1.0e-2` | 100 epochs | 16 |
| RT-DETR-R18 | Official [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) implementation | RT-DETR with ResNet-18 backbone | AdamW | `1.0e-4` / `1.0e-5`* | 72 epochs | 16 |
| EfficientDet-D0 | Official [Google AutoML EfficientDet](https://github.com/google/automl/tree/master/efficientdet) implementation | EfficientDet-D0 | SGD | `8.0e-2` | 300 epochs | 64 |
| **FADet (Ours)** | [FADet repository](https://github.com/chenyi-real/FADet) | Complete FADet with DFIM and CFFM | SGD | `1.0e-2` | 300 epochs | 64 |

\* For DETR and RT-DETR-R18, the first value is the learning rate for the main network, while the second is the learning rate for the backbone.

\** `Auto (SGD)` indicates that automatic optimizer selection was enabled and resolved to SGD in the corresponding training run. This entry should be verified against the saved training logs and changed if the framework selected a different optimizer.

## Dataset-Specific Adaptations

The official implementations were adapted to BDD100K and MTSD without changing their principal model structures. The following dataset-dependent modifications were applied where necessary:

1. Dataset paths and annotation files were replaced with the corresponding BDD100K or MTSD paths.
2. Annotations were converted to the format required by each framework when necessary.
3. The number of detection categories was changed to match the target dataset.
4. The training and evaluation input resolution was set to `640 × 640`.
5. Detection heads were adjusted only when required to match the number of target categories.
6. The official optimizer, learning-rate policy, training schedule, loss formulation, and model-specific data augmentation strategy were otherwise retained.
7. Official pretrained weights were used for initialization whenever required by the corresponding published training recipe.

These adaptations were restricted to the changes required to train and evaluate each detector on the target datasets. No additional architecture-specific tuning was performed to artificially improve or reduce the performance of an individual baseline.

## Training-Recipe Policy

The optimizer and training schedule were not forcibly unified across all methods. CNN-based, Transformer-based, query-based, and one-stage detectors can respond differently to the same optimization settings. Applying the FADet training configuration to every baseline would therefore not necessarily constitute a fair comparison.

Instead, the following policy was adopted:

- Official implementations and published configurations were preferred whenever available.
- Author-recommended pretrained weights and initialization strategies were retained.
- Official optimizer and learning-rate schedules were retained unless a dataset-dependent adjustment was necessary.
- The evaluation resolution, dataset split, categories, and metrics were kept consistent across methods.
- All reported results were generated using the same evaluation protocol.

This protocol is intended to preserve the intended optimization behavior of each baseline while maintaining consistency in the factors directly involved in the final performance comparison.

## Reproducibility Note

The values in this document correspond to the configurations used to generate the baseline results reported in the revised manuscript. The accompanying repository also provides the dataset-conversion instructions, evaluation procedure, and FADet training configuration required to reproduce the experiments.

For long-term reproducibility, users are encouraged to cite or check out the Git commit or release tag associated with the revised manuscript rather than relying on the latest development branch.
