# FADet: A Frequency-Adaptive Edge Perception Framework for Real-Time Traffic Object Detection in Vehicle IoT

## Introduction
FADet is implemented as a project extension on top of MMDetection 3.x. The code keeps MMDetection detectors and detection heads unchanged, and adds the FADet frequency modules under `projects/FADet/`.

## Overview
The default implementation follows route A for MMDetection compatibility:

Backbone/neck multi-scale feature maps -> feature-level Frequency Decomposition -> DFIM -> CFFM -> standard MMDetection detection head.

## Method
FADet contains Frequency Decomposition, DFIM, and CFFM. Frequency Decomposition uses non-overlapping 8x8 patches, differentiable DCT/IDCT, binary low/high frequency filters, and learnable adaptive masks. DFIM implements high-frequency channel attention, high-frequency self-attention, low-to-high cross-attention, low-frequency atrous context, high-to-low cross-attention, FFN, and transition layers. CFFM uses FFT-based frequency alignment, amplitude/phase projections, a lambda gate, amplitude-phase coupled fusion, IFFT reconstruction, and residual global-local reconstruction.

The paper starts from image-level RGB->YCbCr->8x8 DCT decomposition. This repository defaults to feature-level decomposition for compatibility with MMDetection multi-scale detectors. The image-level route is retained in `tools/fadet/visualize_frequency.py`.

## Installation
```bash
conda create -n fadet python=3.8 -y
conda activate fadet

pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"

pip install -v -e .
pip install -r requirements/fadet.txt
```

## Data Preparation
Datasets are not included. Download BDD100K and MTSD yourself and convert annotations to COCO format. See `docs/DATA_PREPARATION.md`.

## Training
BDD100K:
```bash
bash tools/dist_train.sh configs/fadet/fadet_yolox_s_8xb8-300e_bdd100k.py 4
```

MTSD:
```bash
bash tools/dist_train.sh configs/fadet/fadet_yolox_s_8xb8-300e_mtsd.py 4
```

Run a quick module check:
```bash
python tools/fadet/smoke_test.py
```

## Evaluation
```bash
bash tools/dist_test.sh configs/fadet/fadet_yolox_s_8xb8-300e_bdd100k.py work_dirs/fadet_yolox_s_8xb8-300e_bdd100k/best_coco_bbox_mAP.pth 4 --eval bbox
```

## Inference Demo
```bash
python demo/image_demo.py demo/demo.jpg configs/fadet/fadet_yolox_s_8xb8-300e_bdd100k.py checkpoints/fadet_bdd100k.pth --out-file outputs/demo_result.jpg
```

## Frequency Visualization
```bash
python tools/fadet/visualize_frequency.py demo/demo.jpg --out-dir outputs/frequency_vis
```

## Model Zoo
| Model | Dataset | Input Size | mAP | APs | APm | APl | Recall | Config | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| FADet-YOLOX-S | BDD100K | 640x640 | 45.2 | 38.2 | 47.7 | 62.6 | 44.8 | `configs/fadet/fadet_yolox_s_8xb8-300e_bdd100k.py` | TODO |
| FADet-YOLOX-S | MTSD | 640x640 | 62.1 | 36.8 | 60.8 | 78.3 | 77.3 | `configs/fadet/fadet_yolox_s_8xb8-300e_mtsd.py` | TODO |

The results above are reported in the paper. Checkpoints will be released after code cleanup.

## Paper-Reported Results
The model zoo and edge deployment tables list paper-reported results only. No new experiments have been run in this repository yet.

## Ablation Configs
Ablations live in `configs/fadet/ablations/` and cover no DFIM, no CFFM, fixed filters, low-path-only, high-path-only, and CFFM concat/add/full variants.

## Edge Deployment
| Method | Latency (ms) | FPS | Average Power (W) |
|---|---:|---:|---:|
| YOLOv8 | 32.4 | 30.9 | 4.8 |
| YOLOX | 41.7 | 24.0 | 5.1 |
| DETR | 118.6 | 8.4 | 7.7 |
| Sparse R-CNN | 146.2 | 6.8 | 15.9 |
| DPR | 93.5 | 10.7 | 7.3 |
| FADet | 56.8 | 17.6 | 6.3 |

These are paper-reported deployment results. ONNX/TensorRT export is TODO because FFT operators may need extra adaptation.

## Citation
See `CITATION.cff`.

## Acknowledgement
This repository is built on MMDetection and MMEngine.

## License
Follow the upstream MMDetection license and the license terms of the FADet paper/code release when they are published.
