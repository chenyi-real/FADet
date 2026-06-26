# Installation

Recommended environment: Python 3.8 and a PyTorch/CUDA build matched to your machine.

```bash
conda create -n fadet python=3.8 -y
conda activate fadet
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
pip install -v -e .
pip install -r requirements/fadet.txt
```

Common issues:

- `mmcv` install fails: choose the wheel matching your CUDA and PyTorch versions.
- CUDA/PyTorch mismatch: verify `python -c "import torch; print(torch.version.cuda)"`.
- `custom_imports` cannot find `projects.FADet`: run commands from the MMDetection root.
- FADet import fails: first run `python tools/fadet/smoke_test.py` to isolate missing dependencies.
