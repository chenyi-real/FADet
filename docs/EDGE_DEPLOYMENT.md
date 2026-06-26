# Edge Deployment

Paper-reported Jetson AGX Xavier results:

| Method | Latency (ms) | FPS | Average Power (W) |
|---|---:|---:|---:|
| YOLOv8 | 32.4 | 30.9 | 4.8 |
| YOLOX | 41.7 | 24.0 | 5.1 |
| DETR | 118.6 | 8.4 | 7.7 |
| Sparse R-CNN | 146.2 | 6.8 | 15.9 |
| DPR | 93.5 | 10.7 | 7.3 |
| FADet | 56.8 | 17.6 | 6.3 |

For benchmarking, use a fixed input resolution, warm up the model, synchronize CUDA before timing, and report mean latency across many iterations. Measure FPS as `1000 / latency_ms`. Measure power with Jetson tools such as `tegrastats` while the benchmark is running.

ONNX/TensorRT export is TODO. `tools/fadet/export_onnx.py` documents the current limitation: CFFM uses `torch.fft`, which may require custom export handling or TensorRT plugins.
