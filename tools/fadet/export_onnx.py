#!/usr/bin/env python
"""ONNX export entry point for FADet models.

TODO: FADet uses DCT-like matrix multiplication and FFT/IFFT. Some ONNX and
TensorRT versions do not support torch.fft operators directly, so production
export may require replacing CFFM with an export-friendly plugin or scripted
frequency approximation.
"""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--output', default='fadet.onnx')
    args = parser.parse_args()
    raise NotImplementedError(
        'ONNX export is a TODO for this first release because torch.fft may '
        'need custom ONNX/TensorRT adaptation. Config: %s' % args.config)


if __name__ == '__main__':
    main()
