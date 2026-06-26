#!/usr/bin/env python
"""Visualize image-level FADet low/high frequency decomposition."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from projects.FADet.fadet.models.layers.frequency_decomposition import FrequencyDecomposition
from projects.FADet.fadet.utils.visualization import normalize_to_uint8


def load_rgb(path):
    img = Image.open(path).convert('RGB')
    data = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
    data = data.view(img.height, img.width, 3).permute(2, 0, 1).float() / 255.0
    return data.unsqueeze(0)


def save_gray(x, path):
    Image.fromarray(normalize_to_uint8(x).numpy()).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--out-dir', default='outputs/frequency_vis')
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = load_rgb(args.image)
    module = FrequencyDecomposition(channels=3, input_mode='rgb').eval()
    with torch.no_grad():
        low, high = module(x)
    save_gray(low[0], out_dir / 'low_frequency.png')
    save_gray(high[0].abs(), out_dir / 'high_frequency.png')
    print(f'Saved frequency visualization to {out_dir}')


if __name__ == '__main__':
    main()
