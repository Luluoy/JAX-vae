#!/usr/bin/env python3
import struct
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

def load_idx_images(path: Path) -> np.ndarray:
    with open(path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 2051, f'Bad magic number: {magic}'
        buf = f.read()
    data = np.frombuffer(buf, dtype=np.uint8)
    data = data.reshape(num, rows, cols)  # (N, 28, 28)
    return data

def save_pngs(imgs: np.ndarray, out_dir: Path, size=(64, 64)):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in tqdm(range(imgs.shape[0]), desc='Saving PNGs'):
        # 灰度 -> PIL Image
        im = Image.fromarray(imgs[i], mode='L')
        # 放缩到 64x64（双三次）
        im = im.resize(size, Image.BICUBIC)
        # 转 RGB（三通道）
        im = im.convert('RGB')
        im.save(out_dir / f'{i:05d}.png', format='PNG')

def main():
    ap = argparse.ArgumentParser(description='Decode MNIST IDX images to 64x64x3 PNGs')
    ap.add_argument('--idx', required=True, help='t10k-images-idx3-ubyte 或 train-images-idx3-ubyte 路径')
    ap.add_argument('--out', required=True, help='输出目录')
    ap.add_argument('--size', type=int, nargs=2, default=[64, 64], help='输出尺寸 W H，默认 64 64')
    args = ap.parse_args()

    idx_path = Path(args.idx).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    imgs = load_idx_images(idx_path)      # (N, 28, 28), uint8
    save_pngs(imgs, out_dir, size=tuple(args.size))
    print(f'Done: {imgs.shape[0]} images -> {out_dir} (size={tuple(args.size)} RGB)')

if __name__ == '__main__':
    main()