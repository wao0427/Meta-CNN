#!/usr/bin/env python3
"""
Create a validation subset from TestDB by sampling a fixed ratio per sub-dataset.
Usage:
  python prepare_val_split.py \
      --test_root /home/yantao/work2025/Meta-CNN/datasets/TestDB \
      --output_dir /home/yantao/work2025/Meta-CNN/datasets/TestDB_val_split \
      --ratio 0.33 \
      --seed 42

By default this script creates symlinks to avoid duplicating data.
Use --copy to physically copy files instead.
"""

import argparse
import os
import random
import shutil
from pathlib import Path


IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def parse_args():
    parser = argparse.ArgumentParser(description="Create val split from TestDB.")
    parser.add_argument('--test_root', required=True,
                        help='Root directory containing sub-datasets (each with images/ & masks/).')
    parser.add_argument('--output_dir', required=True,
                        help='Directory to store the sampled validation subset.')
    parser.add_argument('--ratio', type=float, default=0.33,
                        help='Fraction of samples to pick per sub-dataset (default: 0.33).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible sampling.')
    parser.add_argument('--copy', action='store_true',
                        help='Copy files instead of creating symlinks.')
    parser.add_argument('--clean', action='store_true',
                        help='If set, remove output_dir before creating the split.')
    return parser.parse_args()


def is_image_file(name: str) -> bool:
    return Path(name).suffix.lower() in IMG_EXTS


def prepare_split(test_root: Path, output_dir: Path, ratio: float, seed: int, copy: bool, clean: bool):
    if clean and output_dir.exists():
        print(f'[Info] Removing existing output_dir: {output_dir}')
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    stats = []

    for subdir in sorted(test_root.iterdir()):
        img_dir = subdir / 'images'
        mask_dir = subdir / 'masks'
        if not img_dir.is_dir() or not mask_dir.is_dir():
            continue

        files = sorted([f for f in os.listdir(img_dir) if is_image_file(f)])
        if not files:
            continue

        rng.shuffle(files)
        pick = max(1, int(len(files) * ratio))
        selected = files[:pick]

        out_img_dir = output_dir / subdir.name / 'images'
        out_mask_dir = output_dir / subdir.name / 'masks'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir.mkdir(parents=True, exist_ok=True)

        for fname in selected:
            src_img = img_dir / fname
            src_mask = mask_dir / fname
            if not src_mask.exists():
                raise FileNotFoundError(f'Mask not found for {src_mask}')

            dst_img = out_img_dir / fname
            dst_mask = out_mask_dir / fname

            if dst_img.exists():
                dst_img.unlink()
            if dst_mask.exists():
                dst_mask.unlink()

            if copy:
                shutil.copy2(src_img, dst_img)
                shutil.copy2(src_mask, dst_mask)
            else:
                os.symlink(src_img, dst_img)
                os.symlink(src_mask, dst_mask)

        stats.append((subdir.name, len(files), pick))
        print(f'[Split] {subdir.name}: total {len(files)}, selected {pick}')

    if not stats:
        raise RuntimeError(f'No valid sub-datasets found under {test_root}')

    print('\nSummary:')
    for name, total, pick in stats:
        print(f'  {name}: {pick}/{total} ({pick/total:.2%})')
    print(f'\nValidation subset created at: {output_dir}')


def main():
    args = parse_args()
    test_root = Path(args.test_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not test_root.exists():
        raise FileNotFoundError(f'test_root not found: {test_root}')
    if args.ratio <= 0 or args.ratio > 1:
        raise ValueError('ratio must be in (0, 1]')

    prepare_split(
        test_root=test_root,
        output_dir=output_dir,
        ratio=args.ratio,
        seed=args.seed,
        copy=args.copy,
        clean=args.clean,
    )


if __name__ == '__main__':
    main()




