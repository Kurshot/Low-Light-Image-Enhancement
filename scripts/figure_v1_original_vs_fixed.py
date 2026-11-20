"""Side-by-side figure: v1_original vs v1_fixed on 4 validation images.

Image choice (fixed rule, decided before looking at the results):
  - the 2 val images with the largest fraction of exactly-black input pixels
    (where the black-blotch problem is worst), and
  - 2 more val images drawn at random (seed) from the rest (typical cases).
Columns: input | v1_original | v1_fixed | [v1_fixed + blotch fix] | target | zoomed crops.
The optional "v1_fixed + blotch fix" column (--blotch-epsilon, --blotch-target-mean)
is computed on the fly; it shows the blotch fix when the tuned epsilon is 0.
The crop is the window with the most exactly-black input pixels; it is marked
with a rectangle on the full-size images. Crops are shown with nearest-neighbour
interpolation so individual pixels stay visible.

Reads the enhanced images written by evaluate.py:
  results/archive/v1_original/v1/val/   (frozen original v1 outputs)
  results/v1_fixed/val/                 (python scripts/evaluate.py --method v1_fixed --split val)

Usage:
  python scripts/figure_v1_original_vs_fixed.py
"""
import argparse
import os
import random
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.io_utils import load_pairs, load_rgb  # noqa: E402
from src.methods import v1_classical  # noqa: E402
from src.metrics import psnr, ssim  # noqa: E402


def black_mask(img):
    """Pixels where all three channels are exactly 0."""
    return (img.max(axis=2) == 0).astype(np.float32)


def blackest_window(img, size):
    """Top-left corner (y, x) of the size x size window with the most black pixels."""
    density = cv2.boxFilter(black_mask(img), -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    h, w = density.shape
    half = size // 2
    valid = density[half : h - half, half : w - half]  # keep the window inside the image
    cy, cx = np.unravel_index(np.argmax(valid), valid.shape)
    return cy, cx  # == centre - half, i.e. the top-left corner


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--splits", default="data/splits.json")
    p.add_argument("--original-dir", default="results/archive/v1_original/v1/val")
    p.add_argument("--original-metrics", default="results/archive/v1_original/v1_val_metrics.csv")
    p.add_argument("--fixed-dir", default="results/v1_fixed/val")
    p.add_argument("--fixed-metrics", default="results/v1_fixed_val_metrics.csv")
    p.add_argument("--fixed-config", default="configs/v1_fixed.yaml")
    p.add_argument("--blotch-epsilon", type=float, default=None, help="Add a column with this epsilon")
    p.add_argument("--blotch-target-mean", type=float, default=None, help="target_mean for that column")
    p.add_argument("--crop", type=int, default=100, help="Crop window size in pixels")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/figures/v1_original_vs_fixed.png")
    args = p.parse_args()

    pairs = {n: (low, high) for n, low, high in load_pairs(args.data_root, args.splits, "val")}
    black_frac = {n: black_mask(low).mean() for n, (low, _) in pairs.items()}
    by_black = sorted(black_frac, key=black_frac.get, reverse=True)
    chosen = by_black[:2]
    rest = sorted(set(pairs) - set(chosen))
    chosen += random.Random(args.seed).sample(rest, 2)
    print("Images:", ", ".join(f"{n} (black input pixels {black_frac[n]:.1%})" for n in chosen))

    m_orig = pd.read_csv(args.original_metrics).set_index("image")
    m_fix = pd.read_csv(args.fixed_metrics).set_index("image")

    blotch_cfg = None
    if args.blotch_epsilon is not None:
        import yaml

        with open(args.fixed_config) as f:
            blotch_cfg = yaml.safe_load(f)["v1_fixed"]
        blotch_cfg["curve"]["epsilon"] = args.blotch_epsilon
        if args.blotch_target_mean is not None:
            blotch_cfg["curve"]["target_mean"] = args.blotch_target_mean
        b_label = f"+ blotch fix (eps={args.blotch_epsilon})"

    full_cols = ["input", "v1_original", "v1_fixed"] + ([b_label] if blotch_cfg else []) + ["target"]
    crop_cols = ["v1_original", "v1_fixed"] + ([b_label] if blotch_cfg else []) + ["target"]
    n_cols = len(full_cols) + len(crop_cols)
    fig, axes = plt.subplots(len(chosen), n_cols, figsize=(2.9 * n_cols, 2.35 * len(chosen)))
    for r, name in enumerate(chosen):
        low, high = pairs[name]
        orig = load_rgb(os.path.join(args.original_dir, name))
        fixed = load_rgb(os.path.join(args.fixed_dir, name))
        y, x = blackest_window(low, args.crop)
        s = args.crop
        crop = lambda im: im[y : y + s, x : x + s]  # noqa: E731
        full = [low, orig, fixed]
        titles = [
            f"{name} input",
            f"v1_original {m_orig.loc[name, 'psnr']:.2f} dB / {m_orig.loc[name, 'ssim']:.3f}",
            f"v1_fixed {m_fix.loc[name, 'psnr']:.2f} dB / {m_fix.loc[name, 'ssim']:.3f}",
        ]
        if blotch_cfg:
            b = v1_classical.enhance(low, blotch_cfg)
            full.append(b)
            titles.append(f"{b_label}\n{psnr(b, high):.2f} dB / {ssim(b, high):.3f}")
        full.append(high)
        titles.append("target")
        for c, (im, t) in enumerate(zip(full, titles)):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_title(t, fontsize=7)
            ax.add_patch(patches.Rectangle((x, y), s, s, fill=False, edgecolor="red", linewidth=1))
        for c, (im, t) in enumerate(zip(full[1:], crop_cols), start=len(full)):
            axes[r, c].imshow(crop(im), interpolation="nearest")
            axes[r, c].set_title("crop: " + t, fontsize=7)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle("v1_original vs v1_fixed (val). Red box = region with the most exactly-black input pixels; "
                 "numbers = PSNR / SSIM", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=90)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
