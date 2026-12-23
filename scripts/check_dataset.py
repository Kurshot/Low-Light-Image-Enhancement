"""Phase 5 check: are the training crops of low and high aligned?

Three checks:
  1. Same-image test: feed the SAME image as low and as high. If crop window and
     augmentation are shared, every returned pair must be bit-identical.
  2. Shift test: for real (low, high) crops, compare the edge maps of the
     brightened low crop and the high crop at offset (0, 0) and at shifted
     offsets. Aligned crops must match best at offset (0, 0).
  3. Visual check: one training batch drawn as low | high pairs ->
     results/figures/v2_batch_check.png (low is brightened for display only).

Usage: python scripts/check_dataset.py
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.dataset import FullImageDataset, PairedCropDataset, load_split_uint8  # noqa: E402


def edge_map(img):
    """Gradient magnitude of the gray image (3, H, W) -> (H, W), normalized; insensitive to brightness."""
    g = img.mean(0)
    gy, gx = torch.zeros_like(g), torch.zeros_like(g)
    gy[1:-1] = g[2:] - g[:-2]
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    m = torch.sqrt(gx ** 2 + gy ** 2)
    return (m - m.mean()) / (m.std() + 1e-8)


def shift_scores(low, high, max_shift=4):
    """Correlation of edge maps for every (dy, dx) shift of the high crop relative to low."""
    low_vis = low.clamp(0, 1) ** 0.25  # brighten so that edges become visible
    e_low, e_high = edge_map(low_vis), edge_map(high)
    m = max_shift
    core = e_low[m:-m, m:-m]
    scores = {}
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            shifted = e_high[m + dy:e_high.shape[0] - m + dy, m + dx:e_high.shape[1] - m + dx]
            scores[(dy, dx)] = float((core * shifted).mean())
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/LOL")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--out", default="results/figures/v2_batch_check.png")
    args = ap.parse_args()
    torch.manual_seed(0)

    names, lows, highs = load_split_uint8(args.data_root, args.splits, "train")
    print(f"Loaded {len(names)} train pairs, image size {lows[0].shape}")

    # ---- 1. Same-image test
    same = PairedCropDataset(None, None, crop_size=args.crop_size, crops_per_image=50, pairs=(names, lows, lows))
    ok = all(torch.equal(*same[i]) for i in range(len(same)))
    print(f"[1] same-image test over {len(same)} augmented crops: {'PASS' if ok else 'FAIL'}")
    same_full = PairedCropDataset(None, None, crop_size="full", crops_per_image=4, pairs=(names, lows, lows))
    shapes = set()
    ok_full = True
    for i in range(len(same_full)):
        a, b = same_full[i]
        ok_full &= torch.equal(a, b)
        shapes.add(tuple(a.shape))
    print(f"[1b] same-image test, crop_size='full', {len(same_full)} augmented images: "
          f"{'PASS' if ok_full else 'FAIL'}; output shapes {sorted(shapes)}")

    # ---- 2. Shift test on real pairs (no augmentation, so offsets are in image coordinates)
    real = PairedCropDataset(None, None, crop_size=args.crop_size, crops_per_image=1, augment=False,
                             pairs=(names, lows, highs))
    n_test, best_at_zero = 200, 0
    gains = []
    for i in range(n_test):
        low, high = real[i]
        s = shift_scores(low, high)
        best = max(s, key=s.get)
        best_at_zero += best == (0, 0)
        others = [v for k, v in s.items() if k != (0, 0)]
        gains.append(s[(0, 0)] - max(others))
    print(f"[2] shift test: best match at offset (0, 0) in {best_at_zero}/{n_test} crops "
          f"(median margin over best shifted offset: {np.median(gains):.3f})")

    # ---- 3. Visual check of one augmented batch
    train = PairedCropDataset(None, None, crop_size=args.crop_size, pairs=(names, lows, highs))
    low_b, high_b = next(iter(DataLoader(train, batch_size=8, shuffle=True)))
    print(f"[3] batch shapes: low {tuple(low_b.shape)}, high {tuple(high_b.shape)}, "
          f"dtype {low_b.dtype}, range [{float(low_b.min()):.3f}, {float(high_b.max()):.3f}]")
    fig, axes = plt.subplots(4, 4, figsize=(10, 10.6))
    for k in range(8):
        r, c = k // 2, (k % 2) * 2
        axes[r, c].imshow((low_b[k].permute(1, 2, 0).numpy() ** 0.4).clip(0, 1))
        axes[r, c + 1].imshow(high_b[k].permute(1, 2, 0).numpy())
        axes[r, c].set_title(f"#{k} low (brightened for display)", fontsize=8)
        axes[r, c + 1].set_title(f"#{k} high (target)", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"One training batch: aligned random {args.crop_size}x{args.crop_size} crops with flips/rotations",
                 fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"    saved {args.out}")

    # ---- Validation dataset sanity
    val = FullImageDataset(args.data_root, args.splits, "val")
    v_low, v_high = val[0]
    print(f"Validation: {len(val)} full images, sample shape {tuple(v_low.shape)}")
    print(f"Train epoch length (crops_per_image=8): {len(train)} crops")


if __name__ == "__main__":
    main()
