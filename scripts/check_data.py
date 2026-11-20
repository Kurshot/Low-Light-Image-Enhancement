"""Sanity-check that the LOL dataset is in place and is read correctly.

What it does:
  1. Counts files in our485 (train) and eval15 (test).
  2. Verifies every 'low' image has a 'high' partner with the same file name.
  3. Checks every image's size (expected: 600x400, 3 channels).
  4. Plots a few training pairs side by side and saves them as a PNG.

Note: the *content* of the test set (eval15) is never visualised here; only its
file count and image size are checked. This keeps us from (even accidentally)
tuning anything by looking at the test set (ROADMAP rule 4).

Usage:
  python scripts/check_data.py --data-root data/LOL --out results/data_check.png
"""
import argparse
import os
import random
import sys

import cv2
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend: we only save figures to files
import matplotlib.pyplot as plt


def list_pngs(folder):
    """Return the sorted list of .png file names in a folder."""
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))


def read_rgb(path):
    """Read an image and convert it to RGB order (OpenCV reads BGR by default)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def check_subset(root, name, expected_count, expected_hw):
    """Check one subset (our485 or eval15); return a list of problems found."""
    problems = []
    low_dir = os.path.join(root, name, "low")
    high_dir = os.path.join(root, name, "high")
    low, high = list_pngs(low_dir), list_pngs(high_dir)

    print(f"[{name}] low: {len(low)}  high: {len(high)}  (expected: {expected_count})")
    if len(low) != expected_count or len(high) != expected_count:
        problems.append(f"{name}: unexpected number of files")

    # Pairing check: every dark image must have a bright partner with the same name
    only_low, only_high = set(low) - set(high), set(high) - set(low)
    if only_low or only_high:
        problems.append(
            f"{name}: unpaired files: in low {sorted(only_low)[:5]}, in high {sorted(only_high)[:5]}"
        )
    else:
        print(f"[{name}] all low/high file names match one-to-one")

    # Size check: (height, width, channels)
    shapes = {}
    for sub, files in (("low", low), ("high", high)):
        for f in files:
            shape = read_rgb(os.path.join(root, name, sub, f)).shape
            shapes[shape] = shapes.get(shape, 0) + 1
    print(f"[{name}] image shapes found (H, W, C): {shapes}")
    expected_shape = (expected_hw[0], expected_hw[1], 3)
    if set(shapes) != {expected_shape}:
        problems.append(f"{name}: unexpected image shapes: {shapes}")
    return problems, low


def plot_pairs(root, files, n, seed, out_path):
    """Plot n randomly chosen (fixed seed) training pairs as low | high rows."""
    rng = random.Random(seed)
    chosen = sorted(rng.sample(files, n))
    fig, axes = plt.subplots(n, 2, figsize=(9, 3 * n))
    for i, f in enumerate(chosen):
        low = read_rgb(os.path.join(root, "our485", "low", f))
        high = read_rgb(os.path.join(root, "our485", "high", f))
        # Mean brightness in [0,1]: confirms numerically how dark 'low' really is
        for j, (img, tag) in enumerate(((low, "low"), (high, "high"))):
            axes[i, j].imshow(img)
            axes[i, j].set_title(f"{f} — {tag} (mean brightness {img.mean() / 255:.3f})", fontsize=9)
            axes[i, j].axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=80)
    print(f"Saved pair figure: {out_path}  (samples: {chosen})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--out", default="results/data_check.png")
    p.add_argument("--n-pairs", type=int, default=4, help="Number of pairs to plot")
    p.add_argument("--height", type=int, default=400, help="Expected image height")
    p.add_argument("--width", type=int, default=600, help="Expected image width")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    hw = (args.height, args.width)
    problems_train, train_files = check_subset(args.data_root, "our485", 485, hw)
    problems_test, _ = check_subset(args.data_root, "eval15", 15, hw)
    plot_pairs(args.data_root, train_files, args.n_pairs, args.seed, args.out)

    problems = problems_train + problems_test
    if problems:
        print("\nPROBLEMS:")
        for pr in problems:
            print(" -", pr)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
