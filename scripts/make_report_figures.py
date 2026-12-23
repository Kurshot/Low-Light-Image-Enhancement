"""Compact figures for the interim report (report/figures/).

Reads only images that were already produced and measured by scripts/evaluate.py
(results/NAME/SPLIT/*.png); nothing is recomputed.

Outputs:
  report/figures/qualitative_test.png
      3 test images (best / median / worst of the main method by PSNR):
      input | gamma_tuned | clahe | v1_original | v1_fixed | v1_fixed_blotch | target
  report/figures/blotch_crops.png
      crops at the window with the most exactly-black input pixels, for one val image
      (val 522, blotches on a genuinely black object) and two test images (55, 778):
      input x6 | v1_original | v1_fixed | v1_fixed_blotch | target

Usage:
  python scripts/make_report_figures.py
"""
import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.io_utils import load_rgb  # noqa: E402
from src.methods import MAIN_METHOD  # noqa: E402

SPLIT_FOLDERS = {"val": "our485", "test": "eval15"}
QUAL_METHODS = ["gamma_tuned", "clahe", "v1_original", "v1_fixed", "v1_fixed_blotch"]
V1_VERSIONS = ["v1_original", "v1_fixed", "v1_fixed_blotch"]


def blackest_window(img, size):
    """Top-left corner (y, x) of the size x size window with the most exactly-black pixels."""
    black = (img.max(axis=2) == 0).astype(np.float32)
    density = cv2.boxFilter(black, -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    h, w = density.shape
    half = size // 2
    valid = density[half : h - half, half : w - half]
    return np.unravel_index(np.argmax(valid), valid.shape)


# Names used in the report text (method registry name -> display name)
DISPLAY = {
    "gamma_tuned": "Gamma (tuned)",
    "clahe": "CLAHE",
    "v1_original": "v1-Base",
    "v1_fixed": "v1-C",
    "v1_fixed_blotch": "v1-CB",
}


def short(method):
    name = DISPLAY.get(method, method)
    return f"{name} (main)" if method == MAIN_METHOD else name


def img_id(name):
    return "#" + os.path.splitext(name)[0]


def show(ax, img, title, main=False):
    ax.imshow(np.clip(img, 0, 1))
    ax.set_title(title, fontsize=5.8, fontweight="bold" if main else "normal", pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("tab:blue" if main else "black")
        s.set_linewidth(1.8 if main else 0.5)


def load(results_dir, data_root, split, method, name):
    if method in ("low", "high"):
        return load_rgb(os.path.join(data_root, SPLIT_FOLDERS[split], method, name))
    return load_rgb(os.path.join(results_dir, method, split, name))


def metrics(results_dir, method, split):
    return pd.read_csv(os.path.join(results_dir, f"{method}_{split}_metrics.csv")).set_index("image")


def qualitative(results_dir, data_root, out_path):
    main = metrics(results_dir, MAIN_METHOD, "test")["psnr"].sort_values(ascending=False)
    picks = [("best", main.index[0]), ("median", main.index[len(main) // 2]), ("worst", main.index[-1])]
    cols = ["low"] + QUAL_METHODS + ["high"]
    m = {k: metrics(results_dir, k, "test") for k in QUAL_METHODS}
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(7.2, 1.02 * len(picks)))
    for r, (kind, name) in enumerate(picks):
        for c, col in enumerate(cols):
            img = load(results_dir, data_root, "test", col, name)
            if col == "low":
                title = f"Input ({img_id(name)}, {kind})"
            elif col == "high":
                title = "Target"
            else:
                title = f"{short(col)}\n{m[col].loc[name, 'psnr']:.2f} dB / {m[col].loc[name, 'ssim']:.3f}"
            show(axes[r, c], img, title, main=(col == MAIN_METHOD))
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return picks


def blotch(results_dir, data_root, out_path, crop):
    picks = [("val", "522.png"), ("test", "55.png"), ("test", "778.png")]
    cols = ["low"] + V1_VERSIONS + ["high"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(6.0, 1.42 * len(picks) + 0.1))
    for r, (split, name) in enumerate(picks):
        inp = load(results_dir, data_root, split, "low", name)
        y, x = blackest_window(inp, crop)
        black_pct = (inp.max(axis=2) == 0).mean() * 100
        for c, col in enumerate(cols):
            img = inp * 6.0 if col == "low" else load(results_dir, data_root, split, col, name)
            if col == "low":
                title = f"{split} {img_id(name)}, input x6\n({black_pct:.1f}% black pixels)"
            elif col == "high":
                title = "Target"
            else:
                mm = metrics(results_dir, col, split).loc[name]
                title = f"{short(col)}\n{mm['psnr']:.2f} dB / {mm['ssim']:.3f}"
            show(axes[r, c], img[y : y + crop, x : x + crop], title, main=(col == MAIN_METHOD))
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out-dir", default="report/figures")
    p.add_argument("--crop", type=int, default=120)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    q = os.path.join(args.out_dir, "qualitative_test.png")
    picks = qualitative(args.results_dir, args.data_root, q)
    print(f"Saved {q}: " + ", ".join(f"{k} {n}" for k, n in picks))
    b = os.path.join(args.out_dir, "blotch_crops.png")
    blotch(args.results_dir, args.data_root, b, args.crop)
    print(f"Saved {b}")


if __name__ == "__main__":
    main()
