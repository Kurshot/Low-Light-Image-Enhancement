"""Phase 4 figures and the formatted final table for the test split (eval15).

Reads the enhanced images that scripts/evaluate.py already wrote to results/NAME/test/
(nothing is recomputed, so the figures show exactly what was measured) and the
per-image metrics in results/NAME_test_metrics.csv.

Outputs:
  results/figures/test_comparison_{1,2,3}.png
      all 15 test images, 5 per page; columns = input | baselines | three v1 versions | target
  results/figures/test_best_worst.png
      the 3 best and 3 worst test images of the main method (by PSNR);
      columns = input | v1_original | v1_fixed | v1_fixed_blotch | target, plus zoomed crops
      of the window where the main method's error is largest (red box)
  results/figures/test_blackest_regions.png
      the 4 test images with the most exactly-black input pixels, cropped at the window with
      the most black pixels: input (x6 for visibility) | three v1 versions | target
  results/test_table.md
      val and test table, main method marked

Usage:
  python scripts/make_figures.py
"""
import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.io_utils import get_split_files, load_rgb  # noqa: E402
from src.methods import MAIN_METHOD  # noqa: E402

BASELINES = ["identity", "gamma_fixed", "gamma_tuned", "clahe"]
V1_VERSIONS = ["v1_original", "v1_fixed", "v1_fixed_blotch"]
ALL_METHODS = BASELINES + V1_VERSIONS
# identity output == input, so it is not shown as an extra image column
FIGURE_METHODS = ["gamma_fixed", "gamma_tuned", "clahe"] + V1_VERSIONS


def label(method):
    return f"{method} (main)" if method == MAIN_METHOD else method


def max_error_window(out, target, size):
    """Top-left corner (y, x) of the size x size window with the largest mean absolute error."""
    err = np.abs(out - target).mean(axis=2)
    density = cv2.boxFilter(err, -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    h, w = density.shape
    half = size // 2
    valid = density[half : h - half, half : w - half]  # keep the window inside the image
    return np.unravel_index(np.argmax(valid), valid.shape)


def blackest_window(img, size):
    """Top-left corner (y, x) of the size x size window with the most exactly-black pixels."""
    black = (img.max(axis=2) == 0).astype(np.float32)
    density = cv2.boxFilter(black, -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    h, w = density.shape
    half = size // 2
    valid = density[half : h - half, half : w - half]
    return np.unravel_index(np.argmax(valid), valid.shape)


def show(ax, img, title, main=False):
    ax.imshow(np.clip(img, 0, 1))
    ax.set_title(title, fontsize=7, fontweight="bold" if main else "normal")
    ax.set_xticks([])
    ax.set_yticks([])
    if main:  # highlight the main method's column
        for s in ax.spines.values():
            s.set_edgecolor("tab:blue")
            s.set_linewidth(2.5)


def comparison_pages(names, imgs, metrics, out_dir, per_page):
    cols = ["input"] + FIGURE_METHODS + ["target"]
    paths = []
    for page, start in enumerate(range(0, len(names), per_page), 1):
        chunk = names[start : start + per_page]
        fig, axes = plt.subplots(len(chunk), len(cols), figsize=(2.3 * len(cols), 1.75 * len(chunk)))
        axes = np.atleast_2d(axes)
        for r, name in enumerate(chunk):
            for c, col in enumerate(cols):
                if col in ("input", "target"):
                    title = f"{name} {col}" if col == "input" else "target"
                else:
                    m = metrics[col].loc[name]
                    title = f"{label(col)}\n{m['psnr']:.2f} dB / {m['ssim']:.3f}"
                show(axes[r, c], imgs[col][name], title, main=(col == MAIN_METHOD))
        fig.suptitle(f"Test split (eval15), page {page}. Numbers = PSNR / SSIM. "
                     f"Blue frame = main method ({MAIN_METHOD}).", fontsize=9)
        fig.tight_layout()
        path = os.path.join(out_dir, f"test_comparison_{page}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


def best_worst_figure(names, imgs, metrics, out_path, k, crop):
    order = metrics[MAIN_METHOD]["psnr"].sort_values(ascending=False).index.tolist()
    picks = [("best", n) for n in order[:k]] + [("worst", n) for n in order[::-1][:k]]
    full_cols = ["input"] + V1_VERSIONS + ["target"]
    crop_cols = V1_VERSIONS + ["target"]
    ncols = len(full_cols) + len(crop_cols)
    fig, axes = plt.subplots(len(picks), ncols, figsize=(2.2 * ncols, 1.8 * len(picks)))
    for r, (kind, name) in enumerate(picks):
        y, x = max_error_window(imgs[MAIN_METHOD][name], imgs["target"][name], crop)
        for c, col in enumerate(full_cols):
            if col == "input":
                title = f"{kind}: {name} input"
            elif col == "target":
                title = "target"
            else:
                m = metrics[col].loc[name]
                title = f"{label(col)}\n{m['psnr']:.2f} dB / {m['ssim']:.3f}"
            show(axes[r, c], imgs[col][name], title, main=(col == MAIN_METHOD))
            axes[r, c].add_patch(patches.Rectangle((x, y), crop, crop, fill=False, edgecolor="red", linewidth=1))
        for j, col in enumerate(crop_cols):
            show(axes[r, len(full_cols) + j], imgs[col][name][y : y + crop, x : x + crop],
                 f"crop: {label(col)}", main=(col == MAIN_METHOD))
    fig.suptitle(f"Best and worst {k} test images of {MAIN_METHOD} (by PSNR). "
                 f"Red box = {crop}x{crop} window with the largest error of {MAIN_METHOD}.", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return picks


def blackest_regions_figure(names, imgs, metrics, out_path, n_images, crop):
    """Where the blotch artefact appears: crops of the blackest input regions."""
    black_pct = {n: (imgs["input"][n].max(axis=2) == 0).mean() * 100 for n in names}
    picks = sorted(names, key=black_pct.get, reverse=True)[:n_images]
    cols = ["input"] + V1_VERSIONS + ["target"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.4 * len(cols), 2.5 * len(picks)))
    for r, name in enumerate(picks):
        y, x = blackest_window(imgs["input"][name], crop)
        for c, col in enumerate(cols):
            img = imgs[col][name] * (6.0 if col == "input" else 1.0)
            if col == "input":
                title = f"{name} input x6 ({black_pct[name]:.1f}% black)"
            elif col == "target":
                title = "target"
            else:
                m = metrics[col].loc[name]
                title = f"{label(col)}\n{m['psnr']:.2f} dB / {m['ssim']:.3f} (whole image)"
            show(axes[r, c], img[y : y + crop, x : x + crop], title, main=(col == MAIN_METHOD))
    fig.suptitle(f"Test images with the most exactly-black input pixels: {crop}x{crop} crop at the blackest window",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return picks


def write_table(results_dir, out_path):
    val = pd.read_csv(os.path.join(results_dir, "summary_val.csv")).set_index("method")
    test = pd.read_csv(os.path.join(results_dir, "summary_test.csv")).set_index("method")
    lines = [
        "# Final table (Phase 4: baselines and v1)",
        "",
        f"Main method: **{MAIN_METHOD}** (chosen for visual quality, not for PSNR; see PROGRESS.md).",
        "All settings were fixed on val (50 images) before the single test run (eval15, 15 images).",
        "",
        "| method | val PSNR (dB) | val SSIM | test PSNR (dB) | test SSIM | ms/image (test) |",
        "|---|---|---|---|---|---|",
    ]
    for m in ALL_METHODS:
        v, t = val.loc[m], test.loc[m]
        name = f"**{m} (main)**" if m == MAIN_METHOD else m
        lines.append(
            f"| {name} | {v.psnr_mean:.2f} ± {v.psnr_std:.2f} | {v.ssim_mean:.3f} ± {v.ssim_std:.3f} "
            f"| {t.psnr_mean:.2f} ± {t.psnr_std:.2f} | {t.ssim_mean:.3f} ± {t.ssim_std:.3f} | {t.time_ms_mean:.1f} |"
        )
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--splits", default="data/splits.json")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--per-page", type=int, default=5)
    p.add_argument("--k", type=int, default=3, help="Number of best / worst images")
    p.add_argument("--crop", type=int, default=96, help="Crop window size in pixels")
    args = p.parse_args()

    names = get_split_files(args.splits, "test")
    test_dir = os.path.join(args.data_root, "eval15")
    imgs = {
        "input": {n: load_rgb(os.path.join(test_dir, "low", n)) for n in names},
        "target": {n: load_rgb(os.path.join(test_dir, "high", n)) for n in names},
    }
    metrics = {}
    for m in FIGURE_METHODS:
        imgs[m] = {n: load_rgb(os.path.join(args.results_dir, m, "test", n)) for n in names}
        metrics[m] = pd.read_csv(os.path.join(args.results_dir, f"{m}_test_metrics.csv")).set_index("image")

    out_dir = os.path.join(args.results_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    for path in comparison_pages(names, imgs, metrics, out_dir, args.per_page):
        print(f"Saved {path}")
    bw_path = os.path.join(out_dir, "test_best_worst.png")
    picks = best_worst_figure(names, imgs, metrics, bw_path, args.k, args.crop)
    print(f"Saved {bw_path}: " + ", ".join(f"{kind} {n}" for kind, n in picks))
    br_path = os.path.join(out_dir, "test_blackest_regions.png")
    picks = blackest_regions_figure(names, imgs, metrics, br_path, 4, 120)
    print(f"Saved {br_path}: " + ", ".join(picks))
    table_path = os.path.join(args.results_dir, "test_table.md")
    write_table(args.results_dir, table_path)
    print(f"Saved {table_path}")


if __name__ == "__main__":
    main()
