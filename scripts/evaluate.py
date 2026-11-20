"""Evaluate one enhancement method on a split with the shared evaluation loop.

Outputs (for --method NAME --split SPLIT):
  results/NAME/SPLIT/*.png           enhanced images (not tracked by git)
  results/NAME_SPLIT_metrics.csv     per-image PSNR / SSIM / runtime
  results/summary_SPLIT.csv          one row per method (mean/std); a re-run replaces that method's row
and prints the mean scores to the console.

The test split (eval15) is locked behind --allow-test: it must be used only once,
for the final comparison (ROADMAP rule 4).

Usage:
  python scripts/evaluate.py --method gamma_tuned --split val
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation import evaluate, summarize  # noqa: E402
from src.io_utils import load_pairs  # noqa: E402
from src.methods import available_methods, build_method  # noqa: E402


def update_summary(summary_path, row):
    """Insert or replace the row of this method in the summary table."""
    if os.path.exists(summary_path):
        table = pd.read_csv(summary_path)
        table = table[table["method"] != row["method"]]
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    else:
        table = pd.DataFrame([row])
    table.to_csv(summary_path, index=False, float_format="%.4f")
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=available_methods())
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--config", default=None, help="YAML config (default: the method's default config)")
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--splits", default="data/splits.json")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--no-save-images", action="store_true", help="Only compute metrics")
    p.add_argument("--allow-test", action="store_true", help="Required to evaluate on the test split")
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        sys.exit("Refusing to evaluate on the test split without --allow-test (use it only for the final run).")

    enhance, params = build_method(args.method, args.config)
    pairs = load_pairs(args.data_root, args.splits, args.split)
    save_dir = None if args.no_save_images else os.path.join(args.results_dir, args.method, args.split)

    print(f"Method: {args.method}  params: {params}  split: {args.split} ({len(pairs)} images)")
    df = evaluate(enhance, pairs, method_name=args.method, save_dir=save_dir)

    os.makedirs(args.results_dir, exist_ok=True)
    per_image_path = os.path.join(args.results_dir, f"{args.method}_{args.split}_metrics.csv")
    df.to_csv(per_image_path, index=False, float_format="%.4f")

    stats = summarize(df)
    row = {"method": args.method, "params": json.dumps(params), **stats}
    table = update_summary(os.path.join(args.results_dir, f"summary_{args.split}.csv"), row)

    print(
        f"PSNR {stats['psnr_mean']:.3f} ± {stats['psnr_std']:.3f} dB | "
        f"SSIM {stats['ssim_mean']:.4f} ± {stats['ssim_std']:.4f} | "
        f"{stats['time_ms_mean']:.2f} ms/image"
    )
    print(f"Per-image metrics: {per_image_path}")
    print(f"Summary table ({len(table)} methods): {os.path.join(args.results_dir, f'summary_{args.split}.csv')}")


if __name__ == "__main__":
    main()
