"""Tune the gamma and CLAHE baselines on the validation split.

For every parameter value in the grid, the method is run on all val images with
the shared evaluation loop (src/evaluation.py). The value with the highest mean
val PSNR is selected and written into the config file. The test split is never
loaded here.

Outputs:
  results/sweeps/gamma_sweep_val.csv   one row per gamma value
  results/sweeps/clahe_sweep_val.csv   one row per (clip_limit, tile_grid) pair
  configs/baselines.yaml               gamma_tuned and clahe sections updated

Usage:
  python scripts/sweep_baselines.py
  python scripts/sweep_baselines.py --only clahe --append --clip-limits 4 6 8 --tile-grids 2 4
"""
import argparse
import os
import sys
from functools import partial

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation import evaluate, summarize  # noqa: E402
from src.io_utils import load_pairs  # noqa: E402
from src.methods import baselines  # noqa: E402

CONFIG_HEADER = """\
# Baseline method parameters.
# gamma_fixed uses the common display gamma 1/2.2 (no tuning).
# gamma_tuned and clahe are written by scripts/sweep_baselines.py
# (selected on the val split by mean PSNR; full sweep tables in results/sweeps/).
"""


def run_sweep(pairs, func, grid, label):
    """Evaluate func(image, **params) for every params dict in grid; return a DataFrame."""
    rows = []
    for params in grid:
        df = evaluate(partial(func, **params), pairs, method_name=f"{label}{params}")
        stats = summarize(df)
        rows.append({**params, **stats})
        print(f"  {label} {params}: PSNR {stats['psnr_mean']:.3f}  SSIM {stats['ssim_mean']:.4f}")
    return pd.DataFrame(rows)


def best_row(table):
    """Row with the highest mean PSNR (selection criterion)."""
    return table.loc[table["psnr_mean"].idxmax()]


def save_table(new_table, path, key_cols, append):
    """Save a sweep table. With append=True, merge with the existing CSV first
    (a re-run of the same setting replaces the old row), so earlier grids are kept
    and the best setting is chosen among everything tried so far."""
    if append and os.path.exists(path):
        old = pd.read_csv(path)
        table = pd.concat([old, new_table], ignore_index=True)
        table = table.drop_duplicates(subset=key_cols, keep="last")
    else:
        table = new_table
    table = table.sort_values(key_cols).reset_index(drop=True)
    table.to_csv(path, index=False, float_format="%.4f")
    return table


def warn_if_on_edge(table, best, key_cols):
    """Print a warning if the selected value is at the border of the tried range
    (then the true optimum may lie outside the grid)."""
    for col in key_cols:
        values = sorted(table[col].unique().tolist())
        if len(values) > 1 and best[col] in (values[0], values[-1]):
            print(f"  WARNING: best {col}={best[col]} is at the edge of the tried range {values}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gammas", type=float, nargs="+", default=[round(float(g), 2) for g in np.arange(0.15, 0.801, 0.05)])
    p.add_argument("--clip-limits", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    p.add_argument("--tile-grids", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--only", choices=["gamma", "clahe"], default=None, help="Run only one of the two sweeps")
    p.add_argument("--append", action="store_true", help="Merge with the existing sweep CSV instead of replacing it")
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--splits", default="data/splits.json")
    p.add_argument("--config", default="configs/baselines.yaml")
    p.add_argument("--out-dir", default="results/sweeps")
    args = p.parse_args()

    pairs = load_pairs(args.data_root, args.splits, "val")  # val only, never test
    print(f"Loaded {len(pairs)} val pairs")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.config) as f:
        cfg = yaml.safe_load(f) or {}

    # 1) Gamma sweep
    if args.only in (None, "gamma"):
        print(f"Gamma sweep over {args.gammas}")
        new = run_sweep(pairs, baselines.gamma, [{"gamma": g} for g in args.gammas], "gamma")
        table = save_table(new, os.path.join(args.out_dir, "gamma_sweep_val.csv"), ["gamma"], args.append)
        best = best_row(table)
        warn_if_on_edge(table, best, ["gamma"])
        cfg["gamma_tuned"] = {"gamma": float(best["gamma"])}
        print(f"Best gamma: {best['gamma']:.2f}  (val PSNR {best['psnr_mean']:.3f}, SSIM {best['ssim_mean']:.4f})")

    # 2) CLAHE grid sweep
    if args.only in (None, "clahe"):
        grid = [{"clip_limit": c, "tile_grid": t} for c in args.clip_limits for t in args.tile_grids]
        print(f"CLAHE sweep over {len(grid)} settings")
        new = run_sweep(pairs, baselines.clahe, grid, "clahe")
        keys = ["clip_limit", "tile_grid"]
        table = save_table(new, os.path.join(args.out_dir, "clahe_sweep_val.csv"), keys, args.append)
        best = best_row(table)
        warn_if_on_edge(table, best, keys)
        cfg["clahe"] = {"clip_limit": float(best["clip_limit"]), "tile_grid": int(best["tile_grid"])}
        print(
            f"Best CLAHE (among {len(table)} settings tried): clip_limit={best['clip_limit']:.1f}, "
            f"tile_grid={int(best['tile_grid'])}  (val PSNR {best['psnr_mean']:.3f}, SSIM {best['ssim_mean']:.4f})"
        )

    # 3) Write the selected values into the config (other sections are kept)
    with open(args.config, "w") as f:
        f.write(CONFIG_HEADER)
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Config updated: {args.config}")


if __name__ == "__main__":
    main()
