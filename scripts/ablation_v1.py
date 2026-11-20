"""Ablation study of the v1 pipeline on the validation split.

Starting from the tuned setting in configs/v1.yaml, each step is switched off one
at a time (all other parameters unchanged) and the change in PSNR / SSIM is
measured. This shows how much each step contributes to the final result.

Variants:
  full              the tuned pipeline
  no_curve          gamma curve switched off
  no_clahe          CLAHE switched off
  no_denoise        denoising switched off
  curve_only        only the curve (no CLAHE, no denoising)
  other_color_space same settings, the other colour space (lab <-> hsv)
If a step is already off in the tuned setting, its "no_*" variant equals "full"
and is marked as such.

Output: results/v1_ablation_val.csv
Usage:  python scripts/ablation_v1.py
"""
import argparse
import copy
import os
import sys
from functools import partial

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation import evaluate, summarize  # noqa: E402
from src.io_utils import load_pairs  # noqa: E402
from src.methods import v1_classical  # noqa: E402


def make_variants(best):
    def variant(**switches):
        c = copy.deepcopy(best)
        for step, enabled in switches.items():
            c[step]["enabled"] = enabled
        return c

    other = copy.deepcopy(best)
    other["color_space"] = "hsv" if best["color_space"] == "lab" else "lab"
    return [
        ("full", "tuned pipeline", best),
        ("no_curve", "gamma curve off", variant(curve=False)),
        ("no_clahe", "CLAHE off", variant(clahe=False)),
        ("no_denoise", "denoising off", variant(denoise=False)),
        ("curve_only", "only the curve (CLAHE and denoising off)", variant(clahe=False, denoise=False)),
        ("other_color_space", f"{best['color_space']} -> {other['color_space']}", other),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/v1.yaml")
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--splits", default="data/splits.json")
    p.add_argument("--out", default="results/v1_ablation_val.csv")
    args = p.parse_args()

    with open(args.config) as f:
        best = yaml.safe_load(f)["v1"]
    pairs = load_pairs(args.data_root, args.splits, "val")  # val only

    rows = []
    for name, desc, cfg in make_variants(best):
        same = name != "full" and cfg == best
        stats = summarize(evaluate(partial(v1_classical.enhance, cfg=cfg), pairs, name))
        rows.append({"variant": name, "description": desc + (" [same as full: step already off]" if same else ""), **stats})
        print(f"{name:18s} PSNR {stats['psnr_mean']:.3f}  SSIM {stats['ssim_mean']:.4f}  {stats['time_ms_mean']:.1f} ms")

    table = pd.DataFrame(rows)
    full = table.loc[table["variant"] == "full"].iloc[0]
    table["delta_psnr"] = table["psnr_mean"] - full["psnr_mean"]
    table["delta_ssim"] = table["ssim_mean"] - full["ssim_mean"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
