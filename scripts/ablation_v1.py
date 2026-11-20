"""Ablation study of the v1 pipeline on the validation split.

Starting from a tuned setting, each step is switched off one at a time (all
other parameters unchanged) and the change in PSNR / SSIM is measured. This
shows how much each step contributes to the final result.

Step variants (always):
  full              the tuned pipeline
  no_curve          gamma curve switched off
  no_clahe          CLAHE switched off
  no_denoise        denoising switched off
  curve_only        only the curve (no CLAHE, no denoising)
  other_color_space same settings, the other colour space (lab <-> hsv)
Fix variants (only if the config has the fix parameters, i.e. v1_fixed):
  no_fixes          epsilon = 0 and chroma strength = 0 (other params as tuned for v1_fixed)
  only_blotch_fix   blotch fix on (epsilon, target_mean), chroma strength = 0
  only_color_fix    epsilon = 0, chroma strength as tuned
  both_fixes        blotch fix on + chroma strength as tuned
  The blotch-fix setting is the tuned one if the tuned epsilon > 0; otherwise it
  can be given with --blotch-epsilon / --blotch-target-mean (e.g. the best
  epsilon > 0 setting read from the sweep table), so its effect can still be shown.
  v1_original       the original v1 with ITS OWN tuned settings (--original-config), as reference
If a step is already off in the tuned setting, its variant equals "full" and is marked as such.

Output: --out CSV
Usage:
  python scripts/ablation_v1.py                                   # original v1
  python scripts/ablation_v1.py --section v1_fixed --config configs/v1_fixed.yaml \\
      --out results/v1_fixed_ablation_val.csv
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


def with_fixes(cfg, epsilon, strength):
    c = copy.deepcopy(cfg)
    c["curve"]["epsilon"] = epsilon
    c.setdefault("chroma", {})["strength"] = strength
    return c


def make_variants(best, original=None, blotch=None):
    def variant(**switches):
        c = copy.deepcopy(best)
        for step, enabled in switches.items():
            c[step]["enabled"] = enabled
        return c

    other = copy.deepcopy(best)
    other["color_space"] = "hsv" if best["color_space"] == "lab" else "lab"
    variants = [
        ("full", "tuned pipeline", best),
        ("no_curve", "gamma curve off", variant(curve=False)),
        ("no_clahe", "CLAHE off", variant(clahe=False)),
        ("no_denoise", "denoising off", variant(denoise=False)),
        ("curve_only", "only the curve (CLAHE and denoising off)", variant(clahe=False, denoise=False)),
        ("other_color_space", f"{best['color_space']} -> {other['color_space']}", other),
    ]
    eps = best["curve"].get("epsilon")
    strength = best.get("chroma", {}).get("strength")
    if eps is not None and strength is not None:
        # blotch-fix setting: (epsilon, target_mean)
        b_eps, b_t = blotch if blotch else (eps, best["curve"]["target_mean"])

        def blotch_on(cfg):
            c = copy.deepcopy(cfg)
            c["curve"]["target_mean"] = b_t
            return c

        variants += [
            ("no_fixes", "epsilon=0, chroma strength=0 (other params as tuned here)", with_fixes(best, 0.0, 0.0)),
            ("only_blotch_fix", f"epsilon={b_eps}, target_mean={b_t}, chroma strength=0",
             blotch_on(with_fixes(best, b_eps, 0.0))),
            ("only_color_fix", f"epsilon=0, chroma strength={strength}", with_fixes(best, 0.0, strength)),
            ("both_fixes", f"epsilon={b_eps}, target_mean={b_t}, chroma strength={strength}",
             blotch_on(with_fixes(best, b_eps, strength))),
        ]
    if original is not None:
        variants.append(("v1_original", "original v1 with its own tuned settings (reference)", original))
    return variants


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/v1.yaml")
    p.add_argument("--section", default="v1", help="Config section (= method name)")
    p.add_argument("--original-config", default=None,
                   help="Config of the original v1 to add as a reference row (default: configs/v1_original.yaml "
                        "when --section is not v1)")
    p.add_argument("--blotch-epsilon", type=float, default=None, help="epsilon for the blotch-fix variants")
    p.add_argument("--blotch-target-mean", type=float, default=None, help="target_mean for the blotch-fix variants")
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--splits", default="data/splits.json")
    p.add_argument("--out", default="results/v1_ablation_val.csv")
    args = p.parse_args()

    with open(args.config) as f:
        best = yaml.safe_load(f)[args.section]
    original = None
    orig_path = args.original_config or ("configs/v1_original.yaml" if args.section != "v1" else None)
    if orig_path:
        with open(orig_path) as f:
            original = yaml.safe_load(f)["v1"]
    pairs = load_pairs(args.data_root, args.splits, "val")  # val only

    rows = []
    blotch = None
    if args.blotch_epsilon is not None:
        blotch = (args.blotch_epsilon, args.blotch_target_mean or best["curve"]["target_mean"])
    for name, desc, cfg in make_variants(best, original, blotch):
        same = name not in ("full", "v1_original") and cfg == best
        stats = summarize(evaluate(partial(v1_classical.enhance, cfg=cfg), pairs, name))
        rows.append({"variant": name, "description": desc + (" [same as full]" if same else ""), **stats})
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
