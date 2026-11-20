"""Tune the v1 classical pipeline on the validation split (coordinate search).

Searching every combination of every step would mean thousands of settings, so the
steps are tuned one after another ("coordinate search"):
  stage 'curve'   : colour space x (fixed gamma values + auto target means)
  stage 'clahe'   : off, or clip_limit x tile_grid
  stage 'denoise' : off, or {nlm, bilateral} x {pre, post} x strength
  stage 'epsilon' : curve offset epsilon (black-blotch fix; 0 = original curve)
  stage 'chroma'  : chroma gain strength (colour fix, Lab only; 0 = off)
Which stages run, and in which order, is set by `stages` in the grid file.
While one stage is tuned, the other steps stay at their current best setting.
Then a new pass starts (e.g. the best gamma may move once CLAHE is switched on).
The search stops when a full pass changes nothing, or after max_passes.
Limitation: coordinate search does not guarantee the global optimum.

Selection: highest mean val PSNR. The test split is never loaded.

Inputs:  --config (starting point; section --section), --grid (search grid)
Outputs: --out CSV (every setting evaluated); --config overwritten with the best setting

Usage:
  python scripts/sweep_v1.py                      # original v1 (configs/v1.yaml)
  python scripts/sweep_v1.py --section v1_fixed --config configs/v1_fixed.yaml \
      --grid configs/v1_fixed_sweep.yaml --out results/sweeps/v1_fixed_sweep_val.csv
"""
import argparse
import copy
import json
import os
import sys
import time

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from functools import partial  # noqa: E402

from src.evaluation import ParallelEvaluator  # noqa: E402
from src.io_utils import load_pairs  # noqa: E402
from src.methods import v1_classical  # noqa: E402

CONFIG_HEADER = """\
# v1 classical pipeline settings ({section}), written by scripts/sweep_v1.py
# (coordinate search on the val split, selected by mean PSNR;
#  every evaluated setting is listed in the sweep CSV).
"""


# ---------------------------------------------------------------- candidate generators
def curve_candidates(cur, grid):
    """Every (colour space, curve variant) combination, other steps unchanged."""
    out = []
    for space in grid["color_spaces"]:
        for g in grid["fixed_gammas"]:
            c = copy.deepcopy(cur)
            c["color_space"] = space
            c["curve"].update(enabled=True, mode="fixed", gamma=float(g))
            out.append(c)
        for t in grid["auto_target_means"]:
            c = copy.deepcopy(cur)
            c["color_space"] = space
            c["curve"].update(enabled=True, mode="auto", target_mean=float(t))
            out.append(c)
    return out


def clahe_candidates(cur, grid):
    off = copy.deepcopy(cur)
    off["clahe"]["enabled"] = False
    out = [off]
    for clip in grid["clip_limits"]:
        for tile in grid["tile_grids"]:
            c = copy.deepcopy(cur)
            c["clahe"].update(enabled=True, clip_limit=float(clip), tile_grid=int(tile))
            out.append(c)
    return out


def denoise_candidates(cur, grid):
    off = copy.deepcopy(cur)
    off["denoise"]["enabled"] = False
    out = [off]
    for pos in ("pre", "post"):
        for h in grid["nlm"][f"{pos}_h"]:
            c = copy.deepcopy(cur)
            c["denoise"].update(enabled=True, method="nlm", position=pos, h=float(h))
            out.append(c)
        for s in grid["bilateral"][f"{pos}_sigma_color"]:
            c = copy.deepcopy(cur)
            c["denoise"].update(enabled=True, method="bilateral", position=pos, sigma_color=float(s))
            out.append(c)
    return out


def epsilon_candidates(cur, grid):
    """epsilon values; if `joint_target_means` is given, epsilon x auto target_mean jointly.

    A larger epsilon makes the curve less steep near black, so the whole image gets
    darker. Searched alone (target_mean fixed), epsilon is penalised for that global
    darkening rather than judged on the blotches; searching it jointly with
    target_mean lets the brightness loss be compensated.
    """
    targets = grid.get("joint_target_means") or [None]
    out = []
    for e in grid["epsilons"]:
        for t in targets:
            c = copy.deepcopy(cur)
            c["curve"]["epsilon"] = float(e)
            if t is not None:
                c["curve"].update(enabled=True, mode="auto", target_mean=float(t))
            out.append(c)
    return out


def chroma_candidates(cur, grid):
    out = []
    for st in grid["strengths"]:
        c = copy.deepcopy(cur)
        c.setdefault("chroma", {})["strength"] = float(st)
        out.append(c)
    return out


STAGE_FUNCS = {
    "curve": curve_candidates,
    "clahe": clahe_candidates,
    "denoise": denoise_candidates,
    "epsilon": epsilon_candidates,
    "chroma": chroma_candidates,
}
DEFAULT_STAGES = ["curve", "clahe", "denoise"]


# ---------------------------------------------------------------- helpers
def describe(cfg):
    """Flat, human-readable description of the active settings of a config."""
    cv, cl, dn = cfg["curve"], cfg["clahe"], cfg["denoise"]
    d = {"color_space": cfg["color_space"]}
    if cv["enabled"]:
        d["curve"] = f"fixed g={cv['gamma']}" if cv["mode"] == "fixed" else f"auto t={cv['target_mean']}"
    else:
        d["curve"] = "off"
    d["clahe"] = f"clip={cl['clip_limit']} tile={cl['tile_grid']}" if cl["enabled"] else "off"
    if not dn["enabled"]:
        d["denoise"] = "off"
    elif dn["method"] == "nlm":
        d["denoise"] = f"nlm {dn['position']} h={dn['h']}"
    else:
        d["denoise"] = f"bilateral {dn['position']} sc={dn['sigma_color']}"
    d["epsilon"] = cv.get("epsilon", 0.0)
    d["chroma_strength"] = cfg.get("chroma", {}).get("strength", 0.0)
    return d


def edge_warnings(stage, best, grid):
    """Warn if the selected value lies at the border of its grid."""
    def check(name, value, values):
        if len(values) > 1 and value in (min(values), max(values)):
            print(f"    WARNING: {name}={value} is at the edge of its grid {values}")

    if stage == "curve" and best["curve"]["enabled"]:
        if best["curve"]["mode"] == "fixed":
            check("gamma", best["curve"]["gamma"], grid["curve"]["fixed_gammas"])
        else:
            check("target_mean", best["curve"]["target_mean"], grid["curve"]["auto_target_means"])
    if stage == "clahe" and best["clahe"]["enabled"]:
        check("clip_limit", best["clahe"]["clip_limit"], grid["clahe"]["clip_limits"])
        check("tile_grid", best["clahe"]["tile_grid"], grid["clahe"]["tile_grids"])
    if stage == "denoise" and best["denoise"]["enabled"]:
        dn = best["denoise"]
        if dn["method"] == "nlm":
            check("h", dn["h"], grid["denoise"]["nlm"][f"{dn['position']}_h"])
        else:
            check("sigma_color", dn["sigma_color"], grid["denoise"]["bilateral"][f"{dn['position']}_sigma_color"])
    if stage == "epsilon":
        check("epsilon", best["curve"].get("epsilon", 0.0), grid["epsilon"]["epsilons"])
        if grid["epsilon"].get("joint_target_means"):
            check("target_mean (joint)", best["curve"]["target_mean"], grid["epsilon"]["joint_target_means"])
    if stage == "chroma":
        check("chroma strength", best.get("chroma", {}).get("strength", 0.0), grid["chroma"]["strengths"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/v1.yaml")
    p.add_argument("--section", default="v1", help="Config section (= method name)")
    p.add_argument("--grid", default="configs/v1_sweep.yaml")
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--splits", default="data/splits.json")
    p.add_argument("--out", default="results/sweeps/v1_sweep_val.csv")
    args = p.parse_args()

    with open(args.config) as f:
        cur = yaml.safe_load(f)[args.section]
    with open(args.grid) as f:
        grid = yaml.safe_load(f)
    metric = grid["selection_metric"]

    pairs = load_pairs(args.data_root, args.splits, "val")  # val only, never test
    print(f"Loaded {len(pairs)} val pairs; selecting by {metric}")

    cache = {}  # config (as JSON) -> metrics, so repeated settings are not re-evaluated
    rows = []
    t_start = time.time()

    def score(cfg):
        key = json.dumps(cfg, sort_keys=True)
        if key not in cache:
            df = evaluator.evaluate(partial(v1_classical.enhance, cfg=cfg), "v1")
            cache[key] = {"psnr_mean": df["psnr"].mean(), "ssim_mean": df["ssim"].mean()}
        return cache[key]

    evaluator = ParallelEvaluator(pairs, n_jobs=grid["n_jobs"])
    try:
        cur = run_search(cur, grid, metric, score, rows)
        final = score(cur)
    finally:
        evaluator.close()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.4f")
    with open(args.config, "w") as f:
        f.write(CONFIG_HEADER.format(section=args.section))
        yaml.safe_dump({args.section: cur}, f, sort_keys=False)

    print(f"\nBest v1 setting: {describe(cur)}")
    print(f"val PSNR {final['psnr_mean']:.3f}  SSIM {final['ssim_mean']:.4f}")
    print(f"{len(cache)} distinct settings evaluated in {time.time() - t_start:.0f} s")
    print(f"Sweep table: {args.out}\nConfig updated: {args.config}")


def run_search(cur, grid, metric, score, rows):
    """Coordinate search; returns the best config. Appends one row per evaluation to rows."""
    for pass_idx in range(1, grid["max_passes"] + 1):
        before = json.dumps(cur, sort_keys=True)
        for stage in grid.get("stages", DEFAULT_STAGES):
            cands = STAGE_FUNCS[stage](cur, grid[stage])
            t0 = time.time()
            scored = []
            for c in cands:
                m = score(c)
                scored.append((m[metric], c, m))
                rows.append({"pass": pass_idx, "stage": stage, **describe(c), **m})
            best_val, best_cfg, best_m = max(scored, key=lambda x: x[0])
            cur = copy.deepcopy(best_cfg)
            print(
                f"[pass {pass_idx}] {stage:8s}: {len(cands):2d} settings, {time.time() - t0:5.0f} s -> "
                f"{describe(cur)}  PSNR {best_m['psnr_mean']:.3f}  SSIM {best_m['ssim_mean']:.4f}"
            )
            edge_warnings(stage, cur, grid)
        if json.dumps(cur, sort_keys=True) == before:
            print(f"Pass {pass_idx} changed nothing -> converged.")
            break
    else:
        print(f"Reached max_passes={grid['max_passes']} (last pass still changed the setting).")

    return cur


if __name__ == "__main__":
    main()
