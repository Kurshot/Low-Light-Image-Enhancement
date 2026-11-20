"""The single evaluation loop used by evaluate.py and by every parameter sweep.

Using one function everywhere guarantees that all methods are measured under
exactly the same conditions (same metric code, same data, same timing method).
"""
import os
import time

import numpy as np
import pandas as pd

from .io_utils import save_rgb
from .metrics import psnr, ssim

# Small tolerance for floating point round-off when checking the [0, 1] range
_RANGE_TOL = 1e-4


def _validate_output(out, inp, method_name):
    """Make sure a method respects the common interface; fail loudly otherwise."""
    if not isinstance(out, np.ndarray):
        raise TypeError(f"{method_name}: output must be a numpy array, got {type(out)}")
    if out.shape != inp.shape:
        raise ValueError(f"{method_name}: output shape {out.shape} != input shape {inp.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{method_name}: output contains NaN/inf")
    lo, hi = float(out.min()), float(out.max())
    if lo < -_RANGE_TOL or hi > 1 + _RANGE_TOL:
        raise ValueError(f"{method_name}: output range [{lo:.4f}, {hi:.4f}] is outside [0, 1]")
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def evaluate(enhance, pairs, method_name="method", save_dir=None):
    """Run `enhance` on every (name, low, high) pair and score it.

    Returns a DataFrame with one row per image:
        image, psnr, ssim, time_ms
    time_ms measures only the enhance() call (not loading, saving or scoring).
    If save_dir is given, enhanced images are written there as PNG.
    """
    rows = []
    for name, low, high in pairs:
        t0 = time.perf_counter()
        out = enhance(low)
        t_ms = (time.perf_counter() - t0) * 1000.0
        out = _validate_output(out, low, method_name)
        rows.append({"image": name, "psnr": psnr(out, high), "ssim": ssim(out, high), "time_ms": t_ms})
        if save_dir is not None:
            save_rgb(os.path.join(save_dir, name), out)
    return pd.DataFrame(rows)


def summarize(df):
    """Mean and standard deviation of the per-image metrics."""
    return {
        "n_images": len(df),
        "psnr_mean": df["psnr"].mean(),
        "psnr_std": df["psnr"].std(ddof=0),
        "ssim_mean": df["ssim"].mean(),
        "ssim_std": df["ssim"].std(ddof=0),
        "time_ms_mean": df["time_ms"].mean(),
    }
