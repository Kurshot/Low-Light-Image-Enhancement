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


# ---------------------------------------------------------------- parallel scoring (sweeps)
# Sweeps evaluate many settings, so images are processed in parallel worker processes.
# Workers are started with "spawn" (fresh interpreters). "fork" can deadlock when the
# parent has already started OpenCV's internal thread pool (observed on this machine).
# The image pairs are sent to each worker once, when the pool starts.
_WORKER_PAIRS = None


def _init_worker(pairs):
    import cv2

    global _WORKER_PAIRS
    cv2.setNumThreads(1)  # one OpenCV thread per worker; the parallelism is across images
    _WORKER_PAIRS = pairs


def _score_one(task):
    enhance, idx, method_name = task
    img_name, low, high = _WORKER_PAIRS[idx]
    out = _validate_output(enhance(low), low, method_name)
    return {"image": img_name, "psnr": psnr(out, high), "ssim": ssim(out, high)}


class ParallelEvaluator:
    """Like evaluate() but parallel over images and WITHOUT timing (timings measured
    while several processes compete for the CPU would be misleading). Used for
    sweeps only; final numbers (incl. runtime) come from scripts/evaluate.py.

    Use as a context manager so the worker processes are always shut down:
        with ParallelEvaluator(pairs, n_jobs=4) as ev:
            df = ev.evaluate(enhance)
    The enhance function must be picklable (a module-level function or a
    functools.partial of one).
    """

    def __init__(self, pairs, n_jobs=4):
        import multiprocessing as mp

        self.n = len(pairs)
        self.pool = mp.get_context("spawn").Pool(n_jobs, initializer=_init_worker, initargs=(pairs,))

    def evaluate(self, enhance, method_name="method"):
        rows = self.pool.map(_score_one, [(enhance, i, method_name) for i in range(self.n)])
        return pd.DataFrame(rows)

    def close(self):
        self.pool.close()
        self.pool.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate() if exc[0] else self.close()
        return False
