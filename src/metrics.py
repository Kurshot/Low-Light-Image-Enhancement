"""Full-reference quality metrics. Every method in the project is scored with these.

Both metrics compare an enhanced image against the ground-truth bright image
('high'). Inputs: float RGB, shape (H, W, 3), values in [0, 1]. Higher = better.

PSNR (peak signal-to-noise ratio), in dB:
    PSNR = 10 * log10(1 / MSE)      (peak value is 1.0 because images are in [0, 1])
  It only looks at per-pixel error, so a global brightness offset is punished heavily.

SSIM (structural similarity), in [-1, 1] (1 = identical):
  Compares local means (brightness), variances (contrast) and covariance (structure)
  inside a sliding window. We use the original settings of Wang et al. (2004):
  11x11 Gaussian window with sigma = 1.5, population covariance, constants K1=0.01,
  K2=0.03. SSIM is computed per RGB channel and averaged over the 3 channels.
"""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _check(pred, target):
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
    if pred.ndim != 3 or pred.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB images, got {pred.shape}")


def psnr(pred, target):
    """PSNR in dB between two RGB images in [0, 1]."""
    _check(pred, target)
    return float(peak_signal_noise_ratio(target.astype(np.float64), pred.astype(np.float64), data_range=1.0))


def ssim(pred, target):
    """SSIM (Wang et al. 2004 settings) averaged over the RGB channels."""
    _check(pred, target)
    return float(
        structural_similarity(
            target.astype(np.float64),
            pred.astype(np.float64),
            data_range=1.0,
            channel_axis=2,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )
