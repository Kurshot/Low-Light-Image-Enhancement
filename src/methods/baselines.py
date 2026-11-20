"""Baseline enhancement methods: identity, gamma and CLAHE.

All functions follow the common interface:
    enhance(image) -> image
    image: float32 numpy array, (H, W, 3), RGB, values in [0, 1]

Parameters (gamma, clip limit, ...) are bound with functools.partial by the
method registry (src/methods/__init__.py), so every method ends up as a
one-argument function.
"""
import cv2
import numpy as np


def identity(image):
    """Do nothing. The 'lower bound': any useful method must beat this."""
    return image.astype(np.float32, copy=True)


def gamma(image, gamma):
    """Global gamma curve applied to each RGB channel: y = x ** gamma.

    With 0 < gamma < 1 the curve lifts dark values much more than bright ones
    (e.g. gamma = 0.4: 0.03 -> 0.25, but 0.8 -> 0.91). The same curve is applied
    to every pixel, regardless of its neighbourhood.
    """
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    return np.power(np.clip(image, 0.0, 1.0), gamma).astype(np.float32)


def clahe(image, clip_limit, tile_grid):
    """CLAHE (Contrast Limited Adaptive Histogram Equalization) on the Lab L channel.

    - The image is converted to Lab: L = lightness, a/b = colour. Only L is changed,
      so colours (hue/saturation) are kept as they are.
    - The image is cut into tile_grid x tile_grid tiles; each tile gets its own
      histogram equalization (local contrast). Results are blended bilinearly
      between tiles so no tile borders are visible.
    - clip_limit caps how much any histogram bin may grow, which limits noise
      amplification in flat regions. Larger clip_limit = stronger effect.

    OpenCV's CLAHE works on 8-bit data; LOL images are 8-bit to begin with,
    so working in uint8 loses (almost) nothing.
    """
    img8 = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img8, cv2.COLOR_RGB2LAB)  # 8-bit Lab: L is scaled to 0..255
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    lab[:, :, 0] = op.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.astype(np.float32) / 255.0
