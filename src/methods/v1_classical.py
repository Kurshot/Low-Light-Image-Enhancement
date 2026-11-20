"""v1 — classical (learning-free) low-light enhancement pipeline.

Pipeline (every step can be switched on/off from the config):

  [denoise, if position == "pre"]
  1. RGB -> Lab or HSV; only the brightness channel Y (Lab: L/100, HSV: V) is processed
  2. Curve:  Y <- Y ** gamma   (0 < gamma < 1 lifts dark values much more than bright ones)
       mode "fixed": one gamma for every image
       mode "auto":  per-image gamma chosen so that the mean brightness maps to target_mean:
                     mean ** gamma = target_mean  =>  gamma = log(target_mean) / log(mean)
                     (darker image -> smaller gamma), clamped to [gamma_min, gamma_max]
       optional epsilon > 0 ("black-blotch fix", see apply_curve)
  3. Local contrast: CLAHE on Y
  4. optional chroma gain (Lab only, "colour fix", see apply_chroma_gain)
  5. Back to RGB using the colour channels (Lab: a, b; HSV: H, S)
  [denoise, if position == "post"]

The two fixes were added after Phase 3 (see PROGRESS.md). Their defaults
(curve.epsilon = 0, chroma.strength = 0) reproduce the original v1 exactly, so
configs without these keys behave as before.

Denoising is applied to the full RGB image (not only Y) because the sensor noise
in LOL is also visible as colour speckles.
  - "nlm":       OpenCV fastNlMeansDenoisingColored (non-local means). Averages pixels
                 whose surrounding patches look alike, so edges and texture survive.
                 Strength: h (in 8-bit intensity units; larger = smoother).
  - "bilateral": OpenCV bilateralFilter. Averages neighbours that are close both in
                 space (sigma_space, pixels) and in colour (sigma_color, [0,1] units).

Note on colour spaces: Lab a/b are absolute chroma values, so brightening only L makes
colours look relatively less saturated. HSV S is relative to V, so brightening V keeps
the saturation (but also lifts colour noise). Which works better is decided on val.

Common interface: enhance(image, cfg) with image float32 (H, W, 3) RGB in [0, 1];
the registry binds cfg, so callers see enhance(image) -> image.
"""
import math

import cv2
import numpy as np


# ---------------------------------------------------------------- colour space
def to_brightness_space(image, space):
    """Return (converted image, brightness channel Y in [0, 1])."""
    img = np.ascontiguousarray(image, dtype=np.float32)
    if space == "lab":
        conv = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)  # float input: L in [0, 100]
        return conv, conv[:, :, 0] / 100.0
    if space == "hsv":
        conv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)  # float input: V in [0, 1]
        return conv, conv[:, :, 2].copy()
    raise ValueError(f"Unknown color_space '{space}' (use 'lab' or 'hsv')")


def from_brightness_space(conv, y, space):
    """Put the processed brightness channel back and convert to RGB in [0, 1]."""
    conv = conv.copy()
    if space == "lab":
        conv[:, :, 0] = y * 100.0
        rgb = cv2.cvtColor(conv, cv2.COLOR_Lab2RGB)
    else:
        conv[:, :, 2] = y
        rgb = cv2.cvtColor(conv, cv2.COLOR_HSV2RGB)
    # Lab -> RGB can fall slightly outside the RGB gamut; clip back to [0, 1]
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- steps
def choose_gamma(y, curve_cfg):
    """Gamma for this image: fixed value, or auto from the mean brightness."""
    if curve_cfg["mode"] == "fixed":
        return float(curve_cfg["gamma"])
    if curve_cfg["mode"] == "auto":
        mean = max(float(y.mean()), 1e-4)  # avoid log(0) for an all-black image
        if mean >= 1.0:
            return float(curve_cfg["gamma_max"])
        g = math.log(curve_cfg["target_mean"]) / math.log(mean)
        return float(np.clip(g, curve_cfg["gamma_min"], curve_cfg["gamma_max"]))
    raise ValueError(f"Unknown curve mode '{curve_cfg['mode']}' (use 'fixed' or 'auto')")


def apply_curve(y, gamma, epsilon=0.0):
    """Brightening curve on a [0, 1] channel.

    epsilon == 0: plain gamma, y ** gamma. Its slope at 0 is infinite for gamma < 1:
        a pixel at exactly 0 stays 0 while a neighbour at 1/255 jumps to ~0.17
        (gamma ~ 0.2), which shows up as black blotches in dark regions.
    epsilon > 0:  offset gamma, normalised so that 0 -> 0 and 1 -> 1:
        y' = ((y + eps) ** gamma - eps ** gamma) / ((1 + eps) ** gamma - eps ** gamma)
        The slope at 0 becomes finite, so tiny differences near black stay small.
    """
    y = np.clip(y, 0.0, 1.0)
    if epsilon <= 0:
        return np.power(y, gamma).astype(np.float32)  # exactly the original behaviour
    e0 = epsilon ** gamma
    out = (np.power(y + epsilon, gamma) - e0) / ((1.0 + epsilon) ** gamma - e0)
    return out.astype(np.float32)


def apply_chroma_gain(conv, y_before, y_after, strength):
    """Scale the Lab colour channels a, b by one per-image factor.

    Lab a/b are absolute chroma values: brightening only L leaves them tiny, so
    the result looks grey. We scale them by how much the brightness went up:
        k = (mean(L after) / mean(L before)) ** strength
    strength = 0 -> k = 1 (no change), strength = 1 -> chroma grows in proportion
    to brightness. One factor per image (not per pixel) on purpose: a per-pixel
    ratio explodes in near-black pixels and would amplify colour noise.
    """
    if strength == 0:
        return conv
    ratio = float(y_after.mean()) / max(float(y_before.mean()), 1e-4)
    k = ratio ** float(strength)
    conv = conv.copy()
    conv[:, :, 1:] *= k
    return conv


def apply_clahe(y, clip_limit, tile_grid):
    """CLAHE on a single [0, 1] channel (OpenCV CLAHE needs 8-bit input)."""
    y8 = np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return op.apply(y8).astype(np.float32) / 255.0


def apply_denoise(image, dn):
    """Edge-preserving denoising of an RGB [0, 1] image."""
    if dn["method"] == "nlm":
        img8 = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
        # OpenCV expects BGR order here (it converts to Lab internally)
        bgr = cv2.cvtColor(img8, cv2.COLOR_RGB2BGR)
        h = float(dn["h"])
        out = cv2.fastNlMeansDenoisingColored(
            bgr, None, h, h, int(dn["template_window"]), int(dn["search_window"])
        )
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if dn["method"] == "bilateral":
        out = cv2.bilateralFilter(
            np.ascontiguousarray(image, dtype=np.float32),
            int(dn["diameter"]),
            float(dn["sigma_color"]),
            float(dn["sigma_space"]),
        )
        return np.clip(out, 0.0, 1.0).astype(np.float32)
    raise ValueError(f"Unknown denoise method '{dn['method']}' (use 'nlm' or 'bilateral')")


# ---------------------------------------------------------------- full pipeline
def enhance(image, cfg):
    """Run the v1 pipeline with the given config dict (see configs/v1.yaml)."""
    img = np.clip(image, 0.0, 1.0).astype(np.float32)
    dn = cfg["denoise"]

    if dn["enabled"] and dn["position"] == "pre":
        img = apply_denoise(img, dn)

    conv, y = to_brightness_space(img, cfg["color_space"])
    y_before = y
    if cfg["curve"]["enabled"]:
        y = apply_curve(y, choose_gamma(y, cfg["curve"]), cfg["curve"].get("epsilon", 0.0))
    if cfg["clahe"]["enabled"]:
        y = apply_clahe(y, cfg["clahe"]["clip_limit"], cfg["clahe"]["tile_grid"])
    # Colour fix: Lab only (HSV keeps saturation relative to V by construction)
    strength = cfg.get("chroma", {}).get("strength", 0.0)
    if cfg["color_space"] == "lab" and strength != 0:
        conv = apply_chroma_gain(conv, y_before, y, strength)
    img = from_brightness_space(conv, y, cfg["color_space"])

    if dn["enabled"] and dn["position"] == "post":
        img = apply_denoise(img, dn)
    return img
