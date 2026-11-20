"""Image and split I/O helpers shared by every method and script.

Convention used across the whole project (the "common interface"):
  images are float32 numpy arrays, shape (H, W, 3), RGB order, values in [0, 1].
"""
import json
import os

import cv2
import numpy as np

# Which LOL folder each split lives in. val is carved out of our485 (see data/splits.json).
SPLIT_FOLDERS = {"train": "our485", "val": "our485", "test": "eval15"}


def load_rgb(path):
    """Read an 8-bit image file and return float32 RGB in [0, 1], shape (H, W, 3)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def save_rgb(path, image):
    """Save a float RGB image in [0, 1] as an 8-bit PNG (rounded, clipped)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img8 = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img8, cv2.COLOR_RGB2BGR))


def get_split_files(splits_path, split):
    """Return the list of file names that belong to a split (train / val / test)."""
    with open(splits_path) as f:
        splits = json.load(f)
    if split not in splits:
        raise KeyError(f"Unknown split '{split}'. Available: {[k for k in splits if k != 'seed']}")
    return splits[split]


def load_pairs(data_root, splits_path, split):
    """Load all (name, low, high) triples of a split into memory.

    The LOL images are small (600x400), so 50 val pairs take only ~70 MB as float32.
    Loading once and reusing is much faster during parameter sweeps.
    """
    folder = os.path.join(data_root, SPLIT_FOLDERS[split])
    pairs = []
    for name in get_split_files(splits_path, split):
        low = load_rgb(os.path.join(folder, "low", name))
        high = load_rgb(os.path.join(folder, "high", name))
        pairs.append((name, low, high))
    return pairs
