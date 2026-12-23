"""Paired data loading for v2 (the learned model).

v2 learns from (low, high) pairs: the network sees the dark image and is
trained to reproduce its bright counterpart. Two datasets are provided:

PairedCropDataset (training)
  - Returns random crops (crop_size x crop_size) instead of full 600x400 images.
    Random positions turn 435 photos into an almost unlimited number of
    different training samples. crop_size="full" returns the whole image
    instead (no cropping); which option trains best is decided on val.
    The default (256) is only a starting point.
  - The SAME crop window and the SAME augmentation are applied to low and high.
    If the two crops were not aligned, the network would be asked to map one
    piece of the scene onto a different piece, and it would learn nonsense.
  - Augmentation: random horizontal flip, vertical flip and 90-degree rotation
    (together: the 8 symmetries of a square). Light does not care about the
    orientation of the scene, so these are 'free' extra training examples.
    With crop_size="full", only flips and 180-degree rotation are used: a
    90-degree rotation would turn a 400x600 image into 600x400, and images of
    different shapes cannot be stacked into one batch.

FullImageDataset (validation)
  - Returns whole images, no cropping and no augmentation, so validation is
    deterministic and measures the model on the same images every epoch.

Both return float32 tensors of shape (3, H, W) in [0, 1] (PyTorch's channel-first
layout). Images are kept in memory as uint8 (435 train pairs ~ 0.6 GB) and
converted to float only when a sample is drawn.

Random numbers come from torch (not numpy), because DataLoader seeds torch's
generator separately in every worker process; numpy would give all workers the
same random crops.
"""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .io_utils import SPLIT_FOLDERS, get_split_files


def _load_uint8_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # (H, W, 3) uint8


def load_split_uint8(data_root, splits_path, split):
    """Load all pairs of a split as (names, lows, highs); images are uint8 (H, W, 3)."""
    folder = os.path.join(data_root, SPLIT_FOLDERS[split])
    names = get_split_files(splits_path, split)
    lows, highs = [], []
    for name in names:
        low = _load_uint8_rgb(os.path.join(folder, "low", name))
        high = _load_uint8_rgb(os.path.join(folder, "high", name))
        if low.shape != high.shape:
            raise ValueError(f"{name}: low {low.shape} and high {high.shape} differ in size")
        lows.append(low)
        highs.append(high)
    return names, lows, highs


def to_tensor(img_uint8):
    """(H, W, 3) uint8 -> (3, H, W) float32 tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1).float().div_(255.0)


def augment_pair(low, high, k_rot, flip_h, flip_v):
    """Apply one identical geometric transform to both tensors (3, H, W)."""
    if flip_h:
        low, high = low.flip(-1), high.flip(-1)
    if flip_v:
        low, high = low.flip(-2), high.flip(-2)
    if k_rot:
        low, high = torch.rot90(low, k_rot, dims=(-2, -1)), torch.rot90(high, k_rot, dims=(-2, -1))
    return low, high


class PairedCropDataset(Dataset):
    """Random aligned crops with augmentation, for training.

    One 'epoch' draws crops_per_image random crops from every training image
    (sample index i uses image i % n_images), so an epoch covers every photo
    equally often but each time at different random positions.
    """

    def __init__(self, data_root, splits_path, split="train", crop_size=256, crops_per_image=8, augment=True,
                 pairs=None):
        if pairs is None:
            pairs = load_split_uint8(data_root, splits_path, split)
        self.names, self.lows, self.highs = pairs
        self.full = crop_size == "full"
        self.crop_size = None if self.full else int(crop_size)
        self.crops_per_image = int(crops_per_image)
        self.augment = augment
        if not self.full:
            h, w = self.lows[0].shape[:2]
            if self.crop_size > min(h, w):
                raise ValueError(f"crop_size {self.crop_size} is larger than the images ({h}x{w})")

    def __len__(self):
        return len(self.names) * self.crops_per_image

    def __getitem__(self, idx):
        i = idx % len(self.names)
        low, high = self.lows[i], self.highs[i]
        if self.full:
            low_t, high_t = to_tensor(low), to_tensor(high)
        else:
            h, w = low.shape[:2]
            c = self.crop_size
            # One random window, used for BOTH images -> the crops show the same scene region.
            y = int(torch.randint(0, h - c + 1, (1,)))
            x = int(torch.randint(0, w - c + 1, (1,)))
            low_t = to_tensor(low[y:y + c, x:x + c])
            high_t = to_tensor(high[y:y + c, x:x + c])
        if self.augment:
            # full images: rotation only by 0 or 180 degrees, so the shape stays 400x600
            k_rot = 2 * int(torch.randint(0, 2, (1,))) if self.full else int(torch.randint(0, 4, (1,)))
            flip_h, flip_v = (torch.rand(2) < 0.5).tolist()
            low_t, high_t = augment_pair(low_t, high_t, k_rot, flip_h, flip_v)
        return low_t, high_t


class FullImageDataset(Dataset):
    """Whole images, no augmentation, for validation."""

    def __init__(self, data_root, splits_path, split="val", pairs=None):
        if pairs is None:
            pairs = load_split_uint8(data_root, splits_path, split)
        self.names, self.lows, self.highs = pairs

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        return to_tensor(self.lows[idx]), to_tensor(self.highs[idx])
