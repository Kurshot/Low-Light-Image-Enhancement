"""Phase 6 sanity check: can the v2 U-Net memorise a handful of training crops?

A correct model + loss + optimizer must be able to fit 8 fixed examples almost
perfectly (training loss close to 0, PSNR far above anything seen on val). If it
cannot, there is a bug (e.g. misaligned data, wrong loss sign, broken gradients),
and full training would be pointless.

Setup: 8 training images, one fixed 128x128 crop each (no augmentation, no
randomness between steps), Adam (default lr 1e-3), GPU if available, else CPU. Writes
results/v2_runs/sanity_overfit_log.csv.

Usage: python scripts/sanity_overfit_v2.py [--steps 600]
"""
import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.dataset import load_split_uint8, to_tensor  # noqa: E402
from src.losses import L1SSIMLoss  # noqa: E402
from src.methods.v2_unet import UNet, count_parameters  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--n-images", type=int, default=8)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data-root", default="data/LOL")
    ap.add_argument("--out", default="results/v2_runs/sanity_overfit_log.csv")
    args = ap.parse_args()
    torch.manual_seed(0)

    names, lows, highs = load_split_uint8(args.data_root, "data/splits.json", "train")
    c = args.crop
    # Fixed crop near the image centre (same window for low and high)
    y, x = (400 - c) // 2, (600 - c) // 2
    low = torch.stack([to_tensor(lows[i][y:y + c, x:x + c]) for i in range(args.n_images)])
    high = torch.stack([to_tensor(highs[i][y:y + c, x:x + c]) for i in range(args.n_images)])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    low, high = low.to(device), high.to(device)
    model = UNet().to(device)
    loss_fn = L1SSIMLoss(0.5)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"{count_parameters(model):,} params | {args.n_images} fixed {c}x{c} crops | {args.steps} steps ({device}), lr {args.lr}")

    def psnr(out):
        mse = torch.mean((out.clamp(0, 1) - high) ** 2)
        return float(10 * torch.log10(1 / mse))

    with torch.no_grad():
        start_psnr = psnr(low)
    print(f"input vs target PSNR (no model): {start_psnr:.2f} dB")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "l1", "ssim", "psnr"])
        for step in range(1, args.steps + 1):
            out = model(low)
            loss, parts = loss_fn(out, high)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss = loss.detach()
            if step % 25 == 0 or step == 1:
                p = psnr(out.detach())
                w.writerow([step, f"{float(loss):.5f}", f"{parts['l1']:.5f}", f"{parts['ssim']:.5f}", f"{p:.2f}"])
                if step % 100 == 0 or step == 1:
                    print(f"step {step:4d} | loss {float(loss):.4f} | L1 {parts['l1']:.4f} | "
                          f"SSIM {parts['ssim']:.4f} | PSNR {p:.2f} dB | {time.time() - t0:.0f}s", flush=True)
    print(f"seconds per step (batch {args.n_images} x {c}x{c}, {device}): {(time.time() - t0) / args.steps:.3f}")


if __name__ == "__main__":
    main()
