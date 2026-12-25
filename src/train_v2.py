"""Train v2 (compact U-Net) on LOL train crops, validate on full val images.

Usage (from the project root):
  python -m src.train_v2 --config configs/v2.yaml --run-name crop256
  python -m src.train_v2 --run-name crop128 --set train.crop_size=128
  python -m src.train_v2 --run-name full    --set train.crop_size=full

Every epoch:
  1. train on random aligned crops (src/dataset.py), Adam, loss L1 + lambda*(1 - SSIM)
  2. validate on the 50 full val images: val loss, PSNR, SSIM
  3. if the val loss is the best so far, save the weights -> checkpoints/v2_<run>.pt
  4. stop early after `patience` epochs without improvement
Outputs:
  checkpoints/v2_<run>.pt              best weights + model config + val scores
  results/v2_runs/<run>_log.csv        one row per epoch
  results/v2_runs/<run>_summary.json   final summary (best epoch, scores, timing, parameter count)

The test split is never loaded here.
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import FullImageDataset, PairedCropDataset, load_split_uint8
from .losses import L1SSIMLoss, ssim
from .methods.v2_unet import build_model, count_parameters

IMAGE_PIXELS = 400 * 600  # all LOL images have this size


def parse_value(text):
    """'128' -> 128, '0.5' -> 0.5, 'true' -> True, 'full' -> 'full'."""
    return yaml.safe_load(text)


def apply_overrides(cfg, overrides):
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = parse_value(value)
    return cfg


def crop_settings(train_cfg):
    """Crops per image and batch size for an (approximately) equal pixel budget across crop sizes."""
    c = train_cfg["crop_size"]
    passes = float(train_cfg["passes_per_epoch"])
    if c == "full":
        crops_per_image, sample_pixels = max(1, round(passes)), IMAGE_PIXELS
    else:
        sample_pixels = int(c) ** 2
        crops_per_image = max(1, round(passes * IMAGE_PIXELS / sample_pixels))
    batch_size = max(1, round(train_cfg["batch_pixels"] / sample_pixels))
    return crops_per_image, batch_size, sample_pixels


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    tot, l1s, psnrs, ssims = [], [], [], []
    for low, high in loader:
        low, high = low.to(device), high.to(device)
        out = model(low).float()
        loss, parts = loss_fn(out, high)
        tot.append(float(loss))
        l1s.append(parts["l1"])
        mse = torch.mean((out.clamp(0, 1) - high) ** 2, dim=(1, 2, 3))
        psnrs += (10 * torch.log10(1.0 / mse)).tolist()
        ssims += ssim(out.clamp(0, 1), high, reduce=False).tolist()
    model.train()
    return {"val_loss": float(np.mean(tot)), "val_l1": float(np.mean(l1s)),
            "val_psnr": float(np.mean(psnrs)), "val_ssim": float(np.mean(ssims))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v2.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.crop_size=128")
    ap.add_argument("--subset", type=int, default=0, help="use only the first N train/val images (smoke tests)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = apply_overrides(yaml.safe_load(f), args.set)
    tc = cfg["train"]
    seed_everything(int(tc["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- data
    train_pairs = load_split_uint8(cfg["data"]["root"], cfg["data"]["splits"], "train")
    val_pairs = load_split_uint8(cfg["data"]["root"], cfg["data"]["splits"], "val")
    if args.subset:
        train_pairs = tuple(x[:args.subset] for x in train_pairs)
        val_pairs = tuple(x[:max(1, args.subset // 4)] for x in val_pairs)
    crops_per_image, batch_size, sample_pixels = crop_settings(tc)
    train_ds = PairedCropDataset(None, None, crop_size=tc["crop_size"], crops_per_image=crops_per_image,
                                 augment=True, pairs=train_pairs)
    val_ds = FullImageDataset(None, None, pairs=val_pairs)
    g = torch.Generator().manual_seed(int(tc["seed"]))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=g,
                          num_workers=int(tc["num_workers"]), pin_memory=device.type == "cuda",
                          persistent_workers=int(tc["num_workers"]) > 0)
    val_dl = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)

    # ---- model, loss, optimizer
    model = build_model(cfg["model"]).to(device)
    n_params = count_parameters(model)
    loss_fn = L1SSIMLoss(tc["lambda_ssim"])
    opt = torch.optim.Adam(model.parameters(), lr=float(tc["lr"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(cfg["output"]["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["log_dir"], exist_ok=True)
    ckpt_path = os.path.join(cfg["output"]["checkpoint_dir"], f"v2_{args.run_name}.pt")
    log_path = os.path.join(cfg["output"]["log_dir"], f"{args.run_name}_log.csv")
    summary_path = os.path.join(cfg["output"]["log_dir"], f"{args.run_name}_summary.json")

    print(f"run {args.run_name} | device {device} (amp {use_amp}) | params {n_params:,}")
    print(f"crop {tc['crop_size']} | crops/image {crops_per_image} | batch {batch_size} | "
          f"steps/epoch {len(train_dl)} | pixels/epoch {len(train_dl) * batch_size * sample_pixels / 1e6:.0f} M | "
          f"train images {len(train_ds.names)} | val images {len(val_ds)}")

    fields = ["epoch", "train_loss", "train_l1", "train_ssim", "val_loss", "val_l1", "val_psnr", "val_ssim",
              "epoch_seconds", "best"]
    best, best_epoch, bad_epochs = math.inf, 0, 0
    best_scores = {}
    t_start = time.time()
    stop_reason = "max_epochs"
    with open(log_path, "w", newline="") as f_log:
        writer = csv.DictWriter(f_log, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, int(tc["max_epochs"]) + 1):
            t0 = time.time()
            sums, n = {"loss": 0.0, "l1": 0.0, "ssim": 0.0}, 0
            for low, high in train_dl:
                low = low.to(device, non_blocking=True)
                high = high.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(low)
                loss, parts = loss_fn(out.float(), high)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sums["loss"] += float(loss.detach())
                sums["l1"] += parts["l1"]
                sums["ssim"] += parts["ssim"]
                n += 1
            val = validate(model, val_dl, loss_fn, device)
            dt = time.time() - t0
            improved = val["val_loss"] < best
            if improved:
                best, best_epoch, bad_epochs, best_scores = val["val_loss"], epoch, 0, val
                torch.save({"state_dict": model.state_dict(), "model_cfg": cfg["model"], "epoch": epoch,
                            "val": val, "config": copy.deepcopy(cfg), "run_name": args.run_name}, ckpt_path)
            else:
                bad_epochs += 1
            row = {"epoch": epoch, "train_loss": sums["loss"] / n, "train_l1": sums["l1"] / n,
                   "train_ssim": sums["ssim"] / n, **val, "epoch_seconds": dt, "best": int(improved)}
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})
            f_log.flush()
            print(f"epoch {epoch:3d} | train {row['train_loss']:.4f} | val loss {val['val_loss']:.4f} "
                  f"PSNR {val['val_psnr']:.2f} SSIM {val['val_ssim']:.4f} | {dt:.1f}s{'  *' if improved else ''}",
                  flush=True)
            if bad_epochs >= int(tc["patience"]):
                stop_reason = f"early stopping (no improvement for {tc['patience']} epochs)"
                break
            if tc.get("max_minutes") and (time.time() - t_start) / 60 > float(tc["max_minutes"]):
                stop_reason = f"time limit ({tc['max_minutes']} min)"
                break

    summary = {"run": args.run_name, "stop_reason": stop_reason, "epochs_run": epoch, "best_epoch": best_epoch,
               **best_scores, "params": n_params, "crop_size": tc["crop_size"], "crops_per_image": crops_per_image,
               "batch_size": batch_size, "total_minutes": (time.time() - t_start) / 60, "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "config": cfg}
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done: {stop_reason}; best epoch {best_epoch}, val PSNR {best_scores.get('val_psnr', float('nan')):.2f} "
          f"-> {ckpt_path}")


if __name__ == "__main__":
    main()
