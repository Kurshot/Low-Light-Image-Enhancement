# Archive: v1 original (frozen)

Snapshot of the v1 classical pipeline as tuned in Phase 3 (git tag `v1-original`),
taken before the black-blotch and colour fixes were added. Do not overwrite.

- `v1.yaml`, `v1_sweep.yaml`: config and search grid used
- `v1/val/*.png`: v1 outputs on the val split (not tracked by git; regenerate with
  `python scripts/evaluate.py --method v1 --split val --config configs/v1_original.yaml`)
- `v1_val_metrics.csv`, `v1_ablation_val.csv`, `summary_val.csv`: tables at that point
- `sweeps/`: both sweep rounds (CSV + logs) and the round 1 best config
Val result: PSNR 19.320 dB, SSIM 0.7991.
