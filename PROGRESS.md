# İlerleme Notları

## 2026-11-20 — Faz 0: Ortam

**Ne yapıldı**
- `git init`, `.gitignore` (venv/, data/LOL/, checkpoints/, results/ altındaki görseller ve alt klasörler)
- Python 3.14.7 ile `venv/` oluşturuldu; numpy, opencv-python, scikit-image, matplotlib, tqdm, pandas, pyyaml kuruldu
- PyTorch CPU sürümü kuruldu (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`)
- Tam paket sürümleri `requirements.txt` dosyasında
- Klasör yapısı oluşturuldu (data/LOL, src/methods, scripts, configs, results, checkpoints)

**Sürümler:** torch 2.15.0+cpu, torchvision 0.29.2+cpu, opencv 5.1.0, scikit-image 0.26.0, numpy 2.5.5

**Donanım**
- CPU: AMD Ryzen 7 3700U — 4 çekirdek / 8 iş parçacığı (PyTorch varsayılan 4 thread kullanıyor)
- RAM: 14 GB (swap yok)
- GPU: Entegre AMD Radeon Vega (Picasso) — CUDA yok, `torch.cuda.is_available() = False`
- Disk: ~46 GB boş

**Kontrol:** `python -c "import torch, cv2, skimage"` hatasız çalıştı.

**Açık sorun:** Yok. Not: Güçlü GPU olmadığı için v2 eğitimi tamamen CPU'da olacak; modeller küçük tutulmalı.

## 2026-11-20 — Faz 1: Veri

**Ne yapıldı**
- LOL v1, yazarların resmi proje sayfasındaki (https://daooshee.github.io/BMVC2018website/) Google Drive bağlantısından `gdown` ile indirildi
  - `LOLdataset.zip`, 347 MB, SHA-256: `47d85314b7927470cd48c97e5c1d6c896a56d6217c8e508d0736aff2d91aadcc`
  - Arşiv açılmadan önce incelendi (şüpheli yol yok). Sadece `our485/` ve `eval15/` altındaki PNG'ler `data/LOL/` altına çıkarıldı; `__MACOSX/` ve `.DS_Store` gibi macOS çöp dosyaları alınmadı
- `scripts/check_data.py`: sayı, low/high ad eşleşmesi, boyut kontrolü ve `results/data_check.png` (sadece eğitim setinden 4 çift, seed=42)
- `scripts/make_splits.py`: our485'ten seed=42 ile 50 val çifti ayrıldı → `data/splits.json` (git'te takip ediliyor)

**Çıktılar**
- our485: 485 low + 485 high, eval15: 15 low + 15 high. Bütün adlar birebir eşleşiyor
- 1000 görüntünün hepsi 400×600×3 (Y×G×K)
- Bölme: train=435, val=50, test=15
- Görsel kontrolde çiftler hizalı. Karanlık görüntülerin ortalama parlaklığı ~0.02–0.04, aydınlıklarınki ~0.39–0.62 ([0,1] ölçeğinde)
- Test setinin içeriğine bakılmadı; sadece sayısı ve boyutu kontrol edildi

**Açık sorun:** Yok. Not: `gdown` sadece indirme için venv'e kuruldu, `requirements.txt` dosyasına eklenmedi (projenin çalışması için gerekmiyor).

## 2026-11-20 — Language rule change
From now on everything inside the project (code, comments, file names, plots, CSV headers, logs, README, PROGRESS entries, commit messages) is in English; the Turkish entries above are kept as they were. `check_data.py` and `make_splits.py` were translated (the regenerated split is byte-identical) and `results/data_check.png` was regenerated with English labels. `.gitignore` now ignores only image files under `results/`, so CSV tables in subfolders are tracked.

## 2026-11-20 — Phase 2: Evaluation pipeline and baselines

**What was done**
- `src/metrics.py`: PSNR (data range 1.0) and SSIM (Wang et al. 2004 settings: 11×11 Gaussian window, σ=1.5, averaged over RGB). Unit-checked: SSIM(a, a) = 1, PSNR(a + 0.1, a) = 20.00 dB.
- `src/io_utils.py` (loading/saving, split lists), `src/evaluation.py` (the single evaluation loop: output interface checks, per-image PSNR/SSIM/runtime).
- `src/methods/baselines.py`: `identity`, `gamma` (per RGB channel), `clahe` (Lab L channel, 8-bit OpenCV CLAHE). `src/methods/__init__.py`: registry; parameters come from `configs/baselines.yaml`.
- `scripts/sweep_baselines.py`: val-only sweeps, selection by mean val PSNR, writes the chosen values to the config.
  - gamma: 0.15–0.80, step 0.05 → `results/sweeps/gamma_sweep_val.csv`
  - CLAHE: clip_limit ∈ {1, 2, 3, 4} × tile_grid ∈ {4, 8, 16} → `results/sweeps/clahe_sweep_val.csv`
  - Runtime: ~3 min on the laptop CPU.
- `scripts/evaluate.py --method NAME --split val|test`: images → `results/NAME/SPLIT/`, per-image CSV → `results/NAME_SPLIT_metrics.csv`, summary row → `results/summary_SPLIT.csv`. The test split requires `--allow-test` (verified that it refuses without it).

**Results (val, 50 images)**

| method | params | PSNR (dB) | SSIM | ms/image |
|---|---|---|---|---|
| identity | – | 7.47 ± 1.99 | 0.169 ± 0.093 | 0.4 |
| gamma_fixed | γ = 1/2.2 | 12.85 ± 4.15 | 0.563 ± 0.172 | 7.2 |
| gamma_tuned | γ = 0.25 | **16.94 ± 2.88** | **0.613 ± 0.139** | 6.9 |
| clahe | clip 4.0, tile 4×4 | 10.23 ± 2.84 | 0.451 ± 0.145 | 5.8 |

**Observations**
- The gamma optimum (0.25) lies inside the swept range; the PSNR curve peaks at 0.25 and SSIM at 0.30.
- Visually, gamma_tuned is the closest in brightness to the target but strongly amplifies sensor noise and has a slight colour cast → motivates the denoising step in v1.
- CLAHE barely raises global brightness (it redistributes contrast locally), hence its low PSNR on these very dark images.

**Open issue:** the best CLAHE setting is at the edge of the grid (largest clip limit, smallest tile size; PSNR increases monotonically in that direction), so the true optimum may lie outside the grid. Waiting for the user's decision on whether to extend it.

## 2026-11-20 — Phase 2 follow-up: extended CLAHE sweep
The first CLAHE grid had its best value at the edge (clip 4, tile 4), so it was extended twice (user decision), merging all runs into `results/sweeps/clahe_sweep_val.csv` (30 settings; `--only clahe --append` options added to the sweep script, which also now warns when the best value is at a grid edge):
- Extension 1: clip ∈ {4, 6, 8, 12, 16} × tile ∈ {2, 4} → best clip 16, tile 2 (15.19 dB), again at the edge in both.
- Extension 2: clip ∈ {16, 24, 32, 48, 64} × tile ∈ {1, 2} → **best clip 24, tile 1 (15.98 dB, SSIM 0.482)**. The clip limit is now an interior optimum (16 → 15.58, 32 → 15.96). tile = 1 is still at the edge but cannot go lower.

Interpretation: on these very dark images, selecting by PSNR pushes CLAHE towards a *global* clipped histogram equalization (tile 1 = one tile for the whole image), because PSNR mostly rewards raising overall brightness. SSIM moves the other way (highest ~0.52 at clip 8, tile 2), i.e. stronger equalization also amplifies noise/structure errors. The selection rule (val PSNR) was kept as agreed.

Updated val table: identity 7.47 / 0.169, gamma_fixed 12.85 / 0.563, gamma_tuned 16.94 / 0.613, clahe 15.98 / 0.482 (PSNR dB / SSIM).

## 2026-11-20 — Phase 3: v1 classical pipeline

**What was done**
- `src/methods/v1_classical.py`: [denoise pre] → RGB→Lab/HSV → curve on the brightness channel (fixed γ, or auto γ = log(target_mean)/log(mean brightness), clamped to [0.05, 1]) → CLAHE on the brightness channel → back to RGB → [denoise post]. Denoising (NLM or bilateral) acts on the full RGB image. Every step has an `enabled` switch; all parameters live in `configs/v1.yaml`. Registered as method `v1`.
- Smoke tests: with all steps off the colour round trip is (near) lossless (Lab ≤ 1/255, HSV exact).
- `scripts/sweep_v1.py`: coordinate search on val (stages curve → CLAHE → denoise, repeated until a pass changes nothing), grid in `configs/v1_sweep.yaml`, selection by mean val PSNR. Parallel scoring over 4 processes (`ParallelEvaluator`, verified identical to serial scoring; uses `spawn` because `fork` deadlocked after OpenCV had started its thread pool).
  - Round 1 (`results/sweeps/v1_sweep_val_round1.csv`, 183 settings, 13 min): 18.82 dB / 0.803, best values at grid edges (CLAHE tile 2, bilateral pre σ_color 0.04), not converged after 2 passes.
  - Round 2 (`results/sweeps/v1_sweep_val_round2.csv`, grid extended: tile 1, σ_color up to 0.16; 190 settings, 14 min): **converged**.
- `scripts/ablation_v1.py` → `results/v1_ablation_val.csv`.

**Selected setting (`configs/v1.yaml`)**: Lab, auto γ with target_mean 0.45, CLAHE clip 1.5 / tile 1, bilateral denoising *before* brightening (σ_color 0.02, σ_space 5, d 9).

**Results (val, 50 images)**

| method | PSNR (dB) | SSIM | ms/image |
|---|---|---|---|
| identity | 7.47 ± 1.99 | 0.169 ± 0.093 | 0.4 |
| gamma_fixed | 12.85 ± 4.15 | 0.563 ± 0.172 | 7.2 |
| gamma_tuned | 16.94 ± 2.88 | 0.613 ± 0.139 | 6.9 |
| clahe | 15.98 ± 2.82 | 0.482 ± 0.129 | 6.0 |
| **v1** | **19.32 ± 3.43** | **0.799 ± 0.081** | 26.1 |

**Ablation (val; change vs. full v1)**

| variant | PSNR | SSIM | ΔPSNR | ΔSSIM |
|---|---|---|---|---|
| full | 19.32 | 0.799 | – | – |
| no_curve | 9.06 | 0.365 | −10.26 | −0.434 |
| no_clahe | 16.97 | 0.766 | −2.35 | −0.034 |
| no_denoise | 18.92 | 0.652 | −0.40 | −0.148 |
| curve_only | 16.86 | 0.704 | −2.46 | −0.095 |
| other_color_space (HSV) | 18.26 | 0.740 | −1.06 | −0.059 |

**Findings**
- The curve does the heavy lifting (−10 dB without it). Auto γ beat fixed γ in both colour spaces.
- CLAHE mainly adds PSNR (+2.3 dB), denoising mainly adds SSIM (+0.15).
- Denoise before vs. after brightening (best of each, round 1 pass 2): bilateral pre 18.82 > bilateral post 18.70; NLM pre 18.63 > NLM post 18.52 → **before** is better for both filters (noise is removed while it is still small). Caveat: the best NLM-pre h (6) and bilateral-post σ_color (0.3) were at the edges of their grids.
- Lab clearly beats HSV, especially in SSIM: brightening V keeps the saturation and thereby scales up colour noise.
- As with the CLAHE baseline, PSNR-based selection chose tile 1, i.e. a *global* contrast-limited histogram equalization rather than local contrast.
- Limitation: coordinate search, not a full grid → no guarantee of the global optimum.

**Open issues (found by visual inspection, not visible in the metrics)**
1. *Black blotches in dark regions.* Pixels that are exactly 0 in the dark input stay 0, while their neighbours with the smallest non-zero value are lifted to ~0.16–0.19 (γ ≈ 0.2 has an infinite slope at 0). Verified: 100 % of the near-black output pixels are pixels with L = 0 before the curve (19.5 % of 103.png, 5.9 % of 28.png; on average 2.2 % of val input pixels are exactly black, max 19 %).
2. *Strong desaturation.* Only L is brightened while Lab a/b are absolute chroma values, so colours fade: mean Lab chroma of v1 output 0.6–0.7 vs. 5.6–7.3 in the targets (two inspected images).
Waiting for the user's decision on whether to address these before Phase 4.
