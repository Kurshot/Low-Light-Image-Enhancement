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
