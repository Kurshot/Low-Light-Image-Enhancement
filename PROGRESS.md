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

## 2026-11-20 — Phase 3 follow-up: v1_fixed (black-blotch fix + colour fix)

**Freezing the original first**: git tag `v1-original` (commit 8e2947d); `configs/v1_original.yaml`; outputs, tables, sweeps and configs copied to `results/archive/v1_original/` (read-only; PNGs on disk only, not in git).

**Implementation** (`src/methods/v1_classical.py`, one approach per fix):
- Blotch fix, `curve.epsilon`: offset gamma `((y+ε)^γ − ε^γ) / ((1+ε)^γ − ε^γ)` (finite slope at 0).
- Colour fix, `chroma.strength` s: Lab a/b multiplied by one per-image factor `(mean L_after / mean L_before)^s` (Lab only).
- Defaults ε = 0, s = 0 reproduce the original exactly — verified: val 19.320 dB / 0.7991, and all 50 output images are pixel-identical to the archived ones.
- New method `v1_fixed` with `configs/v1_fixed.yaml`; grid `configs/v1_fixed_sweep.yaml` (round-2 v1 grid + stages `epsilon`, `chroma`); `sweep_v1.py` got `--section` and configurable stages.

**Sweeps (val, selection by mean PSNR)**
- Try 1 (`results/sweeps/v1_fixed_sweep_val_try1.csv`): ε searched alone → ε = 0 always; even ε = 0.001 cost −0.9 dB. Diagnosis: ε makes the curve flatter near black, so the *whole image* gets darker (mean output brightness 0.43 → 0.38 at ε = 0.001; targets 0.46) while target_mean stayed fixed — a coordinate-search interaction, not a fair test.
- Final (`results/sweeps/v1_fixed_sweep_val.csv`, 309 settings, 20 min): ε searched **jointly** with target_mean ∈ [0.45, 0.80]. Still ε = 0 best (19.93); best ε > 0 is ε = 0.001 with target 0.60 (19.18 dB). Converged after 2 passes.
- Selected v1_fixed = original v1 settings + **chroma strength 0.5** (ε = 0). Chroma strength curve: 0 → 19.32, 0.25 → 19.64, 0.5 → 19.93, 0.75 → 19.12, 1.0 → 16.62 dB.

**Ablation (`results/v1_fixed_ablation_val.csv`)** — the blotch-fix rows use the best ε > 0 setting read from the sweep (ε = 0.001, target_mean 0.60):

| variant | PSNR | SSIM |
|---|---|---|
| v1_original (own tuned settings) | 19.32 | 0.799 |
| no fixes (= v1_original here) | 19.32 | 0.799 |
| only blotch fix | 18.65 | 0.781 |
| only colour fix (= v1_fixed) | **19.93** | **0.800** |
| both fixes | 19.19 | 0.783 |

Step ablation of v1_fixed: no_curve −10.89 dB, no_clahe −2.69, no_denoise −0.50 dB / −0.173 SSIM, curve_only −2.85, HSV −1.67.

**Figure** `results/figures/v1_original_vs_fixed.png` (val 522, 514 = most black input pixels; 713, 206 = random, seed 42; extra column = blotch fix ε = 0.001):
- Colour fix: clearly visible improvement (colour checker and toys regain colour), still less saturated than the targets.
- Blotch fix: in the target the blotchy regions are genuinely black objects (black bag). The artefact is the *neighbours* of zero pixels being lifted too much, not the zeros staying dark. With ε these regions become uniformly dark like the target: on the two blotch-heavy images SSIM rises (522: 0.535 → 0.627, 514: 0.679 → 0.728) and PSNR too. But ε changes the whole tone curve, so typical images get darker (206: 17.89 → 16.45 dB) and the mean val PSNR drops.

**Conclusion**: the colour fix works (+0.61 dB, SSIM unchanged, visibly better). The blotch fix, as designed, **does not pay off on average**: it helps the few images with many black pixels and hurts the majority, because it is a global curve change rather than a local one. Not tuned further (by agreement). v1_fixed val: 19.93 dB / 0.800.

## 2026-12-12 — Main method choice: v1_fixed_blotch

**Decision (user)**: the project's main method is **v1_fixed_blotch** = v1_fixed + black-blotch fix
(ε = 0.001, target_mean 0.60, chroma strength 0.5; all other settings as v1_fixed).
`configs/v1_fixed_blotch.yaml`, registered as method `v1_fixed_blotch` (`MAIN_METHOD` in `src/methods/__init__.py`).
`v1_original` is now also a registered method (reads the frozen `configs/v1_original.yaml`).

**Rationale: visual quality, not PSNR.** The blotch fix removes the speckled grey blotches in very dark
regions, which is the most visible artefact of v1. It is explicitly **not** the best method by the metrics:
val 19.18 dB (19.185) / 0.783 SSIM vs. v1_fixed 19.93 dB / 0.800 (re-measured with evaluate.py,
identical to the ablation row `both_fixes`; v1_original re-measured: 19.32 / 0.799, unchanged).
ε and target_mean were taken from the val sweep (best ε > 0 setting), not tuned on test.

## 2026-12-12 — Phase 4: test-set evaluation (eval15, single run)

All seven methods measured once on eval15 with the settings fixed on val (no re-tuning);
command log `results/test_run_log.txt`. Formatted table: `results/test_table.md`.

| method | val PSNR | val SSIM | test PSNR | test SSIM | ms/image |
|---|---|---|---|---|---|
| identity | 7.47 | 0.169 | 7.77 ± 2.53 | 0.195 ± 0.092 | 0.4 |
| gamma_fixed | 12.85 | 0.563 | 13.28 ± 4.09 | 0.593 ± 0.123 | 6.9 |
| gamma_tuned | 16.94 | 0.613 | 16.87 ± 2.74 | 0.635 ± 0.099 | 6.4 |
| clahe | 15.98 | 0.482 | 15.47 ± 2.29 | 0.456 ± 0.090 | 7.3 |
| v1_original | 19.32 | 0.799 | 18.06 ± 3.15 | 0.765 ± 0.098 | 29.8 |
| v1_fixed | 19.93 | 0.800 | **18.69 ± 3.48** | **0.772 ± 0.093** | 34.4 |
| **v1_fixed_blotch (main)** | 19.18 | 0.783 | 18.58 ± 3.39 | 0.760 ± 0.087 | 35.8 |

**Findings**
- All three v1 versions clearly beat every baseline on test (+1.2 to +1.8 dB and +0.13 SSIM over the best baseline, gamma_tuned).
- Val → test: v1 versions lose 0.6–1.3 dB, baselines stay roughly the same. Likely partly val-selection
  optimism (many settings tried on val) and partly the small test set (15 images, std ≈ 3.4 dB → standard error of the mean ≈ 0.9 dB).
- Ranking of the v1 versions: v1_fixed > v1_fixed_blotch > v1_original in PSNR, but the gap between v1_fixed and the main
  method shrinks from 0.75 dB (val) to 0.11 dB (test). SSIM: the main method is the lowest of the three (0.760).
- Per image (main vs. v1_fixed): PSNR better on 8/15, SSIM better on only 1/15.

**Figures** (`scripts/make_figures.py`, reads the saved outputs, nothing recomputed)
- `results/figures/test_comparison_{1,2,3}.png`: all 15 test images; input | gamma_fixed | gamma_tuned | clahe | v1_original | v1_fixed | v1_fixed_blotch (main, blue frame) | target.
- `results/figures/test_best_worst.png`: 3 best / 3 worst images of the main method by PSNR, with crops at the window of largest error.
- `results/figures/test_blackest_regions.png`: the 4 test images with the most exactly-black input pixels, cropped at the blackest window.

**Best and worst 3 (main method, test PSNR)** — brightness = mean RGB, chroma = mean Lab chroma, output / target
- Best: 22 (24.88 dB), 146 (23.55), 547 (21.48). Moderately dark scenes; overall brightness matches the target well
  (22: 0.51 / 0.53, 146: 0.53 / 0.53). Remaining error is mainly colour: saturated objects (red clothes, red fabric)
  are still much weaker than in the target (chroma 22: 3.5 / 11.5, 146: 6.4 / 13.1).
- Worst: 55 (13.19), 179 (13.55), 23 (15.23).
  - 55 and 23: **under-brightening**. The targets are much brighter than the result (55: 0.38 / 0.58, 23: 0.42 / 0.57);
    the auto-γ aims at one global target_mean (0.60 in the input-L sense) for every image, and these are among the darkest inputs
    (5.9 % and 4.4 % exactly black). Colour is also very weak (chroma 4.0 / 10.9, 3.9 / 11.9).
  - 179: **over-brightening + colour shift**. The target is a dark, strongly saturated scene (brightness 0.28), our result is 0.48;
    the pinks/magentas become pastel pink. Every method that aims at a fixed brightness is penalised here; gamma_fixed (weakest curve) is the best method on this image (20.46 dB).
  - Noise is not the dominant error in the worst cases; brightness mismatch and colour are.

**The blotch fix on test (honest note)**
- Visually it does what it was designed for: in the blackest regions (`test_blackest_regions.png`) the speckled black/grey
  pattern of v1_original / v1_fixed becomes a smooth dark area (clearest on 55 and 778).
- But on test the blotch-heavy images are mostly *not* helped by the metric: 55 −0.81 dB, 23 −1.11 dB, 778 −0.49 dB, only 493 +0.97 dB.
  Reason seen in the crops: in 55 and 23 the regions that are exactly black in the input are bright, coloured objects in the target
  (a box, folded clothes), so the information is lost in the input, and making them uniformly dark is smoother but not closer to the target.
  On val, the inspected blotch regions were genuinely black objects (black bag), which is why it helped there.
- So the visual argument for the main method holds for the artefact (no blotches), while the metrics on test place it between v1_fixed and v1_original.

**Not done**: optional item "own dark photos" (no photos provided yet).

## 2026-12-12 — Interim report draft and fact check

`report/interim_report.tex` (follows `BLG506E_Interim_Report_Template.tex`; figures from `scripts/make_report_figures.py` → `report/figures/`).
Method names in the report: v1-Base = `v1_original`, v1-C = `v1_fixed`, v1-CB = `v1_fixed_blotch` (main).
Not yet compiled: no LaTeX engine on the machine (tectonic install pending).

**Corrections found while fact-checking the report against code, sweep CSVs and data** (earlier entries are left as they were):
- Denoise order: the Phase 3 entry says "before is better for both filters". This holds for round 1 only. In round 2 (the converged search),
  bilateral pre was still best overall (19.32 vs. post 19.18), but for NLM *post* beat pre (18.97 vs. 18.92). Correct statement:
  bilateral-before-brightening was the best of the four variants in both rounds; the NLM order is not consistent.
- Input brightness: the Phase 1 entry ("~0.02–0.04") came from a few inspected pairs. Whole our485: low mean 0.060
  (5th–95th percentile 0.016–0.119, range 0.008–0.328), high mean 0.455; eval15: low 0.059, high 0.451.
- Chroma (mean Lab chroma, whole val set, instead of two images): v1_original 2.47, v1_fixed 7.78, v1_fixed_blotch 7.59, targets 10.68.
- ε = 0.001 is the smallest non-zero value of the ε grid {0.001 … 0.032}; smaller values were not tested.
- Verified unchanged: blotch mechanism (522/103: γ 0.186/0.201, smallest non-zero L/100 after denoising 1.2e-4 → 0.187/0.164 after the curve),
  val exactly-black pixels mean 2.21 %, max 19.0 %; auto γ beat fixed γ in both colour spaces in every pass of both rounds.

## 2026-12-23 — Plan change for v2: training on Kaggle GPU (user decision)
- v2 will be trained on a free Kaggle Notebook GPU instead of the laptop CPU. Workflow: code is written and sanity-checked
  (overfit test) locally on CPU, pushed to GitHub, trained on Kaggle (clones the repo; LOL uploaded as a private Kaggle dataset),
  and the best checkpoint is downloaded. Evaluation (val, then test once) stays local with the same `evaluate.py`, so the runtime
  column of every method is measured on the same laptop CPU.
- v2 is developed on the git branch `v2`; v1 files and results are not modified (v2 only adds new files and new summary rows).
- The interim report says training is CPU-bound; the final report must state the change.

## 2026-12-23 — Phase 5: paired data loader
**What was done**
- `src/dataset.py`:
  - `PairedCropDataset` (training): random aligned crops (default 96×96); the same window and the same augmentation
    (random horizontal/vertical flip and 90° rotation, i.e. the 8 symmetries of a square) for low and high.
    One epoch = `crops_per_image` (default 8) crops per training image → 3480 crops for 435 images.
  - `FullImageDataset` (validation): full 400×600 images, no augmentation.
  - Images are held in memory as uint8 (~0.6 GB for train) and converted to float32 tensors (3, H, W) in [0, 1] per sample.
    Random numbers come from torch so that DataLoader workers draw different crops.
- `scripts/check_dataset.py`: three checks; figure → `results/figures/v2_batch_check.png`.

**Checks**
1. Same-image test (the same image given as low and as high): all 21 750 augmented crops bit-identical → crop window and
   augmentation are shared exactly. PASS.
2. Shift test (edge-map correlation of brightened low vs. high at offsets up to ±4 px): best match at (0, 0) for 160/200
   random crops. The misses are mostly ±1 px. On full images: 406/435 pairs peak at (0, 0); 29 pairs peak at 1–3 px, a few clearly
   (677, 569, 701, 494, 495: correlation gain 43–79 %; consecutive numbers such as 494/495 and 568–571, i.e. the same capture sessions).
   Since check 1 proves the code is exact, this is a property of LOL: a small number of pairs are themselves shifted by 1–2 px
   (slight camera movement between the two exposures). Left as is (the val/test targets have the same property; at most a slight blur effect on training).
3. Visual check of one augmented batch: all 8 pairs show the same scene region, rotated/flipped together.

Validation dataset: 50 full images of shape (3, 400, 600). Note for Phase 6: 400 and 600 are divisible by 8, so a U-Net with
3 down-sampling levels needs no padding; with 4 levels, padding is required (600/16 is not an integer).

**Open issue:** None.

## 2026-12-23 — Phase 5 follow-up: crop size options (user decision)
The 96×96 default came from the CPU plan. With GPU training it is no longer a constraint, so the crop size becomes an
experiment: 128 / 256 / 384 crops and full images will be compared on val in Phase 6 (equal pixel budget), and the winner is the main v2 model.
- `PairedCropDataset(crop_size="full")`: whole 400×600 images; augmentation limited to flips and 180° rotation
  (a 90° rotation would change the shape and break batching). Default crop size is now 256.
- Checks re-run: same-image test PASS for crops (21 750) and for full images (1740, all of shape 3×400×600);
  shift test with 256 crops: best at (0, 0) in 188/200 (larger crops contain more edges, so the test is more reliable than with 96).

## 2026-12-25 — Phase 6 (part 1): model, loss, training script, sanity check, Kaggle smoke run
**Code**
- `src/methods/v2_unet.py`: U-Net, depth 3 (32/64/128/256 channels), LeakyReLU, no normalization, global-context branch
  (bottleneck features averaged over the whole image → 2-layer MLP → added to every position), sigmoid output.
  **2,057,251 parameters.** Reflect-pads to a multiple of 8. `enhance(image, cfg)` follows the common interface (checked with the
  evaluation loop's output validation); CPU inference ≈ 1.3 s per 400×600 image on the laptop (v1: ~36 ms).
- `src/losses.py`: L = L1 + λ(1 − SSIM), λ = 0.5 by default; the PyTorch SSIM matches `src/metrics.py` (0.9454 vs. 0.9454 on a test pair).
- `src/train_v2.py` + `configs/v2.yaml`: Adam (lr 2e-4), mixed precision on GPU, validation on the 50 full val images every epoch,
  best checkpoint by val loss, early stopping (patience 10), optional time limit. Equal pixel budget across crop sizes:
  crops per image = round(4 · 400·600 / crop²), batch ≈ 1 M pixels (crop 256: 15 crops/image, batch 15; full: 4 / 4) → 435 steps per epoch for both.
- `scripts/kaggle_build_kernel.py`: packs src/, configs/v2.yaml, data/splits.json and the sanity script into one Kaggle script
  (no GitHub token needed); runs on the private dataset `kursatsn/lol-v1-our485` (train+val only).
  Fix: Kaggle unpacked the archive without the top-level `our485/` folder (first two runs failed with "our485/ not found");
  the runner now finds the folder containing `low/` and `high/` and links it as `our485/`.

**Sanity check (overfit 8 fixed 128×128 crops, 2000 steps, Kaggle T4)** → `results/v2_runs/sanity_overfit_log.csv`
- PSNR 6.6 dB (input) → 32.7 dB, L1 0.200 → 0.013, SSIM 0.52 → 0.95, still improving (one transient spike at step 1000).
  Far above anything reachable on val → model, loss and optimizer work. 0.055 s/step on GPU (CPU: ~1.1 s/step).
  (The earlier local CPU run reached 28.8 dB after 600 steps; its log was overwritten.)

**Smoke runs (Kaggle, Tesla T4; only one of the two GPUs is used)** → `results/v2_runs/smoke*_{log.csv,summary.json}`
| run | epochs | best val PSNR | val SSIM (torch) | s/epoch |
|---|---|---|---|---|
| crop 256 | 3 | 19.22 | 0.806 | ~72 |
| full images | 2 | 18.16 | 0.773 | ~72 |
- After only 3 epochs (~4 min) the 256-crop model is already at the level of v1 on val (v1_fixed_blotch: 19.18 / 0.783; note: torch SSIM uses
  'valid' windows, final numbers will come from `evaluate.py`).
- Equal pixel budget → equal epoch time (~72 s) for crop and full runs, as intended.

## 2026-12-30 — Phase 6 (part 2): crop-size comparison on Kaggle (validation only)
Four runs, identical settings except the crop size; 2 in parallel, one per T4 (`scripts/kaggle_build_kernel.py` now starts one worker per GPU).
All four stopped by early stopping (patience 10). Logs → `results/v2_runs/{crop128,crop256,crop384,full}_*`.
Scores below: 50 val images, computed locally with `src/evaluation.py` (same code as v1).

| run | epochs (best) | minutes | PSNR | SSIM |
|---|---|---|---|---|
| crop 128 | 15 (5) | 17 | 20.14 | 0.822 |
| crop 256 | 50 (40) | 60 | 21.97 | 0.862 |
| **crop 384** | 54 (44) | 65 | **23.08** | **0.871** |
| full images | 59 (49) | 69 | 22.04 | 0.863 |
| v1_fixed (v1-C) | – | – | 19.93 | 0.800 |
| v1_fixed_blotch (v1-CB) | – | – | 19.18 | 0.783 |

- crop 384 is best. Mean paired PSNR difference (± standard error over images): +1.11 ± 0.51 vs. 256 (better on 34/50),
  +1.04 ± 0.56 vs. full (30/50), +3.90 ± 0.75 vs. v1-CB (43/50).
- Caveats: one seed per setting; val PSNR moves by about 1 dB between epochs, and the best epoch is selected on the same val images.
  The lead of 384 over 256/full is therefore likely but not certain. crop 128 stopped after 15 epochs and may be under-trained.
- Visual check of 5 val images (`results/figures/v2_crop_compare_val.png`): v2 has less noise and better colours than v1-CB; remaining errors are
  mostly global brightness (e.g. 141, 469: output brighter than the reference) and slight smoothing of fine detail.
- GPU quota after the runs: 2.19 h of 30 h used this week.

**Open issue:** None (v2 registered below).

## 2026-12-30 — Phase 6 (part 3): main v2 model and single test run
- User decision: crop 384 is the main v2 model → `checkpoints/v2_main.pt` (git-ignored; copy of `v2_crop384.pt`, sha256 starts with 8ceacce32994).
- `v2` registered in `src/methods/__init__.py` (PyTorch is imported only when v2 is used). `evaluate.py --method v2 --split val` reproduces 23.08 / 0.871.
- Single test run (eval15, 15 images), after all settings were fixed: **21.53 ± 3.71 dB / 0.832 ± 0.080**, 655 ms/image on the laptop CPU.
- Paired PSNR difference on test (± standard error): +2.94 ± 1.23 dB vs. v1_fixed_blotch (better on 10/15, SSIM better on 15/15);
  +2.83 ± 1.19 dB vs. v1_fixed (12/15, SSIM 14/15).
- v2 has lower PSNR than v1_fixed_blotch on 547, 748, 1, 22 and 493; largest loss 547 (14.91 vs. 21.48 dB).
- Test is about 1.6 dB below val, as expected: 15 different images, and the checkpoint and crop size were selected on val.
- Full-size sheets (input / v1-CB / v2 / reference): `results/v2_crop384/compare_test/` and `compare_val/`.

## 2026-12-30 — Finding: LOL scenes repeat between training and test
While preparing the v2 slides we compared the 15 test references with our 435 training references (ORB feature matching + RANSAC, then checked by eye).
- **13 of 15 test images have a training photo of the same scene** (e.g. test 780 ↔ train 779, 547 ↔ 546, 55 ↔ 53/54/56). Exceptions: 179 and 748.
- This comes from the official LOL v1 split. It can favour v2 (it may have learned the colours of these scenes); v1 learns no scenes.
  On the two unseen scenes v2 − v1-CB is +4.59 dB (179) and −2.47 dB (748): too few images for a conclusion.
- Our random train/val split probably has the same property (not measured).
- The slide about this was removed from the final deck; the conclusion slide still mentions the repeated scenes. The test scores are unchanged.

**Open issue:** how much of the v2 gain remains on new scenes is unknown; a scene-disjoint test would answer it.

## 2026-12-30 — Final upload
- Now tracked in git as well: result images, the trained model (`checkpoints/v2_main.pt`), Kaggle outputs and the generated Kaggle script.
- `presentation/slides.pdf`: final deck (23 slides); editable source in `presentation/source/`.
- Not in git: the LOL dataset (`data/LOL/`, third-party) and the virtual environment.
