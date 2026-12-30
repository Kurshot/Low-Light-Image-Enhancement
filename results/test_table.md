# Final table (Phase 4: baselines and v1; Phase 6: v2)

Main method: **v1_fixed_blotch** (chosen for visual quality, not for PSNR; see PROGRESS.md).
All settings were fixed on val (50 images) before the single test run of each method (eval15, 15 images; v2 on 2026-12-30).

| method | val PSNR (dB) | val SSIM | test PSNR (dB) | test SSIM | ms/image (test) |
|---|---|---|---|---|---|
| identity | 7.47 ± 1.99 | 0.169 ± 0.093 | 7.77 ± 2.53 | 0.195 ± 0.092 | 0.4 |
| gamma_fixed | 12.85 ± 4.15 | 0.563 ± 0.172 | 13.28 ± 4.09 | 0.593 ± 0.123 | 6.9 |
| gamma_tuned | 16.94 ± 2.88 | 0.613 ± 0.139 | 16.87 ± 2.74 | 0.635 ± 0.099 | 6.4 |
| clahe | 15.98 ± 2.82 | 0.482 ± 0.129 | 15.47 ± 2.29 | 0.456 ± 0.090 | 7.3 |
| v1_original | 19.32 ± 3.43 | 0.799 ± 0.081 | 18.06 ± 3.15 | 0.765 ± 0.098 | 29.8 |
| v1_fixed | 19.93 ± 3.77 | 0.800 ± 0.083 | 18.69 ± 3.48 | 0.772 ± 0.093 | 34.4 |
| **v1_fixed_blotch (main)** | 19.18 ± 3.79 | 0.783 ± 0.091 | 18.58 ± 3.39 | 0.760 ± 0.087 | 35.8 |
| **v2 (U-Net, crop 384)** | 23.08 ± 4.40 | 0.871 ± 0.054 | 21.53 ± 3.71 | 0.832 ± 0.080 | 654.7 (CPU) |
