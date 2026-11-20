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
