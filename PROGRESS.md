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
