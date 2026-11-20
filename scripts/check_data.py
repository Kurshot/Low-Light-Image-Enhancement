"""LOL veri setinin doğru yerleştirildiğini ve doğru okunduğunu kontrol eder.

Yaptıkları:
  1. our485 (eğitim) ve eval15 (test) klasörlerinde dosya sayılarını sayar.
  2. Her 'low' görüntünün aynı adlı bir 'high' eşi olduğunu doğrular.
  3. Tüm görüntülerin boyutunu (beklenen: 600x400, 3 kanal) kontrol eder.
  4. Eğitim setinden birkaç çifti yan yana çizip PNG olarak kaydeder.

Not: Test setinin (eval15) içeriği burada görselleştirilmez; sadece sayısı ve
boyutu kontrol edilir. Test setine ayar yaparken bakmamak için (ROADMAP kural 4).

Kullanım:
  python scripts/check_data.py --data-root data/LOL --out results/data_check.png
"""
import argparse
import os
import random
import sys

import cv2
import matplotlib

matplotlib.use("Agg")  # Ekran gerektirmeyen çizim arka ucu (dosyaya kaydetmek için)
import matplotlib.pyplot as plt
import numpy as np


def list_pngs(folder):
    """Klasördeki .png dosyalarının adlarını sıralı liste olarak döndürür."""
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))


def read_rgb(path):
    """Görüntüyü okur ve RGB sırasına çevirir (OpenCV varsayılan olarak BGR okur)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Okunamadı: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def check_subset(root, name, expected_count, expected_hw):
    """Bir alt kümeyi (our485 ya da eval15) kontrol eder; sorun listesini döndürür."""
    problems = []
    low_dir = os.path.join(root, name, "low")
    high_dir = os.path.join(root, name, "high")
    low, high = list_pngs(low_dir), list_pngs(high_dir)

    print(f"[{name}] low: {len(low)}  high: {len(high)}  (beklenen: {expected_count})")
    if len(low) != expected_count or len(high) != expected_count:
        problems.append(f"{name}: dosya sayısı beklenenden farklı")

    # Eşleşme kontrolü: her karanlık görüntünün aynı adlı aydınlık eşi olmalı
    only_low, only_high = set(low) - set(high), set(high) - set(low)
    if only_low or only_high:
        problems.append(f"{name}: eşi olmayan dosyalar: low'da {sorted(only_low)[:5]}, high'da {sorted(only_high)[:5]}")
    else:
        print(f"[{name}] tüm low/high adları birebir eşleşiyor")

    # Boyut kontrolü: (yükseklik, genişlik, kanal)
    shapes = {}
    for sub, files in (("low", low), ("high", high)):
        for f in files:
            shape = read_rgb(os.path.join(root, name, sub, f)).shape
            shapes[shape] = shapes.get(shape, 0) + 1
    print(f"[{name}] bulunan boyutlar (Y, G, K): {shapes}")
    expected_shape = (expected_hw[0], expected_hw[1], 3)
    if set(shapes) != {expected_shape}:
        problems.append(f"{name}: beklenmeyen boyutlar var: {shapes}")
    return problems, low


def plot_pairs(root, files, n, seed, out_path):
    """Eğitim setinden rastgele (sabit seed'li) n çifti low | high olarak yan yana çizer."""
    rng = random.Random(seed)
    chosen = sorted(rng.sample(files, n))
    fig, axes = plt.subplots(n, 2, figsize=(9, 3 * n))
    for i, f in enumerate(chosen):
        low = read_rgb(os.path.join(root, "our485", "low", f))
        high = read_rgb(os.path.join(root, "our485", "high", f))
        # Ortalama parlaklık: low'un gerçekten çok karanlık olduğunu sayıyla da görelim
        for j, (img, tag) in enumerate(((low, "low"), (high, "high"))):
            axes[i, j].imshow(img)
            axes[i, j].set_title(f"{f} — {tag} (ort. parlaklık {img.mean() / 255:.3f})", fontsize=9)
            axes[i, j].axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=80)
    print(f"Çift görseli kaydedildi: {out_path}  (örnekler: {chosen})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--out", default="results/data_check.png")
    p.add_argument("--n-pairs", type=int, default=4, help="Çizilecek çift sayısı")
    p.add_argument("--height", type=int, default=400, help="Beklenen görüntü yüksekliği")
    p.add_argument("--width", type=int, default=600, help="Beklenen görüntü genişliği")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    hw = (args.height, args.width)
    problems_train, train_files = check_subset(args.data_root, "our485", 485, hw)
    problems_test, _ = check_subset(args.data_root, "eval15", 15, hw)
    plot_pairs(args.data_root, train_files, args.n_pairs, args.seed, args.out)

    problems = problems_train + problems_test
    if problems:
        print("\nSORUNLAR:")
        for pr in problems:
            print(" -", pr)
        sys.exit(1)
    print("\nTüm kontroller geçti.")


if __name__ == "__main__":
    main()
