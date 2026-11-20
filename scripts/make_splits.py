"""Eğitim setinden (our485) sabit seed ile doğrulama (val) kümesi ayırır.

Neden: Parametre seçimi ve model ayarı val kümesinde yapılır. Test seti (eval15)
sadece en sonda bir kez kullanılır. Böylece test sonucu "test setine göre
ayarlanmış" olmaz ve dürüst kalır.

Çıktı (data/splits.json):
  {"seed": 42, "train": [...435 dosya adı...], "val": [...50 dosya adı...],
   "test": [...15 dosya adı...]}
Dosya adları low/ ve high/ klasörlerinde aynıdır.

Kullanım:
  python scripts/make_splits.py --data-root data/LOL --n-val 50 --seed 42
"""
import argparse
import json
import os
import random


def list_pngs(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/LOL")
    p.add_argument("--n-val", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/splits.json")
    p.add_argument("--force", action="store_true", help="Var olan splits.json üzerine yaz")
    args = p.parse_args()

    # Bölme bir kez yapılır ve sabit kalır; yanlışlıkla değiştirilmesin diye korunur
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} zaten var. Üzerine yazmak için --force kullan.")

    files = list_pngs(os.path.join(args.data_root, "our485", "low"))
    # Sıralı listeyi sabit seed ile karıştırıyoruz: aynı seed her zaman aynı bölmeyi verir
    rng = random.Random(args.seed)
    shuffled = files[:]
    rng.shuffle(shuffled)
    val = sorted(shuffled[: args.n_val])
    train = sorted(shuffled[args.n_val :])
    test = list_pngs(os.path.join(args.data_root, "eval15", "low"))

    assert not set(train) & set(val), "train ve val kesişmemeli"
    splits = {"seed": args.seed, "train": train, "val": val, "test": test}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"Kaydedildi: {args.out}  train={len(train)}  val={len(val)}  test={len(test)}")


if __name__ == "__main__":
    main()
