"""Split a validation (val) set off the training set (our485) with a fixed seed.

Why: all parameter selection and model tuning happens on val. The test set
(eval15) is used only once, at the very end, so the test result is not
"tuned to the test set" and stays an honest estimate.

Output (data/splits.json):
  {"seed": 42, "train": [...435 file names...], "val": [...50 file names...],
   "test": [...15 file names...]}
File names are identical in the low/ and high/ folders.

Usage:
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
    p.add_argument("--force", action="store_true", help="Overwrite an existing splits.json")
    args = p.parse_args()

    # The split is made once and must stay fixed; protect it from accidental changes
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} already exists. Use --force to overwrite it.")

    files = list_pngs(os.path.join(args.data_root, "our485", "low"))
    # Shuffle the sorted list with a fixed seed: the same seed always gives the same split
    rng = random.Random(args.seed)
    shuffled = files[:]
    rng.shuffle(shuffled)
    val = sorted(shuffled[: args.n_val])
    train = sorted(shuffled[args.n_val :])
    test = list_pngs(os.path.join(args.data_root, "eval15", "low"))

    assert not set(train) & set(val), "train and val must not overlap"
    splits = {"seed": args.seed, "train": train, "val": val, "test": test}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"Saved: {args.out}  train={len(train)}  val={len(val)}  test={len(test)}")


if __name__ == "__main__":
    main()
