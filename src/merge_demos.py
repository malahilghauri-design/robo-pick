"""Concatenate RoboPick demo files into one file.

The shipped model was trained on 1,687 demos: 433 from seeds 1000 to
1499 (data/demos.npz) and 1,254 from seeds 2000 to 3399
(data/demos2.npz). This script rebuilds that combined file.

Usage: python src/merge_demos.py data/demos.npz data/demos2.npz --out data/demos_all.npz
"""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    parts = {k: [] for k in ("images", "depths", "instrs", "targets")}
    for path in args.inputs:
        data = np.load(path)
        for key in parts:
            parts[key].append(data[key])
    merged = {k: np.concatenate(v) for k, v in parts.items()}
    np.savez_compressed(args.out, **merged)
    print(f"merged {len(args.inputs)} files, "
          f"{len(merged['targets'])} demos, into {args.out}")


if __name__ == "__main__":
    main()
