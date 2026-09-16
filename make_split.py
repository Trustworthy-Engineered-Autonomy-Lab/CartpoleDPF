"""
make_split.py
=============
Creates a reproducible train / test split over a directory of .npz trajectory
files and writes it to a JSON manifest.

The manifest stores paths *relative to the project root* (the directory
containing this script, i.e. ``mountain-car-dpf/``).  This makes the manifest
portable: it stays valid after the project is moved or synced to a different
machine as long as the internal directory layout is preserved.

Usage
-----
    python make_split.py --data-dir data/trajectory_data_095 \\
                         --output   splits/split_095.json \\
                         [--train-ratio 0.9] [--seed 42]

    # Then pass the manifest to train.py:
    python train.py --split splits/split_095.json ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path


# ── path helpers ──────────────────────────────────────────────────────────────

# Project root = directory that contains script
PROJECT_ROOT = Path(__file__).resolve().parent


def to_relative(path: str | Path) -> str:
    """
    Return *path* as a POSIX string relative to PROJECT_ROOT.

    If the path is already relative it is resolved first so that ``../`` or
    ``./`` components are normalised away before relativising.
    """
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def to_absolute(rel: str) -> str:
    """Reconstruct an absolute path from a project-relative POSIX string."""
    return str(PROJECT_ROOT / rel)


# ── split logic ───────────────────────────────────────────────────────────────

def make_split(
    data_dir:    str,
    train_ratio: float,
    seed:        int,
) -> tuple[list[str], list[str]]:
    """
    Discover all .npz files under *data_dir*, shuffle deterministically, and
    return (train_files, test_files) as project-relative POSIX strings.
    """
    pattern   = os.path.join(data_dir, "**", "*.npz")
    all_files = sorted(glob.glob(pattern, recursive=True))

    if not all_files:
        raise FileNotFoundError(
            f"No .npz trajectory files found under '{data_dir}'.\n"
            "Run data_collection.py first and place the output there."
        )

    rng      = random.Random(seed)
    shuffled = list(all_files)
    rng.shuffle(shuffled)

    n_train     = max(1, int(len(shuffled) * train_ratio))
    train_files = shuffled[:n_train]
    test_files  = shuffled[n_train:]

    if not test_files:
        # Fallback: hold out the last ~10 % of train as a small test set.
        hold        = max(1, len(train_files) // 10)
        test_files  = train_files[-hold:]
        train_files = train_files[:-hold]

    # Convert to project-relative paths before returning.
    train_rel = [to_relative(p) for p in train_files]
    test_rel  = [to_relative(p) for p in test_files]
    return train_rel, test_rel


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create a reproducible train/test split manifest for DPF training."
    )
    p.add_argument(
        "--data-dir", required=True,
        help="Root directory (or subdirectory) containing .npz trajectory files.",
    )
    p.add_argument(
        "--output", required=True,
        help="Destination path for the JSON manifest (e.g. splits/split_095.json).",
    )
    p.add_argument(
        "--train-ratio", type=float, default=0.9,
        help="Fraction of files to use for training (default: 0.9).",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for the shuffle (default: 42).",
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite an existing manifest without prompting.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    out_path = Path(args.output)
    if out_path.exists() and not args.overwrite:
        print(
            f"ERROR: '{out_path}' already exists.  "
            "Pass --overwrite to replace it.",
            file=sys.stderr,
        )
        sys.exit(1)

    train_files, test_files = make_split(args.data_dir, args.train_ratio, args.seed)

    manifest = {
        "project_root": PROJECT_ROOT.as_posix(),   # informational only
        "train_ratio":  args.train_ratio,
        "seed":         args.seed,
        "n_train":      len(train_files),
        "n_test":       len(test_files),
        "train_files":  train_files,
        "test_files":   test_files,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"Split manifest written → {out_path}")
    print(f"  train : {len(train_files):>5d} files")
    print(f"  test  : {len(test_files):>5d} files")
    print(f"  seed  : {args.seed}")
    print(f"  paths : relative to {PROJECT_ROOT}")


if __name__ == "__main__":
    main()