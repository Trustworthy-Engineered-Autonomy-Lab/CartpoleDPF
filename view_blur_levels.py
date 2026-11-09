#!/usr/bin/env python3
"""
view_blur_levels.py
===================
Visualize the independent x-blur × theta-blur grid of a CartPole dataset
produced by generate_trajectories.py  (filenames: traj_bx{bx}_bth{bth}_ep{ei}.npz).

Builds a 5×5 grid at a single matched pole angle:
    rows    = theta-blur level (pole smear)
    columns = x-blur level     (cart smear)

Every cell shows the frame (from that bx,bth file group) whose pole angle is
closest to --target, so the pose is held ~constant across the whole grid and
the only things changing are the two blur magnitudes:
  • moving DOWN  a column  → pole (theta) smears more
  • moving RIGHT a row     → cart (x) smears more

Usage
-----
  python view_blur_levels.py --data-dir trajectory_data_cartpole_right \
      [--target 1.6] [--max-files 8] [--out blur_grid.png] [--seed 0]
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FNAME_RE = re.compile(r"traj_bx([0-9.]+)_bth([0-9.]+)_ep(\d+)\.npz")


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def discover(data_dir: str):
    """Return list of (blur_x, blur_theta, path) for every matching npz."""
    out = []
    for p in glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True):
        m = FNAME_RE.search(os.path.basename(p))
        if m:
            out.append((float(m.group(1)), float(m.group(2)), p))
    return out


def best_frame(paths, target, max_files, rng):
    """Across up to max_files of `paths`, return (path, idx, theta) closest to target."""
    if len(paths) > max_files:
        paths = list(rng.choice(paths, max_files, replace=False))
    best = (None, None, None, np.inf)
    for path in paths:
        theta = wrap(np.load(path, mmap_mode="r")["states"][:, 2].astype(np.float64))
        j = int(np.abs(wrap(theta - target)).argmin())
        d = float(abs(wrap(theta[j] - target)))
        if d < best[3]:
            best = (path, j, float(theta[j]), d)
    return best


def main():
    ap = argparse.ArgumentParser(description="Grid-view x-blur × theta-blur in a CartPole dataset.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--target", type=float, default=1.6,
                    help="Pole angle (rad) to hold ~constant across the grid "
                         "(mid-swing shows the smear best).")
    ap.add_argument("--max-files", type=int, default=8,
                    help="Max files scanned per (bx,bth) cell (bounds I/O).")
    ap.add_argument("--out", default="blur_grid.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = discover(args.data_dir)
    if not files:
        raise RuntimeError("No matching traj_bx*_bth*_ep*.npz files found.")

    bxs  = sorted({bx for bx, _, _ in files})
    bths = sorted({bth for _, bth, _ in files})
    # group paths by (bx, bth)
    groups: dict[tuple, list[str]] = {}
    for bx, bth, p in files:
        groups.setdefault((bx, bth), []).append(p)

    print(f"Dataset    : {args.data_dir}")
    print(f"x-blur cols: {[f'{v:.3f}' for v in bxs]}")
    print(f"θ-blur rows: {[f'{v:.3f}' for v in bths]}")
    print(f"target θ   : {args.target:+.2f} rad")

    rng = np.random.default_rng(args.seed)
    R, C = len(bths), len(bxs)
    fig, axes = plt.subplots(R, C, figsize=(2.3 * C, 2.5 * R), squeeze=False)

    for r, bth in enumerate(bths):            # rows: theta blur
        for c, bx in enumerate(bxs):          # cols: x blur
            ax = axes[r][c]
            paths = groups.get((bx, bth), [])
            if not paths:
                ax.text(0.5, 0.5, "missing", ha="center", va="center"); ax.axis("off"); continue
            path, idx, theta, _ = best_frame(paths, args.target, args.max_files, rng)
            img = np.load(path, mmap_mode="r")["images"][idx][0]   # (84, 84)
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"blur_x={bx:.2f}", fontsize=9)
            ax.set_xlabel(f"θ={theta:+.2f}", fontsize=8)
        axes[r][0].set_ylabel(f"blur_θ={bth:.2f}", fontsize=9, rotation=90, labelpad=8)

    fig.suptitle(f"x-blur (→) × theta-blur (↓)  at matched θ≈{args.target:+.2f} rad",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()