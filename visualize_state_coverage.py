#!/usr/bin/env python3
"""
visualize_state_coverage.py
===========================
State-space coverage plots for CartPole trajectory datasets.

For each dataset (identified by a split manifest) it produces:

  1. Histogram of all cart-position values x
  2. Histogram of all pole-angle values θ  (wrapped to [-π, π])
  3. 2D heatmap over an (x, θ) grid, coloured by the number of samples
     falling in each bin.

"Whole dataset" = the union of the manifest's train_files and test_files,
i.e. every .npz the split was built from.  Each timestep of every trajectory
is one independent sample.

Usage
-----
  python visualize_state_coverage.py \
      --split-left  splits/split_cartpole_left.json \
      --split-right splits/split_cartpole_right.json \
      --output-dir  state_coverage \
      [--x-bins 60] [--theta-bins 60] [--log-color]

  --split-<name>  Any suffix after '--split-' becomes the dataset name
                  (e.g. left, right).  Value is one manifest JSON.  Repeatable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


# ── path setup ─────────────────────────────────────────────────────────────
_SRC_DIR      = Path(__file__).resolve().parent
_PROJECT_ROOT = _SRC_DIR                      # this file sits at project root


def _abs(rel: str) -> str:
    return str(_PROJECT_ROOT / rel)


def wrap_np(a: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to [-π, π]."""
    return np.arctan2(np.sin(a), np.cos(a))


# CartPole state-space extents (from cartpole_swingup.py / dpf.py BOUNDS)
X_LO, X_HI       = -2.4, 2.4
THETA_LO, THETA_HI = -np.pi, np.pi


# ── argument parsing ────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="State-space coverage plots for CartPole datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", default="state_coverage", metavar="DIR")
    p.add_argument("--x-bins",     type=int, default=60,
                   help="Number of bins for x (histogram and heatmap).")
    p.add_argument("--theta-bins", type=int, default=60,
                   help="Number of bins for θ (histogram and heatmap).")
    p.add_argument("--color-scale", choices=["log", "gamma", "linear"],
                   default="log",
                   help="Colour scale for the 2D heatmap. 'log' (default) gives "
                        "each order of magnitude equal colour range; 'gamma' "
                        "power-compresses; 'linear' is raw counts.")
    p.add_argument("--gamma", type=float, default=0.5,
                   help="Exponent for --color-scale gamma (0.5 = sqrt; "
                        "smaller brightens the low end more).")
    p.add_argument("--cmap", default="turbo",
                   help="Matplotlib colormap. 'turbo'/'viridis' separate the "
                        "low count range far better than dark-ended maps.")

    known, unknown = p.parse_known_args()

    # collect --split-<name> dynamically
    mp = argparse.ArgumentParser(add_help=False)
    split_names: set[str] = set()
    for tok in unknown:
        if tok.startswith("--split-"):
            name = tok.lstrip("-").split("-", 1)[1].split("=")[0]
            if name not in split_names:
                mp.add_argument(f"--split-{name}", dest=f"split_{name}", metavar="JSON")
                split_names.add(name)

    ns, remaining = mp.parse_known_args(unknown)
    if remaining:
        p.error(f"Unrecognised arguments: {remaining}")

    datasets: dict[str, str] = {}
    for name in split_names:
        path = getattr(ns, f"split_{name}", None)
        if path is not None:
            datasets[name] = path
            print(f"  dataset '{name}': {path}")

    if not datasets:
        p.error("Provide at least one --split-<name>, e.g. --split-left split.json")

    known.datasets = datasets
    return known


# ── data loading ────────────────────────────────────────────────────────────
def load_all_states(manifest_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load every (x, θ) sample from the WHOLE dataset behind a manifest — the
    union of train_files and test_files.  Each trajectory timestep is one
    sample.  θ is wrapped to [-π, π].

    Returns
    -------
    xs     : float32 (M,)
    thetas : float32 (M,)
    """
    with open(manifest_path) as fh:
        manifest = json.load(fh)

    rel_files = list(manifest.get("train_files", [])) + list(manifest.get("test_files", []))
    files     = [_abs(p) for p in rel_files]

    xs_all, th_all = [], []
    missing = 0
    for path in files:
        if not os.path.exists(path):
            missing += 1
            continue
        d = np.load(path)
        states = d["states"].astype(np.float32)      # (T, 4) = [x, v, θ, w]
        xs_all.append(states[:, 0])
        th_all.append(wrap_np(states[:, 2]))

    loaded = len(files) - missing
    print(f"    {manifest_path}: {loaded}/{len(files)} files loaded"
          + (f"  [WARN {missing} missing]" if missing else ""))
    if not xs_all:
        raise RuntimeError(f"No samples found for manifest {manifest_path}.")

    xs     = np.concatenate(xs_all).astype(np.float32)
    thetas = np.concatenate(th_all).astype(np.float32)
    print(f"    total samples: {len(xs):,}")
    return xs, thetas


# ── plots ──────────────────────────────────────────────────────────────────
def plot_hist_x(xs, name, out_path, bins):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(xs, bins=bins, range=(X_LO, X_HI),
            color="steelblue", edgecolor="white", linewidth=0.3)
    ax.axvline(0.0, color="gray", ls=":", lw=1, alpha=0.7)
    ax.set_xlabel("cart position  x  (m)")
    ax.set_ylabel("sample count")
    ax.set_title(f"x distribution — dataset '{name}'\n"
                 f"N = {len(xs):,}  |  mean = {xs.mean():+.3f}  std = {xs.std():.3f}",
                 fontsize=10)
    ax.set_xlim(X_LO, X_HI)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_hist_theta(thetas, name, out_path, bins):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(thetas, bins=bins, range=(THETA_LO, THETA_HI),
            color="seagreen", edgecolor="white", linewidth=0.3)
    ax.axvline(0.0, color="tomato", ls="--", lw=1.2, alpha=0.8, label="upright (θ=0)")
    for seam in (-np.pi, np.pi):
        ax.axvline(seam, color="gray", ls=":", lw=1, alpha=0.6)
    ax.set_xlabel("pole angle  θ  (rad)")
    ax.set_ylabel("sample count")
    ax.set_title(f"θ distribution — dataset '{name}'\n"
                 f"N = {len(thetas):,}  (θ=±π is hanging down)",
                 fontsize=10)
    ax.set_xlim(THETA_LO, THETA_HI)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_heatmap_2d(xs, thetas, name, out_path, x_bins, theta_bins,
                    scale="log", gamma=0.5, cmap="turbo"):
    """
    2D (x, θ) density heatmap.

    scale : 'log'    — LogNorm; each order of magnitude gets equal colour range.
                       Best when a few bins dominate (default).
            'gamma'  — PowerNorm(gamma); compresses high counts, expands low.
                       `gamma < 1` brightens the low end (0.5 = sqrt).
            'linear' — raw counts (the crushed view you want to avoid).
    cmap  : a perceptually-ordered map with strong low-end separation.
            'turbo' or 'viridis' both spread the low range far better than
            'magma', whose dark end blends 0..10000 into near-black.
    """
    H, xedges, yedges = np.histogram2d(
        xs, thetas,
        bins=[x_bins, theta_bins],
        range=[[X_LO, X_HI], [THETA_LO, THETA_HI]],
    )
    # histogram2d: H[i, j] indexes [x_bin, theta_bin]; transpose so θ is the y-axis
    H = H.T
    hmax = H.max()

    # mask truly-empty bins so they render as the "bad" colour (distinct from
    # low-but-nonzero bins) instead of stealing the bottom of the colour range
    Hm = np.ma.masked_where(H == 0, H)

    base_cmap = plt.get_cmap(cmap).copy()
    base_cmap.set_bad(color="#101014")   # empty bins → near-black, clearly "0"

    if scale == "log" and hmax > 0:
        norm  = LogNorm(vmin=1, vmax=hmax)
        clab  = "samples per bin (log scale)"
        tag   = "  (log colour)"
    elif scale == "gamma" and hmax > 0:
        from matplotlib.colors import PowerNorm
        norm  = PowerNorm(gamma=gamma, vmin=0, vmax=hmax)
        clab  = f"samples per bin (γ={gamma} power scale)"
        tag   = f"  (γ={gamma} colour)"
    else:
        norm  = None
        clab  = "samples per bin (linear)"
        tag   = ""

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(
        Hm, origin="lower", aspect="auto", cmap=base_cmap, norm=norm,
        extent=[X_LO, X_HI, THETA_LO, THETA_HI],
        vmin=(None if norm else 0),
        interpolation="nearest",
    )
    ax.axhline(0.0, color="white", ls="--", lw=0.8, alpha=0.6)   # upright
    ax.set_xlabel("cart position  x  (m)")
    ax.set_ylabel("pole angle  θ  (rad)")
    ax.set_title(f"(x, θ) sample density — dataset '{name}'\n"
                 f"N = {len(xs):,}  |  {x_bins}×{theta_bins} bins"
                 f"  |  max bin = {int(hmax):,}{tag}",
                 fontsize=10)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(clab)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    out  = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\nOutput      : {out.resolve()}")
    print(f"x bins      : {args.x_bins}   θ bins: {args.theta_bins}")
    print(f"colour scale: {args.color_scale}"
          + (f" (γ={args.gamma})" if args.color_scale == "gamma" else "")
          + f"   cmap: {args.cmap}")

    summary: dict[str, dict] = {}

    for name, manifest in args.datasets.items():
        print(f"\n-- dataset '{name}' -------------------------------------------------")
        xs, thetas = load_all_states(manifest)

        plot_hist_x(xs, name, str(out / f"{name}_hist_x.png"), args.x_bins)
        plot_hist_theta(thetas, name, str(out / f"{name}_hist_theta.png"), args.theta_bins)
        plot_heatmap_2d(xs, thetas, name, str(out / f"{name}_heatmap_x_theta.png"),
                        args.x_bins, args.theta_bins,
                        scale=args.color_scale, gamma=args.gamma, cmap=args.cmap)

        summary[name] = {
            "n_samples":  int(len(xs)),
            "x_mean":     float(xs.mean()),
            "x_std":      float(xs.std()),
            "x_min":      float(xs.min()),
            "x_max":      float(xs.max()),
            "theta_mean": float(thetas.mean()),
            "theta_std":  float(thetas.std()),
            "theta_min":  float(thetas.min()),
            "theta_max":  float(thetas.max()),
        }
        print(f"    x     : mean={xs.mean():+.3f}  std={xs.std():.3f}  "
              f"range=[{xs.min():+.3f}, {xs.max():+.3f}]")
        print(f"    theta : mean={thetas.mean():+.3f}  std={thetas.std():.3f}  "
              f"range=[{thetas.min():+.3f}, {thetas.max():+.3f}]")

    with open(out / "coverage_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nPlots   -> {out}/<dataset>_{{hist_x,hist_theta,heatmap_x_theta}}.png")
    print(f"Summary -> {out}/coverage_summary.json")


if __name__ == "__main__":
    main()