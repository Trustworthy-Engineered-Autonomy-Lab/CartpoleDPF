#!/usr/bin/env python3
"""
evaluate_decoder.py
===================
Evaluate an ObservationDecoder's reconstruction quality across datasets.

Four cases (decoder-side x data-side):
    left  decoder  @  left  data
    right decoder  @  right data
    left  decoder  @  right data   (cross)
    right decoder  @  left  data   (cross)

For each case:
  * average per-sample reconstruction MSE over N samples
  * a 5-panel comparison figure: the 2 highest-loss, 1 median-loss, and
    2 lowest-loss samples, each showing ORIGINAL (top) vs RECONSTRUCTION
    (bottom).

A "sample" is a single timestep frame (T, 1, 84, 84) -> one (1,84,84) image.
Samples are pooled from the WHOLE dataset behind a manifest (train + test).

Pipeline per sample:  image -> encoder -> encoding -> decoder -> reconstruction
(encoder and decoder both come from the same checkpoint).

Usage
-----
  python evaluate_decoder.py \
      --ckpt-left  output/checkpoints/best_model_left.pt \
      --ckpt-right output/checkpoints/best_model_right.pt \
      --split-left  splits/split_cartpole_left.json \
      --split-right splits/split_cartpole_right.json \
      --n-samples 3000 \
      --output-dir decoder_eval \
      [--batch-size 256] [--device cuda] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── path setup ─────────────────────────────────────────────────────────────
_SRC_DIR      = Path(__file__).resolve().parent
_PROJECT_ROOT = _SRC_DIR                      # this file sits at project root
sys.path.insert(0, str(_SRC_DIR))

from models.encoder import ObservationEncoder
from models.decoder import ObservationDecoder


# ── fixed hyperparameters (must match training config.yaml) ────────────────
CFG = dict(
    encoding_dim = 128,
    dropout      = 0.1,
)


def _abs(rel: str) -> str:
    return str(_PROJECT_ROOT / rel)


# ── model loading ───────────────────────────────────────────────────────────
def load_encoder_decoder(ckpt_path: str, device: torch.device):
    """
    Pull encoder + decoder sub-modules out of a full DPF checkpoint state_dict
    (keys prefixed 'encoder.' and 'decoder.').  Dropout set to 0 for eval.
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    sd   = ckpt.get("state_dict", ckpt)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]

    enc = ObservationEncoder(encoding_dim=CFG["encoding_dim"], dropout=0.0)
    dec = ObservationDecoder(encoding_dim=CFG["encoding_dim"])

    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    dec_sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}

    missing_e, unexpected_e = enc.load_state_dict(enc_sd, strict=False)
    missing_d, unexpected_d = dec.load_state_dict(dec_sd, strict=False)
    if missing_e or unexpected_e:
        print(f"  [enc] missing={list(missing_e)} unexpected={list(unexpected_e)}")
    if missing_d or unexpected_d:
        print(f"  [dec] missing={list(missing_d)} unexpected={list(unexpected_d)}")

    enc.to(device).eval()
    dec.to(device).eval()
    return enc, dec


# ── data loading ─────────────────────────────────────────────────────────────
def load_samples(manifest_path, n_samples, rng):
    """Sample n_samples frames without loading the whole dataset into RAM."""
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    rel_files = list(manifest.get("train_files", [])) + list(manifest.get("test_files", []))
    files = [_abs(p) for p in rel_files if os.path.exists(_abs(p))]

    # Pass 1: cheaply read only the per-file frame COUNT (no image data loaded).
    counts = []
    for path in files:
        with np.load(path) as d:
            counts.append(d["images"].shape[0])   # (T,1,84,84) -> T
    counts = np.array(counts)
    total  = int(counts.sum())
    print(f"    {manifest_path}: {len(files)} files, {total:,} frames")

    n = min(n_samples, total)
    # Pick n global frame indices, map each to (file, local frame).
    flat_idx = np.sort(rng.choice(total, n, replace=False))
    offsets  = np.concatenate([[0], np.cumsum(counts)])

    out = np.empty((n, 1, 84, 84), dtype=np.float32)
    fi = 0
    cache_path, cache_arr = None, None
    for k, gi in enumerate(flat_idx):
        # which file does global index gi fall in?
        while gi >= offsets[fi + 1]:
            fi += 1
        local = gi - offsets[fi]
        if cache_path != files[fi]:                # load a file only when needed
            cache_arr  = np.load(files[fi])["images"].astype(np.float32)
            cache_path = files[fi]
        out[k] = cache_arr[local]
    print(f"    sampled {n} / {total}")
    return out


# ── reconstruction ──────────────────────────────────────────────────────────
@torch.no_grad()
def reconstruct_and_score(enc, dec, images: np.ndarray, batch_size: int, device: torch.device):
    """
    Run image -> encoder -> decoder -> reconstruction, and compute per-sample MSE.

    Returns
    -------
    recons   : float32 (n, 84, 84)   reconstructed images
    losses   : float32 (n,)          per-sample mean-squared error
    """
    n = len(images)
    img_t = torch.from_numpy(images)                     # (n, 1, 84, 84)

    recons = np.empty((n, 84, 84), dtype=np.float32)
    losses = np.empty((n,), dtype=np.float32)

    for i0 in range(0, n, batch_size):
        i1  = min(i0 + batch_size, n)
        b   = img_t[i0:i1].to(device)                    # (b, 1, 84, 84)

        # encoder expects (B, C, H, W); decoder expects (B, T, E) or (B, E)?
        # ObservationDecoder.fc uses Unflatten(dim=2,...), which needs a 3-D
        # input (B, ?, E). We add a singleton "T" dim so shapes match training,
        # where encodings were (B, T, E). Here T=1.
        enc_out = enc(b)                                 # (b, E)
        enc_in  = enc_out.unsqueeze(1)                   # (b, 1, E)
        rec     = dec(enc_in)                            # (b, 1, 84, 84)  [see note]
        rec     = rec.view(-1, 1, 84, 84)                # normalize shape

        # per-sample MSE over pixels
        diff = (rec - b) ** 2                            # (b, 1, 84, 84)
        mse  = diff.mean(dim=(1, 2, 3))                  # (b,)

        recons[i0:i1] = rec.squeeze(1).cpu().numpy()
        losses[i0:i1] = mse.cpu().numpy()

    return recons, losses


# ── figure ───────────────────────────────────────────────────────────────────
def make_comparison_figure(images, recons, losses, title, out_path):
    """
    5 columns: [high-loss, high-loss, median-loss, low-loss, low-loss].
    Row 0 = originals, Row 1 = reconstructions.  Column titles show the loss.
    """
    order = np.argsort(losses)                           # ascending
    lo1, lo2   = order[0], order[1]                      # lowest
    hi1, hi2   = order[-1], order[-2]                    # highest
    med        = order[len(order) // 2]                  # median

    picks  = [hi1, hi2, med, lo1, lo2]
    labels = ["highest", "2nd highest", "median", "lowest", "2nd lowest"]

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4))
    for col, (idx, lab) in enumerate(zip(picks, labels)):
        axes[0, col].imshow(images[idx, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(f"{lab}\nMSE={losses[idx]:.4f}", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(recons[idx], cmap="gray", vmin=0, vmax=1)
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("original",       fontsize=10)
    axes[1, 0].set_ylabel("reconstruction", fontsize=10)
    # re-enable y-labels (axis off hides them); use text instead
    fig.text(0.005, 0.72, "ORIGINAL",       rotation=90, va="center", fontsize=11, fontweight="bold")
    fig.text(0.005, 0.29, "RECONSTRUCTION", rotation=90, va="center", fontsize=11, fontweight="bold")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0.02, 0, 1, 0.96])
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Decoder reconstruction evaluation across datasets.")
    p.add_argument("--ckpt-left",   required=True)
    p.add_argument("--ckpt-right",  required=True)
    p.add_argument("--split-left",  required=True)
    p.add_argument("--split-right", required=True)
    p.add_argument("--n-samples",   type=int, default=3000)
    p.add_argument("--batch-size",  type=int, default=256)
    p.add_argument("--output-dir",  default="decoder_eval")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)
    out    = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\nDevice     : {device}")
    print(f"N samples  : {args.n_samples} per dataset")
    print(f"Output     : {out.resolve()}")

    # ── load models ─────────────────────────────────────────────────────────
    print("\n-- Loading models --------------------------------------------------")
    print("  left checkpoint:")
    enc_L, dec_L = load_encoder_decoder(args.ckpt_left, device)
    print("  right checkpoint:")
    enc_R, dec_R = load_encoder_decoder(args.ckpt_right, device)

    # ── load data (one draw per dataset, reused across decoders) ─────────────
    print("\n-- Sampling data ---------------------------------------------------")
    rng = np.random.RandomState(args.seed)
    imgs_L = load_samples(args.split_left,  args.n_samples, rng)
    imgs_R = load_samples(args.split_right, args.n_samples, rng)

    # ── four cases ──────────────────────────────────────────────────────────
    cases = [
        ("left_decoder__left_data",   enc_L, dec_L, imgs_L),
        ("right_decoder__right_data", enc_R, dec_R, imgs_R),
        ("left_decoder__right_data",  enc_L, dec_L, imgs_R),
        ("right_decoder__left_data",  enc_R, dec_R, imgs_L),
    ]

    summary = {}
    print("\n-- Reconstruction --------------------------------------------------")
    for name, enc, dec, imgs in cases:
        recons, losses = reconstruct_and_score(enc, dec, imgs, args.batch_size, device)
        avg = float(losses.mean())
        summary[name] = {
            "avg_mse":    avg,
            "median_mse": float(np.median(losses)),
            "min_mse":    float(losses.min()),
            "max_mse":    float(losses.max()),
            "n":          int(len(losses)),
        }
        print(f"  {name:<28}  avg MSE = {avg:.5f}  "
              f"(median {np.median(losses):.5f}, min {losses.min():.5f}, max {losses.max():.5f})")

        make_comparison_figure(
            imgs, recons, losses,
            title=name.replace("__", "  @  ").replace("_", " "),
            out_path=str(out / f"{name}_compare.png"),
        )

    with open(out / "decoder_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # ── compact stdout table ────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(f"{'case':<28}{'avg_mse':>12}{'median_mse':>14}")
    print("-" * 60)
    for name, s in summary.items():
        print(f"{name:<28}{s['avg_mse']:>12.5f}{s['median_mse']:>14.5f}")
    print("-" * 60)

    print(f"\nFigures  -> {out}/<case>_compare.png")
    print(f"Summary  -> {out}/decoder_summary.json")


if __name__ == "__main__":
    main()