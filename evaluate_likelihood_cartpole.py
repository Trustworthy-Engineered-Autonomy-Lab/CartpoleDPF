#!/usr/bin/env python3
"""
evaluate_likelihood_cartpole.py
===============================
Likelihood-estimator analysis for CartPole DPF models.

Unlike the MountainCar version (position-only, a single N×N matrix), the
CartPole likelihood network consumes a 3-vector [x, sin θ, cos θ].  x and θ
are the real degrees of freedom, so this script produces TWO conditional
sweeps per (model, dataset):

  x-sweep      θ of the candidate particle is fixed at the sample's ground-truth
               θ_i, and x is swept over the candidate positions x_j:
                   L_x[i, j] = likelihood( enc_i, [x_j, sin θ_i, cos θ_i] )
               Linear axis; diagonal (i == j) = correct.  Directly analogous to
               the MountainCar matrix.

  theta-sweep  x of the candidate particle is fixed at the sample's ground-truth
               x_i, and θ is swept over the candidate angles θ_j:
                   L_θ[i, j] = likelihood( enc_i, [x_i, sin θ_j, cos θ_j] )
               PERIODIC axis on [-π, π]; the "diagonal" wraps, and offset is the
               wrapped angular difference.

Candidate values (the j axis) are the ground-truth (x, θ) of every sample —
the same convention the MountainCar matrix uses for position.

Datasets are NOT pooled.  Each model is evaluated separately on every provided
split's test set (e.g. left and right), and every model is run against every
dataset (full cross-product of model-side × data-side).

Usage
-----
  python evaluate_likelihood_cartpole.py \
      --model-left  "output/checkpoints/final_model_left_*.pt" \
      --model-right "output/checkpoints/final_model_right_*.pt" \
      --split-left  splits/split_cartpole_left.json \
      --split-right splits/split_cartpole_right.json \
      --output-dir  eval_results_cartpole \
      [--max-samples 1500] [--batch-size 256] [--device cuda]

Argument rules
--------------
  --model-<tag>   Any suffix after '--model-' becomes the model group tag
                  (e.g. left, right, v2).  Value is a glob or a single path.
                  Repeatable.
  --split-<name>  Any suffix after '--split-' becomes the dataset name
                  (e.g. left, right).  Value is one manifest JSON.  Repeatable.
"""

from __future__ import annotations

import argparse
import glob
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
from tsne_torch import TorchTSNE as TSNE


# ── path setup ─────────────────────────────────────────────────────────────
_SRC_DIR      = Path(__file__).resolve().parent
_PROJECT_ROOT = _SRC_DIR                      # this file sits at project root
sys.path.insert(0, str(_SRC_DIR))

from models.encoder    import ObservationEncoder
from models.likelihood import LikelihoodEstimator
from models.proposer   import ParticleProposer
from models.decoder    import ObservationDecoder
from dpf               import DifferentiableParticleFilter


# ── fixed hyperparameters (must match training config.yaml) ────────────────
CFG = dict(
    encoding_dim        = 128,
    dropout             = 0.1,
    min_obs_likelihood  = 0.004,
    use_proposer        = True,
    propose_ratio       = 0.1,
    process_noise_x     = 0.05,
    process_noise_v     = 0.05,
    process_noise_theta = 0.05,
    process_noise_w     = 0.05,
)


# ── angle helpers ──────────────────────────────────────────────────────────
def wrap_np(a: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to [-π, π]."""
    return np.arctan2(np.sin(a), np.cos(a))


# ── model construction & loading ───────────────────────────────────────────
def build_dpf() -> DifferentiableParticleFilter:
    encoder    = ObservationEncoder(encoding_dim=CFG["encoding_dim"],
                                    dropout=CFG["dropout"])
    likelihood = LikelihoodEstimator(encoding_dim=CFG["encoding_dim"],
                                     min_obs_likelihood=CFG["min_obs_likelihood"])
    proposer   = ParticleProposer(encoding_dim=CFG["encoding_dim"],
                                  dropout=CFG["dropout"])
    decoder    = ObservationDecoder(encoding_dim=CFG["encoding_dim"])
    return DifferentiableParticleFilter(
        encoder             = encoder,
        decoder             = decoder,
        likelihood          = likelihood,
        proposer            = proposer,
        use_proposer        = CFG["use_proposer"],
        propose_ratio       = CFG["propose_ratio"],
        process_noise_x     = CFG["process_noise_x"],
        process_noise_v     = CFG["process_noise_v"],
        process_noise_theta = CFG["process_noise_theta"],
        process_noise_w     = CFG["process_noise_w"],
    )


def load_model(ckpt_path: str, device: torch.device) -> DifferentiableParticleFilter:
    """Build a DPF and load weights.  Handles raw / model_state_dict / state_dict."""
    dpf   = build_dpf()
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict):
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        elif "state_dict" in state:
            state = state["state_dict"]
    dpf.load_state_dict(state)
    dpf.to(device)
    dpf.eval()
    return dpf


# ── argument parsing ────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate CartPole DPF likelihood estimators (x-sweep + theta-sweep).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir",  default="eval_results_cartpole", metavar="DIR")
    p.add_argument("--max-samples", type=int, default=1500, metavar="N",
                   help="Max (image, GT-state) pairs sampled per dataset test set.")
    p.add_argument("--batch-size",  type=int, default=256, metavar="B")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)

    known, unknown = p.parse_known_args()

    # collect --model-<tag> and --split-<name> dynamically
    mp = argparse.ArgumentParser(add_help=False)
    model_tags: set[str] = set()
    split_names: set[str] = set()
    for tok in unknown:
        if tok.startswith("--model-"):
            tag = tok.lstrip("-").split("-", 1)[1].split("=")[0]
            if tag not in model_tags:
                mp.add_argument(f"--model-{tag}", dest=f"model_{tag}",
                                metavar="GLOB_OR_PATH")
                model_tags.add(tag)
        elif tok.startswith("--split-"):
            name = tok.lstrip("-").split("-", 1)[1].split("=")[0]
            if name not in split_names:
                mp.add_argument(f"--split-{name}", dest=f"split_{name}",
                                metavar="JSON")
                split_names.add(name)

    ns, remaining = mp.parse_known_args(unknown)
    if remaining:
        p.error(f"Unrecognised arguments: {remaining}")

    # model groups: tag -> list of checkpoint paths
    model_groups: dict[str, list[str]] = {}
    for tag in model_tags:
        pattern = getattr(ns, f"model_{tag}", None)
        if pattern is None:
            continue
        expanded = sorted(glob.glob(pattern)) or [pattern]
        model_groups[tag] = expanded
        print(f"  model group '{tag}': {len(expanded)} checkpoint(s)")
        for c in expanded:
            print(f"    {c}")

    # datasets: name -> manifest path
    datasets: dict[str, str] = {}
    for name in split_names:
        path = getattr(ns, f"split_{name}", None)
        if path is not None:
            datasets[name] = path
            print(f"  dataset '{name}': {path}")

    if not model_groups:
        p.error("Provide at least one --model-<tag>, e.g. --model-left 'ckpts/*.pt'")
    if not datasets:
        p.error("Provide at least one --split-<name>, e.g. --split-left split.json")

    known.model_groups = model_groups
    known.datasets     = datasets
    return known


# ── data loading (per dataset, NOT pooled) ─────────────────────────────────
def _abs(rel: str) -> str:
    return str(_PROJECT_ROOT / rel)


def load_test_samples(
    manifest_path: str,
    max_samples:   int,
    rng:           np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load test (image, GT-x, GT-θ) triples from a single manifest's test set.
    Trajectory structure is ignored — each timestep is an independent sample.

    Returns
    -------
    images    : float32  (N, 1, 84, 84)
    xs        : float32  (N,)   ground-truth cart position
    thetas    : float32  (N,)   ground-truth pole angle, wrapped to [-π, π]
    """
    with open(manifest_path) as fh:
        manifest = json.load(fh)

    test_files = [_abs(p) for p in manifest["test_files"]]
    imgs, xs, ths = [], [], []
    missing = 0

    for path in test_files:
        if not os.path.exists(path):
            missing += 1
            continue
        d = np.load(path)
        states = d["states"].astype(np.float32)          # (T, 4) = [x, v, θ, w]
        imgs.append(d["images"].astype(np.float32))      # (T, 1, 84, 84)
        xs.append(states[:, 0])                          # x
        ths.append(wrap_np(states[:, 2]))                # θ, wrapped

    loaded = len(test_files) - missing
    print(f"    {manifest_path}: {loaded}/{len(test_files)} files loaded"
          + (f"  [WARN {missing} missing]" if missing else ""))
    if not imgs:
        raise RuntimeError(f"No test samples found in {manifest_path}.")

    images = np.concatenate(imgs, axis=0)
    xs     = np.concatenate(xs,   axis=0).astype(np.float32)
    thetas = np.concatenate(ths,  axis=0).astype(np.float32)

    M = len(images)
    if M > max_samples:
        idx = rng.choice(M, max_samples, replace=False)
        idx.sort()
        images, xs, thetas = images[idx], xs[idx], thetas[idx]
        print(f"    subsampled {M} -> {max_samples}")
    else:
        print(f"    using all {M} samples")

    return images, xs, thetas


# ── likelihood matrices ────────────────────────────────────────────────────
@torch.no_grad()
def _encode_all(dpf, images, batch_size, device):
    img_t = torch.from_numpy(images).to(device)
    chunks = []
    for i0 in range(0, len(images), batch_size):
        chunks.append(dpf.encoder(img_t[i0:i0 + batch_size]))
    return torch.cat(chunks, dim=0)                       # (N, E)


@torch.no_grad()
def compute_sweep_matrices(
    dpf,
    images:     np.ndarray,
    xs:         np.ndarray,
    thetas:     np.ndarray,
    batch_size: int,
    device:     torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build both conditional sweep matrices.

      L_x[i, j] = lik( enc_i, [ x_j,   sin θ_i, cos θ_i ] )   # vary x, θ = GT_i
      L_θ[i, j] = lik( enc_i, [ x_i,   sin θ_j, cos θ_j ] )   # vary θ, x = GT_i

    Both are (N, N).  Column-chunked over j to bound memory at O(N·chunk·E).
    """
    N = len(images)
    encodings = _encode_all(dpf, images, batch_size, device)      # (N, E)
    E = encodings.shape[-1]

    x_t   = torch.from_numpy(xs).to(device)                       # (N,)
    th_t  = torch.from_numpy(thetas).to(device)                   # (N,)
    sin_i = torch.sin(th_t)                                       # (N,)  per-image GT
    cos_i = torch.cos(th_t)

    L_x = np.empty((N, N), dtype=np.float32)
    L_t = np.empty((N, N), dtype=np.float32)

    for j0 in range(0, N, batch_size):
        j1    = min(j0 + batch_size, N)
        chunk = j1 - j0

        # tile encodings: each of N images paired with `chunk` candidates
        enc_tile = (encodings.unsqueeze(1).expand(-1, chunk, -1)
                    .reshape(N * chunk, E))                       # (N*chunk, E)

        # ---- x-sweep: candidate x_j varies, θ fixed at GT_i ----
        xj = x_t[j0:j1].unsqueeze(0).expand(N, -1).reshape(N * chunk)      # (N*chunk,)
        si = sin_i.unsqueeze(1).expand(-1, chunk).reshape(N * chunk)        # GT_i broadcast
        ci = cos_i.unsqueeze(1).expand(-1, chunk).reshape(N * chunk)
        obs_x = torch.stack([xj, si, ci], dim=-1)                          # (N*chunk, 3)
        L_x[:, j0:j1] = dpf.likelihood(enc_tile, obs_x).reshape(N, chunk).cpu().numpy()

        # ---- θ-sweep: candidate θ_j varies, x fixed at GT_i ----
        xi = x_t.unsqueeze(1).expand(-1, chunk).reshape(N * chunk)          # GT_i broadcast
        sj = torch.sin(th_t[j0:j1]).unsqueeze(0).expand(N, -1).reshape(N * chunk)
        cj = torch.cos(th_t[j0:j1]).unsqueeze(0).expand(N, -1).reshape(N * chunk)
        obs_t = torch.stack([xi, sj, cj], dim=-1)                          # (N*chunk, 3)
        L_t[:, j0:j1] = dpf.likelihood(enc_tile, obs_t).reshape(N, chunk).cpu().numpy()

    return L_x, L_t


def normalize_rows(L: np.ndarray) -> np.ndarray:
    return L / np.maximum(L.sum(axis=1, keepdims=True), 1e-12)


# ── stats ──────────────────────────────────────────────────────────────────
def compute_stats(L: np.ndarray, L_norm: np.ndarray) -> dict:
    N    = L.shape[0]
    mask = ~np.eye(N, dtype=bool)

    def _s(M, pfx):
        diag = np.diag(M)
        off  = M[mask]
        return {
            f"{pfx}diag_mean"  : float(diag.mean()),
            f"{pfx}diag_median": float(np.median(diag)),
            f"{pfx}diag_std"   : float(diag.std()),
            f"{pfx}off_mean"   : float(off.mean()),
            f"{pfx}off_median" : float(np.median(off)),
            f"{pfx}disc_ratio" : float(diag.mean() / (off.mean() + 1e-9)),
        }

    s = _s(L, "")
    s.update(_s(L_norm, "norm_"))
    s["norm_diag_mean_x_N"] = float(s["norm_diag_mean"] * N)
    return s


# ── plots ──────────────────────────────────────────────────────────────────
def _title(name: str) -> str:
    return name.replace("__", "\n")


def plot_heatmap_x(L, xs, name, out_path, normalized=False):
    """x-sweep heatmap: linear position axis, sorted by GT x."""
    idx      = np.argsort(xs)
    L_sorted = L[np.ix_(idx, idx)]
    ps       = xs[idx]
    N        = len(xs)

    if normalized:
        vmin, vmax = 0.0, min(1.0, float(np.diag(L_sorted).mean()) * 4)
        cmap, clabel, tag = "plasma", "Row-normalised  L_norm[i,j]", " (row-normalised)"
    else:
        vmin, vmax = CFG["min_obs_likelihood"], 1.0
        cmap, clabel, tag = "viridis", "Raw likelihood  L[i,j]", " (raw)"

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(L_sorted, aspect="auto", origin="lower", cmap=cmap,
                   extent=[ps[0], ps[-1], ps[0], ps[-1]], vmin=vmin, vmax=vmax)
    ax.set_xlabel("Candidate cart position  x_j")
    ax.set_ylabel("Image GT position  x_i")
    ax.set_title(f"x-sweep (θ = GT){tag}\n{_title(name)}", fontsize=10)
    plt.colorbar(im, ax=ax, label=clabel)
    if normalized:
        fig.text(0.5, -0.02,
                 f"chance = 1/N = {1/N:.5f}  |  mean diag = {np.diag(L_sorted).mean():.5f}",
                 ha="center", fontsize=8, color="gray")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_theta(L, thetas, name, out_path, normalized=False):
    """θ-sweep heatmap: periodic angle axis on [-π, π], sorted by GT θ."""
    idx      = np.argsort(thetas)
    L_sorted = L[np.ix_(idx, idx)]
    ps       = thetas[idx]
    N        = len(thetas)

    if normalized:
        vmin, vmax = 0.0, min(1.0, float(np.diag(L_sorted).mean()) * 4)
        cmap, clabel, tag = "plasma", "Row-normalised  L_norm[i,j]", " (row-normalised)"
    else:
        vmin, vmax = CFG["min_obs_likelihood"], 1.0
        cmap, clabel, tag = "viridis", "Raw likelihood  L[i,j]", " (raw)"

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(L_sorted, aspect="auto", origin="lower", cmap=cmap,
                   extent=[ps[0], ps[-1], ps[0], ps[-1]], vmin=vmin, vmax=vmax)
    ax.set_xlabel("Candidate pole angle  θ_j  (rad)")
    ax.set_ylabel("Image GT angle  θ_i  (rad)")
    ax.set_title(f"θ-sweep (x = GT){tag}\n{_title(name)}", fontsize=10)
    plt.colorbar(im, ax=ax, label=clabel)
    if normalized:
        fig.text(0.5, -0.02,
                 f"chance = 1/N = {1/N:.5f}  |  mean diag = {np.diag(L_sorted).mean():.5f}  "
                 f"(θ axis is periodic; diagonal wraps)",
                 ha="center", fontsize=8, color="gray")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_vs_offset_x(L, xs, name, out_path, normalized=False):
    N     = len(xs)
    diffs = (xs[None, :] - xs[:, None]).ravel()
    liks  = L.ravel()

    bins = np.linspace(-4.8, 4.8, 97)                 # x range spans ±2.4 → offset ±4.8
    mids = 0.5 * (bins[:-1] + bins[1:])
    means = np.full(len(mids), np.nan)
    stds  = np.full(len(mids), np.nan)
    for k in range(len(mids)):
        m = (diffs >= bins[k]) & (diffs < bins[k + 1])
        if m.sum() > 1:
            means[k], stds[k] = liks[m].mean(), liks[m].std()
    valid = ~np.isnan(means)
    tag = " (row-normalised)" if normalized else " (raw)"

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(mids[valid], means[valid], lw=2, color="steelblue", label="mean")
    ax.fill_between(mids[valid], (means - stds)[valid], (means + stds)[valid],
                    alpha=0.25, color="steelblue", label="±1 std")
    ax.axvline(0, ls="--", color="tomato", lw=1.5, label="GT offset = 0")
    if normalized:
        ax.axhline(1.0 / N, ls=":", color="gray", lw=1.2, label=f"chance = {1/N:.5f}")
    ax.set_xlabel("x_j − x_i  (m)")
    ax.set_ylabel("Mean likelihood" + (" (norm)" if normalized else ""))
    ax.set_title(f"x-sweep vs position offset{tag}\n{_title(name)}", fontsize=10)
    if not normalized:
        ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_vs_offset_theta(L, thetas, name, out_path, normalized=False):
    """Offset uses WRAPPED angular difference; x axis on [-π, π]."""
    N     = len(thetas)
    diffs = wrap_np(thetas[None, :] - thetas[:, None]).ravel()   # wrapped Δθ
    liks  = L.ravel()

    bins = np.linspace(-np.pi, np.pi, 73)
    mids = 0.5 * (bins[:-1] + bins[1:])
    means = np.full(len(mids), np.nan)
    stds  = np.full(len(mids), np.nan)
    for k in range(len(mids)):
        m = (diffs >= bins[k]) & (diffs < bins[k + 1])
        if m.sum() > 1:
            means[k], stds[k] = liks[m].mean(), liks[m].std()
    valid = ~np.isnan(means)
    tag = " (row-normalised)" if normalized else " (raw)"

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(mids[valid], means[valid], lw=2, color="seagreen", label="mean")
    ax.fill_between(mids[valid], (means - stds)[valid], (means + stds)[valid],
                    alpha=0.25, color="seagreen", label="±1 std")
    ax.axvline(0, ls="--", color="tomato", lw=1.5, label="GT offset = 0")
    if normalized:
        ax.axhline(1.0 / N, ls=":", color="gray", lw=1.2, label=f"chance = {1/N:.5f}")
    ax.set_xlabel("wrapped(θ_j − θ_i)  (rad)")
    ax.set_ylabel("Mean likelihood" + (" (norm)" if normalized else ""))
    ax.set_title(f"θ-sweep vs angle offset{tag}\n{_title(name)}", fontsize=10)
    ax.set_xlim(-np.pi, np.pi)
    if not normalized:
        ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_diag_hist(L, name, out_path, N_total=0, normalized=False, which="x"):
    diag = np.diag(L)
    tag  = " (row-normalised)" if normalized else " (raw)"
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(diag, bins=40, color="steelblue", edgecolor="white", linewidth=0.4)
    ax.axvline(diag.mean(),     color="tomato",     ls="--", lw=1.5,
               label=f"mean   = {diag.mean():.5f}")
    ax.axvline(np.median(diag), color="darkorange", ls=":",  lw=1.5,
               label=f"median = {np.median(diag):.5f}")
    if normalized and N_total > 0:
        ax.axvline(1.0 / N_total, color="gray", ls="-.", lw=1.2,
                   label=f"chance = {1/N_total:.5f}")
    ax.set_xlabel(f"Self-likelihood ({which}-sweep){tag}")
    ax.set_ylabel("Count")
    ax.set_title(f"Self-likelihood distribution — {which}-sweep{tag}\n{_title(name)}",
                 fontsize=10)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


# ── stdout table ───────────────────────────────────────────────────────────
def print_table(all_stats: dict) -> None:
    cols = ["diag_mean", "disc_ratio", "norm_diag_mean_x_N", "norm_disc_ratio"]
    w = 20
    header = f"{'model @ data / sweep':<52}" + "".join(f"{c:>{w}}" for c in cols)
    sep = "-" * len(header)
    print("\n" + sep); print(header); print(sep)
    for key, s in all_stats.items():
        row = f"{key:<52}"
        for c in cols:
            row += f"{s[c]:>{w}.5f}"
        print(row)
    print(sep + "\n")

@torch.no_grad()
def compute_tsne(dpf, images : np.ndarray, thetas: np.ndarray, batch_size: int, device: torch.device, out_path : str):
    N = len(images)
    encodings = _encode_all(dpf, images, batch_size, device)
    tsne_viz = TSNE(30.0, 1000, 2, CFG["encoding_dim"], False)
    probabilities = tsne_viz.fit_transform(encodings)
    plt.scatter(probabilities[:,0], probabilities[:, 1], c=thetas.flatten(), cmap='viridis')
    plt.colorbar(label='Theta')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.savefig(f"{out_path}")
    plt.close()

# ── main ───────────────────────────────────────────────────────────────────
def main() -> None:
    args   = parse_args()
    rng    = np.random.RandomState(args.seed)
    device = torch.device(args.device)
    out    = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\nDevice      : {device}")
    print(f"Output      : {out.resolve()}")
    print(f"Max samples : {args.max_samples} (per dataset)")

    # ── load each dataset's test set once (reused across all models) ────────
    print("\n-- Loading test sets (kept separate) -------------------------------")
    data_cache: dict[str, tuple] = {}
    for name, manifest in args.datasets.items():
        print(f"  dataset '{name}':")
        data_cache[name] = load_test_samples(manifest, args.max_samples, rng)

    all_stats: dict[str, dict] = {}

    # ── full cross-product: every model on every dataset ────────────────────
    for tag, ckpts in args.model_groups.items():
        for ckpt_path in ckpts:
            ckpt_name = Path(ckpt_path).stem
            dpf = load_model(ckpt_path, device)

            for data_name, (images, xs, thetas) in data_cache.items():
                N = len(images)
                combo = f"{ckpt_name}__at_{data_name}"
                print(f"\n-- {ckpt_name}  @  data='{data_name}'  (N={N}) ------------")
                compute_tsne(dpf, images, thetas, args.batch_size, device, str(out / f"{combo}_tsne_plot.png"))    
                L_x, L_t = compute_sweep_matrices(
                    dpf, images, xs, thetas, args.batch_size, device
                )
                Lx_n = normalize_rows(L_x)
                Lt_n = normalize_rows(L_t)

                np.savez_compressed(
                    str(out / f"{combo}.npz"),
                    L_x=L_x, L_x_norm=Lx_n,
                    L_theta=L_t, L_theta_norm=Lt_n,
                    xs=xs, thetas=thetas,
                )

                sx = compute_stats(L_x, Lx_n)
                st = compute_stats(L_t, Lt_n)
                all_stats[f"{combo} :: x"]     = sx
                all_stats[f"{combo} :: theta"] = st

                print(f"    x-sweep : diag={sx['diag_mean']:.4f} disc={sx['disc_ratio']:.3f} "
                      f"| norm×N={sx['norm_diag_mean_x_N']:.3f}")
                print(f"    θ-sweep : diag={st['diag_mean']:.4f} disc={st['disc_ratio']:.3f} "
                      f"| norm×N={st['norm_diag_mean_x_N']:.3f}")

                # ── plots: x-sweep ──
                for normd in (False, True):
                    sfx = "norm" if normd else "raw"
                    mx  = Lx_n if normd else L_x
                    plot_heatmap_x(mx, xs, combo,
                                   str(out / f"{combo}_xsweep_heatmap_{sfx}.png"), normd)
                    plot_vs_offset_x(mx, xs, combo,
                                     str(out / f"{combo}_xsweep_offset_{sfx}.png"), normd)
                    plot_diag_hist(mx, combo,
                                   str(out / f"{combo}_xsweep_hist_{sfx}.png"),
                                   N_total=N, normalized=normd, which="x")
                # ── plots: θ-sweep ──
                for normd in (False, True):
                    sfx = "norm" if normd else "raw"
                    mt  = Lt_n if normd else L_t
                    plot_heatmap_theta(mt, thetas, combo,
                                       str(out / f"{combo}_thetasweep_heatmap_{sfx}.png"), normd)
                    plot_vs_offset_theta(mt, thetas, combo,
                                         str(out / f"{combo}_thetasweep_offset_{sfx}.png"), normd)
                    plot_diag_hist(mt, combo,
                                   str(out / f"{combo}_thetasweep_hist_{sfx}.png"),
                                   N_total=N, normalized=normd, which="theta")

            del dpf

    print_table(all_stats)

    with open(out / "summary_stats.json", "w") as fh:
        json.dump(all_stats, fh, indent=2)

    print(f"Matrices  -> {out}/<model>__at_<data>.npz")
    print(f"Plots     -> {out}/<model>__at_<data>_{{xsweep,thetasweep}}_"
          f"{{heatmap,offset,hist}}_{{raw,norm}}.png")
    print(f"Stats     -> {out}/summary_stats.json")


if __name__ == "__main__":
    main()