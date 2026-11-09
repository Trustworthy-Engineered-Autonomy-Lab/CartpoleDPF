#!/usr/bin/env python3
"""
evaluate_plots.py
=================
Two figures comparing the ORIGINAL CartPole DPF (nominal filter F_theta), the
CORRECTED DPF (corrected likelihood of coverage.py, paper eq. 10) and, optionally, a reference DPF trained on
the shifted data (e.g. the left-policy model when the main model was trained
on right-policy data).

Figure 1 -- mse_vs_state.png
    Average squared pose error (dx^2 + dtheta^2, theta wrapped) of the weighted
    particle mean against the ground-truth state, in three panels:
        vs cart position x,  vs pole angle theta,
        vs the HDR margin  log p_train(x, theta) - log tau_x  at the ground truth
    (margin < 0: the ground-truth state is OOD, z_x = 1).  The x / theta
    panels overlay the marginal density of the training poses in grey.
    The y axis can be log or linear (--mse-yscale).

Figure 2 -- likelihood_divergence.png
    How different the likelihoods are, using the "uniform spread of states"
    approach: for every evaluation image y, each model's likelihood is
    evaluated on a uniform (x, theta) grid of Kx * Ktheta poses and normalised
    into a distribution over the pose,
            P_model(x, theta | y)  proportional to  l_model(y | x_k, theta_k)
    (a uniform-prior posterior; any per-image scale c(y) cancels).
    For a (reference, candidate) pair we report, per image,
            KL( P_ref || P_cand )                    (joint, over the grid)
            W1_x      of the x marginals             (metres)
            W1_theta  of the theta marginals         (radians, circular W1)
    and plot the average against the image's ground-truth x, theta and HDR margin.
    Pairs:  original vs corrected (ref),
            original vs reference model (ref), corrected vs reference model (ref)
            [if --checkpoint-ref].
    Every model encodes the image with its own encoder.

Example
-------
  python evaluate_plots.py \
      --split-train splits/split_cartpole_right_decoupled_blur.json \
      --eval-split  splits/split_cartpole_left_decoupled_blur.json \
      --checkpoint  output/checkpoints/best_model_right.pt \
      --coverage    output/checkpoints/coverage_right.pt \
      --checkpoint-ref output/checkpoints/best_model_left.pt \
      --num-particles 200 --repeats 3 --mse-yscale linear --out-dir output/plots

The evaluation trajectories come from --eval-split (train + test files, like
the visualiser; use --test-only to restrict to test files).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from coverage import CoverageModel, X_MAX, X_MIN
from dataset import _abs
from train import build_dpf, load_config

COLOURS = {"orig": "tab:red", "corr": "tab:blue", "ref": "tab:green"}


def wrap_np(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ── data ───────────────────────────────────────────────────────────────────

def manifest_paths(path, train=True, test=True):
    with open(path) as fh:
        m = json.load(fh)
    names = (m.get("train_files", []) if train else []) + (m.get("test_files", []) if test else [])
    return [Path(n) if Path(n).is_absolute() else Path(_abs(n)) for n in names]


def load_traj(path):
    with np.load(path) as d:
        images = np.asarray(d["images"], dtype=np.float32)
        states = np.asarray(d["states"], dtype=np.float32)
        actions = np.asarray(d["actions"], dtype=np.float32).reshape(-1)
    if images.ndim == 3:
        images = images[:, None]
    T = min(len(images), len(states), len(actions))
    return images[:T], states[:T], actions[:T]


def training_poses(split_train, max_files=None, seed=0):
    paths = [p for p in manifest_paths(split_train) if p.exists()]
    if max_files and len(paths) > max_files:
        rng = np.random.RandomState(seed)
        paths = [paths[i] for i in rng.choice(len(paths), max_files, replace=False)]
    chunks = []
    for p in paths:
        with np.load(p) as d:
            chunks.append(d["states"][:, (0, 2)])
    pose = np.concatenate(chunks)
    pose[:, 1] = wrap_np(pose[:, 1])
    return pose


# ── models ─────────────────────────────────────────────────────────────────

def load_model(cfg, ckpt_path, device, use_proposer):
    m = build_dpf(cfg, use_proposer, device)
    ck = torch.load(ckpt_path, map_location=device)
    m.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    return m.eval()


def get_coverage(model, cfg, split, cov_path, device, seed):
    if cov_path and os.path.exists(cov_path):
        print(f"Loaded coverage statistics: {cov_path}")
        return CoverageModel.load(cov_path, device)
    cov = CoverageModel.fit_from_split(model, split, cfg, device, seed=seed)
    if cov_path:
        cov.save(cov_path)
    return cov


@torch.no_grad()
def hdr_margin(cov, pose, device):
    """log p_train - log tau_x at numpy poses (n, 2); < 0 means OOD state."""
    p = torch.from_numpy(np.ascontiguousarray(pose, dtype=np.float32)).to(device)
    return (cov.state_logdensity(p[:, 0], p[:, 1]) - cov.log_tau_x).cpu().numpy()


# ── figure 1: MSE vs state ─────────────────────────────────────────────────

@torch.no_grad()
def collect_errors(model, correction, files, N, repeats, seed, device):
    """
    Return (gt_poses (n, 2), sq_err_x (n,), sq_err_theta (n,)) pooled over
    files, time steps and repeats.
    """
    model.use_correction = correction
    model.eval()
    gts, ex, et = [], [], []
    for r in range(repeats):
        for i, f in enumerate(files):
            images, states, actions = load_traj(f)
            torch.manual_seed(seed + 1000 * r + i)          # same randomness for every variant
            part, wts, _, _ = model(torch.from_numpy(images)[None].to(device),
                                    torch.from_numpy(actions)[None].to(device), N)
            w = wts[0].unsqueeze(-1)
            est_x = (w * part[0, :, :, 0:1]).sum(1)[:, 0].cpu().numpy()
            est_t = torch.atan2((w * torch.sin(part[0, :, :, 2:3])).sum(1),
                                (w * torch.cos(part[0, :, :, 2:3])).sum(1))[:, 0].cpu().numpy()
            gts.append(np.stack([states[:, 0], wrap_np(states[:, 2])], 1))
            ex.append((est_x - states[:, 0]) ** 2)
            et.append(wrap_np(est_t - states[:, 2]) ** 2)
    return np.concatenate(gts), np.concatenate(ex), np.concatenate(et)


def bin_stat(x, y, edges):
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    mean = np.full(len(edges) - 1, np.nan)
    sem = np.full(len(edges) - 1, np.nan)
    cnt = np.zeros(len(edges) - 1, dtype=int)
    for b in range(len(edges) - 1):
        v = y[idx == b]
        cnt[b] = len(v)
        if len(v) > 0:
            mean[b] = v.mean()
            sem[b] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return mean, sem, cnt


def bin_axes(n_bins, cols):
    """(name, label, edges) for the three 'state' x-axes."""
    m = cols["m"]
    lo, hi = np.percentile(m, [1, 99]) if len(m) else (-1.0, 1.0)
    lo, hi = min(lo, -0.5), max(hi, 0.5)          # always show both sides of the boundary
    return [
        ("x", "Ground-truth cart position x (m)", np.linspace(X_MIN, X_MAX, n_bins + 1)),
        ("theta", "Ground-truth pole angle θ (rad)", np.linspace(-np.pi, np.pi, n_bins + 1)),
        ("m", "HDR margin log p(x, θ) - log τ_x at ground truth  (< 0: OOD state)",
         np.linspace(lo, hi, n_bins + 1)),
    ]


def state_columns(gt_pose, margin):
    return {"x": gt_pose[:, 0], "theta": gt_pose[:, 1], "m": margin}


def overlay_training(ax, key, train_pose, edges):
    """Grey marginal density of training poses on a twin axis (x / theta only)."""
    if key not in ("x", "theta"):
        ax.axvline(0.0, color="gray", ls=":", lw=1)
        return
    col = train_pose[:, 0] if key == "x" else train_pose[:, 1]
    tw = ax.twinx()
    tw.hist(col, bins=edges, density=True, color="gray", alpha=0.18, label="training density")
    tw.set_yticks([])
    tw.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)


def plot_mse(results, cols, train_pose, n_bins, out_png, out_csv, yscale="log"):
    axes_spec = bin_axes(n_bins, cols)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    rows = []
    for ax, (key, xlabel, edges) in zip(axes, axes_spec):
        centers = 0.5 * (edges[:-1] + edges[1:])
        overlay_training(ax, key, train_pose, edges)
        for mkey, (label, (_gt, ex, et)) in results.items():
            se = ex + et
            mean, sem, cnt = bin_stat(cols[key], se, edges)
            ok = cnt > 0
            ax.plot(centers[ok], mean[ok], "-o", ms=4, color=COLOURS[mkey], label=label)
            ax.fill_between(centers[ok], (mean - sem)[ok], (mean + sem)[ok],
                            color=COLOURS[mkey], alpha=0.15)
            mx, _, _ = bin_stat(cols[key], ex, edges)
            mt, _, _ = bin_stat(cols[key], et, edges)
            for c, m, s, a, b, n in zip(centers, mean, sem, mx, mt, cnt):
                rows.append([label, key, f"{c:.4f}", f"{m:.6g}", f"{s:.6g}", f"{a:.6g}", f"{b:.6g}", n])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Average squared pose error (m$^2$ + rad$^2$)")
        ax.set_yscale(yscale)
        if yscale == "linear":
            ax.set_ylim(bottom=0)    # the SEM band can dip below zero; MSE can't
        ax.grid(alpha=0.25, which="both")
    axes[0].legend(fontsize=9)
    fig.suptitle("Pose error vs state  (grey: training-pose density; dotted: HDR boundary)")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out_png, dpi=150); plt.close(fig)

    for mkey, (label, (_gt, ex, et)) in results.items():
        print(f"  {label:<26} RMSE pose = {np.sqrt((ex + et).mean()):.4f}   "
              f"x = {np.sqrt(ex.mean()):.4f} m   θ = {np.sqrt(et.mean()):.4f} rad")
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "bin_by", "bin_center", "mse_pose", "sem_pose", "mse_x", "mse_theta", "count"])
        w.writerows(rows)


# ── figure 2: likelihood divergence on a uniform (x, theta) grid ───────────

@torch.no_grad()
def grid_posteriors(model, cov, images, gx, gt, device, batch=32):
    """
    Normalised likelihood over the (x, theta) grid for each image,
    (n, Kx, Ktheta).  cov=None -> plain learned likelihood;
    cov given -> corrected likelihood.
    """
    X, TH = torch.meshgrid(gx, gt, indexing="ij")
    xs, ts = X.reshape(-1), TH.reshape(-1)
    K = xs.shape[0]
    if cov is not None:
        # state labels and xbar do not depend on the image: compute once per grid
        zx = cov.state_ood(xs, ts)
        bx, bt = cov.xbar(xs, ts)
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(device)
        enc = model.encoder(x)                                   # (b, E)
        b, E = enc.shape
        enc_flat = enc[:, None, :].expand(b, K, E).reshape(b * K, E)
        xb, tb = xs[None].expand(b, K), ts[None].expand(b, K)
        liks = model.likelihood_xtheta(enc_flat, xb.reshape(-1), tb.reshape(-1)).reshape(b, K)
        if cov is not None:
            liks = cov.correct(enc, xb, tb, liks, model.likelihood_xtheta,
                               zx=zx[None].expand(b, K),
                               xbar=(bx[None].expand(b, K), bt[None].expand(b, K)))
        p = liks / liks.sum(1, keepdim=True).clamp_min(1e-30)
        out.append(p.double().cpu().numpy().reshape(b, len(gx), len(gt)))
    return np.concatenate(out)


def kl_div(p, q, eps=1e-12):
    """KL(p || q) per image over the joint grid."""
    p = np.clip(p.reshape(len(p), -1), eps, None); q = np.clip(q.reshape(len(q), -1), eps, None)
    p = p / p.sum(1, keepdims=True); q = q / q.sum(1, keepdims=True)
    return (p * (np.log(p) - np.log(q))).sum(1)


def w1_line(p, q, dx):
    """1-D Wasserstein-1 per row (L1 distance between CDFs)."""
    return np.abs(np.cumsum(p, 1) - np.cumsum(q, 1)).sum(1) * dx


def w1_circle(p, q, dtheta):
    """Circular Wasserstein-1 per row: min_c sum |F - G - c| = |D - median(D)|."""
    D = np.cumsum(p, 1) - np.cumsum(q, 1)
    return np.abs(D - np.median(D, axis=1, keepdims=True)).sum(1) * dtheta


def divergences(P_ref, P_cand, dx, dtheta):
    return (kl_div(P_ref, P_cand),
            w1_line(P_ref.sum(2), P_cand.sum(2), dx),
            w1_circle(P_ref.sum(1), P_cand.sum(1), dtheta))


def plot_divergence(pairs, cols, n_bins, out_png, out_csv):
    axes_spec = bin_axes(n_bins, cols)
    metrics = [("KL", "KL(ref || candidate)"), ("W1_x", "W$_1$ of x marginals (m)"),
               ("W1_theta", "circular W$_1$ of θ marginals (rad)")]
    fig, axes = plt.subplots(3, 3, figsize=(19, 14))
    rows = []
    for name, (colour, vals) in pairs.items():
        for c, (key, xlabel, edges) in enumerate(axes_spec):
            centers = 0.5 * (edges[:-1] + edges[1:])
            stats = []
            for r, (mname, ylabel) in enumerate(metrics):
                mean, sem, cnt = bin_stat(cols[key], vals[r], edges)
                stats.append((mean, sem))
                ok = cnt > 0
                ax = axes[r, c]
                ax.plot(centers[ok], mean[ok], "-o", ms=4, color=colour, label=name)
                ax.fill_between(centers[ok], (mean - sem)[ok], (mean + sem)[ok], color=colour, alpha=0.15)
            for j, cc in enumerate(centers):
                rows.append([name, key, f"{cc:.4f}"]
                            + [f"{stats[r][0][j]:.6g}" for r in range(3)] + [cnt[j]])
        print(f"  {name:<46} mean KL = {vals[0].mean():.4f}   "
              f"mean W1_x = {vals[1].mean():.4f} m   mean W1_θ = {vals[2].mean():.4f} rad")
    for r, (mname, ylabel) in enumerate(metrics):
        for c, (key, xlabel, _) in enumerate(axes_spec):
            ax = axes[r, c]
            if key == "m":
                ax.axvline(0.0, color="gray", ls=":", lw=1)
            ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Likelihood divergence over a uniform (x, θ) grid of poses (normalised per image)")
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out_png, dpi=150); plt.close(fig)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "bin_by", "bin_center", "mean_kl", "mean_w1_x", "mean_w1_theta", "count"])
        w.writerows(rows)


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-train", required=True,
                    help="Training split of the main model (training poses, coverage fit)")
    ap.add_argument("--eval-split", required=True, help="Manifest whose trajectories are evaluated")
    ap.add_argument("--test-only", action="store_true", help="Use only test_files of --eval-split")
    ap.add_argument("--checkpoint", required=True, help="Main model (the one being corrected)")
    ap.add_argument("--coverage", default=None)
    ap.add_argument("--beta", type=float, default=None,
                    help="beta hyper-parameter of the correction (default: the fitted value)")
    ap.add_argument("--checkpoint-ref", default=None,
                    help="Optional reference model trained on the shifted (eval) data")
    ap.add_argument("--label", default="DPF", help="Name of the main model in legends")
    ap.add_argument("--ref-label", default="reference DPF (trained on eval data)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--num-particles", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3, help="Filter runs per trajectory")
    ap.add_argument("--max-files", type=int, default=50)
    ap.add_argument("--max-train-files", type=int, default=400,
                    help="Training files read for the grey training-density overlay")
    ap.add_argument("--max-frames", type=int, default=3000, help="Images used for the divergence figure")
    ap.add_argument("--grid-x", type=int, default=60, help="x points in the uniform pose grid")
    ap.add_argument("--grid-theta", type=int, default=60, help="θ points in the uniform pose grid")
    ap.add_argument("--bins", type=int, default=18, help="Bins on each x-axis")
    ap.add_argument("--mse-yscale", choices=["log", "linear"], default="log",
                    help="Y-axis scale of the MSE-vs-state plot")
    ap.add_argument("--no-proposer", action="store_true")
    ap.add_argument("--out-dir", default="output/plots")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent      # project root
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else root / args.config
    cfg = load_config(str(cfg_path))
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    N = args.num_particles

    main_m = load_model(cfg, args.checkpoint, device, use_proposer)
    cov = get_coverage(main_m, cfg, args.split_train, args.coverage, device, args.seed)
    if args.beta is not None:
        cov.set_beta(args.beta)
    print(f"Correction: alpha_hat = {cov.alpha:.4f}, beta = {cov.beta:.4f}")
    main_m.set_coverage(cov, enabled=False)
    ref_m = load_model(cfg, args.checkpoint_ref, device, use_proposer) if args.checkpoint_ref else None

    train_pose = training_poses(args.split_train, args.max_train_files, args.seed)
    files = [p for p in manifest_paths(args.eval_split, train=not args.test_only) if p.exists()]
    if not files:
        raise RuntimeError("No readable evaluation trajectories.")
    rng = np.random.RandomState(args.seed)
    if len(files) > args.max_files:
        files = [files[i] for i in sorted(rng.choice(len(files), args.max_files, replace=False))]
    print(f"Evaluation: {len(files)} trajectories | training x range "
          f"[{train_pose[:, 0].min():.3f}, {train_pose[:, 0].max():.3f}] | N={N}")

    # ── figure 1 ──
    print("\nFigure 1: MSE vs state")
    results = {
        "orig": (f"Original {args.label}", collect_errors(main_m, False, files, N, args.repeats, args.seed, device)),
        "corr": (f"Corrected {args.label}", collect_errors(main_m, True, files, N, args.repeats, args.seed, device)),
    }
    if ref_m is not None:
        results["ref"] = (args.ref_label, collect_errors(ref_m, False, files, N, args.repeats, args.seed, device))
    gt_pose = results["orig"][1][0]
    cols = state_columns(gt_pose, hdr_margin(cov, gt_pose, device))
    print(f"  fraction of evaluated frames with an OOD state: {(cols['m'] < 0).mean():.3f}")
    plot_mse(results, cols, train_pose, args.bins, out / "mse_vs_state.png", out / "mse_vs_state.csv",
             yscale=args.mse_yscale)

    # ── figure 2 ──
    print("\nFigure 2: likelihood divergence on a uniform (x, θ) grid")
    imgs, gts = [], []
    for f in files:
        im, st, _ = load_traj(f)
        imgs.append(im); gts.append(np.stack([st[:, 0], wrap_np(st[:, 2])], 1))
    imgs = np.concatenate(imgs); gts = np.concatenate(gts)
    if len(imgs) > args.max_frames:
        sel = np.sort(rng.choice(len(imgs), args.max_frames, replace=False))
        imgs, gts = imgs[sel], gts[sel]
    cols2 = state_columns(gts, hdr_margin(cov, gts, device))

    gx = torch.linspace(X_MIN, X_MAX, args.grid_x, device=device)
    gt = -np.pi + 2 * np.pi * torch.arange(args.grid_theta, device=device) / args.grid_theta
    dx = (X_MAX - X_MIN) / (args.grid_x - 1)
    dth = 2 * np.pi / args.grid_theta
    P_orig = grid_posteriors(main_m, None, imgs, gx, gt, device)
    P_corr = grid_posteriors(main_m, cov, imgs, gx, gt, device)
    pairs = {
        f"original vs corrected {args.label} (ref)": ("tab:purple", divergences(P_corr, P_orig, dx, dth)),
    }
    if ref_m is not None:
        P_ref = grid_posteriors(ref_m, None, imgs, gx, gt, device)
        pairs[f"original {args.label} vs reference (ref)"] = (COLOURS["orig"], divergences(P_ref, P_orig, dx, dth))
        pairs[f"corrected {args.label} vs reference (ref)"] = (COLOURS["corr"], divergences(P_ref, P_corr, dx, dth))
    plot_divergence(pairs, cols2, args.bins, out / "likelihood_divergence.png",
                    out / "likelihood_divergence.csv")

    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
