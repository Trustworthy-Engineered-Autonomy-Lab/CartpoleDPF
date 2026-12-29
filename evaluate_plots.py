#!/usr/bin/env python3
"""
evaluate_plots.py
=================
Two figures comparing the ORIGINAL CartPole DPF (nominal filter F_theta), the
CORRECTED DPF (corrected likelihood of coverage.py, paper eq. 10) and, optionally, a reference DPF trained on
the shifted data (e.g. the left-policy model when the main model was trained
on right-policy data).

The filters are assessed ONLY on trajectories of a SHIFTED policy (never on the
policy the main model was trained on; its files are dropped).  ID / OOD are
properties of time steps, not of datasets (state_support.py): a time step of the
shifted policy is ID if its ground-truth pose (x, theta) lies in an (x, theta)
cell visited by the main model's TRAINING trajectories (>= --support-min-share of
its training poses), OOD otherwise; images are labelled through their pose (both
policies use the same blur / contrast conditions).  Errors and divergences are
reported on the ID time steps, the OOD time steps and all time steps (printed and
in summary.json).  These are ground-truth labels; the HDR margin of the third panel
is the coverage model's detector.

Figure 1 -- mse_vs_state.png
    Average squared pose error (dx^2 + dtheta^2, theta wrapped) of the weighted
    particle mean against the ground-truth state, in three panels:
        vs cart position x,  vs pole angle theta,
        vs the HDR margin  log p_train(x, theta) - log tau_x  at the ground truth
    (margin < 0: the detector labels the ground-truth state OOD, z_x = 1).  Green
    background of the x / theta panels: share of the evaluated time steps in each
    bin that are ID (darker = more ID).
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

Baselines (optional): --pf-perception adds the PF baseline (perception point
estimate + particle filter) to figure 1 and its Gaussian measurement likelihood
to figure 2; --kalmannet adds Latent-KalmanNet to figure 1 (it has no explicit
likelihood, so it is not in figure 2).

Cross evaluation: pass two of each (--split-train A B --checkpoint A B
--coverage A B ...).  For each policy P (the other being Q) the figures are
made in --out-dir/P_on_Q: P's filters on Q's test trajectories (the shifted
data), with Q's DPF -- trained on that policy -- as the reference; ID / OOD refer
to P's training set.  Every case also writes summary.json, and --out-dir gets
report.txt (the terminal output) and summary.json (all cases).

  python evaluate_plots.py \
      --split-train splits/split_cartpole_right_decoupled_blur.json splits/split_cartpole_left_decoupled_blur.json \
      --checkpoint  output/checkpoints/best_model_right.pt output/checkpoints/best_model_left.pt \
      --coverage    output/checkpoints/coverage_right.pt output/checkpoints/coverage_left.pt \
      --pf-perception output/baselines/pf/checkpoints/perception_right.pt output/baselines/pf/checkpoints/perception_left.pt \
      --kalmannet   output/baselines/kalmannet/checkpoints/kalmannet_right.pt output/baselines/kalmannet/checkpoints/kalmannet_left.pt \
      --out-dir output/plots_cross

Example (single mode)
---------------------
  python evaluate_plots.py \
      --split-train splits/split_cartpole_right_decoupled_blur.json \
      --eval-split  splits/split_cartpole_left_decoupled_blur.json \
      --checkpoint  output/checkpoints/best_model_right.pt \
      --coverage    output/checkpoints/coverage_right.pt \
      --checkpoint-ref output/checkpoints/best_model_left.pt \
      --num-particles 200 --repeats 3 --mse-yscale linear --out-dir output/plots

In single mode the evaluation trajectories come from --eval-split, the shifted
policy (train + test files; --test-only restricts to test files).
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
from state_support import add_support_args, support_from_args
from dataset import _abs
from train import build_dpf, load_config

COLOURS = {"orig": "tab:red", "corr": "tab:blue", "ref": "tab:green",
           "pf": "tab:brown", "knet": "tab:cyan"}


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


# ── models ─────────────────────────────────────────────────────────────────

def load_model(cfg, ckpt_path, device, use_proposer):
    m = build_dpf(cfg, use_proposer, device)
    ck = torch.load(ckpt_path, map_location=device)
    m.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    return m.eval()


def get_coverage(model, cfg, split, cov_path, device, seed, name=""):
    from evaluate import load_or_fit_coverage
    return load_or_fit_coverage(model, split, cov_path, cfg, device, seed, False, name)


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


def overlay_id_share(ax, key, cols, ins, edges, label):
    """x / theta panels: shade each bin by the share of evaluated time steps that are ID;
    HDR-margin panel: dotted line at the detector's boundary."""
    if key not in ("x", "theta"):
        ax.axvline(0.0, color="gray", ls=":", lw=1)
        return
    nb = len(edges) - 1
    idx = np.clip(np.digitize(cols[key], edges) - 1, 0, nb - 1)
    n = np.bincount(idx, minlength=nb)
    k = np.bincount(idx, weights=ins.astype(float), minlength=nb)
    share = np.divide(k, n, out=np.zeros(nb), where=n > 0)
    first = True
    for i in range(nb):
        if share[i] > 0:
            ax.axvspan(edges[i], edges[i + 1], color="tab:green", alpha=0.25 * share[i], lw=0,
                       label=label if first else None)
            first = False


def group_mse(ins, ex, et):
    """{group: dict(mse_pose, mse_x, mse_theta, rmse_pose, n)} for ID / OOD / all frames."""
    out = {}
    for g, m in (("id", ins), ("ood", ~ins), ("all", np.ones_like(ins))):
        n = int(m.sum())
        if n == 0:
            out[g] = dict(mse_pose=float("nan"), mse_x=float("nan"), mse_theta=float("nan"),
                          rmse_pose=float("nan"), n=0)
            continue
        mp = float((ex + et)[m].mean())
        out[g] = dict(mse_pose=mp, mse_x=float(ex[m].mean()), mse_theta=float(et[m].mean()),
                      rmse_pose=mp ** 0.5, n=n)
    return out


def plot_mse(results, cols, ins, label_id, n_bins, out_png, out_csv, yscale="log"):
    axes_spec = bin_axes(n_bins, cols)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    rows = []
    for ax, (key, xlabel, edges) in zip(axes, axes_spec):
        centers = 0.5 * (edges[:-1] + edges[1:])
        overlay_id_share(ax, key, cols, ins, edges, label_id)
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
    fig.suptitle("Pose error vs state on the shifted-policy data  (green: share of ID time steps; "
                 "dotted: detector HDR boundary)")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out_png, dpi=150); plt.close(fig)

    print(f"  {'filter':<44}{'RMSE pose ID':>14}{'OOD':>10}{'all':>10}{'x all (m)':>12}{'θ all (rad)':>13}")
    for mkey, (label, (_gt, ex, et)) in results.items():
        g = group_mse(ins, ex, et)
        print(f"  {label:<44}{g['id']['rmse_pose']:>14.4f}{g['ood']['rmse_pose']:>10.4f}"
              f"{g['all']['rmse_pose']:>10.4f}{np.sqrt(ex.mean()):>12.4f}{np.sqrt(et.mean()):>13.4f}")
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
        # state labels do not depend on the image: compute once per grid
        zx = cov.state_ood(xs, ts)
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
                               zx=zx[None].expand(b, K))
        p = liks / liks.sum(1, keepdim=True).clamp_min(1e-30)
        out.append(p.double().cpu().numpy().reshape(b, len(gx), len(gt)))
    return np.concatenate(out)


@torch.no_grad()
def pf_grid_posteriors(pf_filter, images, gx, gt, device, batch=64):
    """
    PF baseline: its Gaussian measurement likelihood on the perception point
    estimate, N(x_hat; x_k, sigma_x) N(wrap(theta_hat - theta_k); 0, sigma_theta),
    normalised over the same (x, theta) grid -> (n, Kx, Ktheta).
    """
    X, TH = torch.meshgrid(gx, gt, indexing="ij")
    xs, ts = X.reshape(-1), TH.reshape(-1)
    out = []
    for i in range(0, len(images), batch):
        liks = pf_filter.grid_likelihood(torch.from_numpy(images[i:i + batch]).to(device), xs, ts)
        p = liks / liks.sum(1, keepdim=True).clamp_min(1e-30)
        out.append(p.double().cpu().numpy().reshape(-1, len(gx), len(gt)))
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


# ── one (model, evaluated data) case ───────────────────────────────────────

def run_case(main, files, ref, args, cfg, device, out, N):
    """
    Both figures for the main policy's filters on `files`.
    main / ref: dicts with name, model (DPF), cov, support, baselines; ref may be None.
    `files` are shifted-policy trajectories; ID / OOD refer to main's training set.
    """
    out.mkdir(parents=True, exist_ok=True)
    cov, main_m = main["cov"], main["model"]
    lab = main["label"]
    support = main["support"]
    print(f"\n════ {out.name}: {lab} filters on {len(files)} shifted-policy trajectories (N={N})\n"
          f"  ID support ({main['name']} training set): {support.describe()}")

    # ── figure 1 ──
    print("Figure 1: MSE vs state")
    results = {
        "orig": (f"Original {lab}", collect_errors(main_m, False, files, N, args.repeats, args.seed, device)),
        "corr": (f"Corrected {lab}", collect_errors(main_m, True, files, N, args.repeats, args.seed, device)),
    }
    if "pf" in main["baselines"]:
        results["pf"] = (f"PF baseline ({main['name']})",
                         collect_errors(main["baselines"]["pf"], False, files, N, args.repeats, args.seed, device))
    if "kalmannet" in main["baselines"]:
        results["knet"] = (f"Latent-KalmanNet ({main['name']})",
                           collect_errors(main["baselines"]["kalmannet"], False, files, N, 1, args.seed, device))
    if ref is not None:
        results["ref"] = (ref["label"], collect_errors(ref["model"], False, files, N, args.repeats, args.seed, device))
    gt_pose = results["orig"][1][0]
    cols = state_columns(gt_pose, hdr_margin(cov, gt_pose, device))
    ins = support.contains(gt_pose[:, 0], gt_pose[:, 1])
    print(f"  time steps: ID (visited in training) {ins.mean():.3f}, OOD {1 - ins.mean():.3f};  "
          f"detector z_x = 1 on {(cols['m'] < 0).mean():.3f}")
    plot_mse(results, cols, ins, f"share of ID time steps ({main['name']} training poses)", args.bins,
             out / "mse_vs_state.png", out / "mse_vs_state.csv", yscale=args.mse_yscale)
    summary = {"id_fraction": float(ins.mean()), "detector_ood_state_fraction": float((cols["m"] < 0).mean()),
               "n_files": len(files), "id_support": support.to_dict(), "filters": {}}
    for k, (label, (_g, ex, et)) in results.items():
        summary["filters"][label] = group_mse(ins, ex, et)

    # ── figure 2 ──
    print("Figure 2: likelihood divergence on a uniform (x, θ) grid")
    rng = np.random.RandomState(args.seed)
    imgs, gts = [], []
    for f in files:
        im, st, _ = load_traj(f)
        imgs.append(im); gts.append(np.stack([st[:, 0], wrap_np(st[:, 2])], 1))
    imgs = np.concatenate(imgs); gts = np.concatenate(gts)
    if len(imgs) > args.max_frames:
        sel = np.sort(rng.choice(len(imgs), args.max_frames, replace=False))
        imgs, gts = imgs[sel], gts[sel]
    cols2 = state_columns(gts, hdr_margin(cov, gts, device))
    ins2 = support.contains(gts[:, 0], gts[:, 1])

    gx = torch.linspace(X_MIN, X_MAX, args.grid_x, device=device)
    gt = -np.pi + 2 * np.pi * torch.arange(args.grid_theta, device=device) / args.grid_theta
    dx = (X_MAX - X_MIN) / (args.grid_x - 1)
    dth = 2 * np.pi / args.grid_theta
    P_orig = grid_posteriors(main_m, None, imgs, gx, gt, device)
    P_corr = grid_posteriors(main_m, cov, imgs, gx, gt, device)
    P_pf = (pf_grid_posteriors(main["baselines"]["pf"], imgs, gx, gt, device)
            if "pf" in main["baselines"] else None)
    pairs = {f"original vs corrected {lab} (ref)": ("tab:purple", divergences(P_corr, P_orig, dx, dth))}
    if ref is not None:
        P_ref = grid_posteriors(ref["model"], None, imgs, gx, gt, device)
        pairs[f"original {lab} vs reference (ref)"] = (COLOURS["orig"], divergences(P_ref, P_orig, dx, dth))
        pairs[f"corrected {lab} vs reference (ref)"] = (COLOURS["corr"], divergences(P_ref, P_corr, dx, dth))
        if P_pf is not None:
            pairs[f"PF baseline ({main['name']}) vs reference (ref)"] = (COLOURS["pf"],
                                                                        divergences(P_ref, P_pf, dx, dth))
    elif P_pf is not None:
        pairs[f"PF baseline vs original {lab} (ref)"] = (COLOURS["pf"], divergences(P_orig, P_pf, dx, dth))
    plot_divergence(pairs, cols2, args.bins, out / "likelihood_divergence.png",
                    out / "likelihood_divergence.csv")
    summary["divergence"] = {}
    print(f"  {'pair':<52}{'KL ID':>9}{'KL OOD':>9}{'W1_x ID':>10}{'W1_x OOD':>10}{'W1_θ ID':>10}{'W1_θ OOD':>10}")
    for name, (_c, v) in pairs.items():
        d = {}
        for g, m in (("id", ins2), ("ood", ~ins2), ("all", np.ones_like(ins2))):
            nan = float("nan")
            d[g] = dict(mean_kl=float(v[0][m].mean()) if m.any() else nan,
                        mean_w1_x=float(v[1][m].mean()) if m.any() else nan,
                        mean_w1_theta=float(v[2][m].mean()) if m.any() else nan, n=int(m.sum()))
        summary["divergence"][name] = d
        print(f"  {name:<52}{d['id']['mean_kl']:>9.3f}{d['ood']['mean_kl']:>9.3f}{d['id']['mean_w1_x']:>10.4f}"
              f"{d['ood']['mean_w1_x']:>10.4f}{d['id']['mean_w1_theta']:>10.4f}{d['ood']['mean_w1_theta']:>10.4f}")
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    from evaluate import Tee, infer_name, per_policy

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-train", nargs="+", required=True,
                    help="Training split(s) of the main model(s); two = cross evaluation")
    ap.add_argument("--checkpoint", nargs="+", required=True, help="DPF checkpoint per training split")
    ap.add_argument("--coverage", nargs="*", default=None, help="coverage.pt per training split")
    ap.add_argument("--names", nargs="*", default=None,
                    help="policy name per split (default: left / right from the file name)")
    ap.add_argument("--pf-perception", nargs="*", default=None, help="PF baseline perception ckpt per split")
    ap.add_argument("--pf-noise", nargs="*", default=None, help="PF baseline noise JSON per split")
    ap.add_argument("--kalmannet", nargs="*", default=None, help="Latent-KalmanNet ckpt per split")
    ap.add_argument("--eval-split", default=None,
                    help="Single mode: manifest of the SHIFTED policy (the only data evaluated)")
    ap.add_argument("--test-only", action="store_true",
                    help="Single mode: use only test_files of --eval-split (cross mode always does)")
    ap.add_argument("--beta", type=float, default=None,
                    help="beta hyper-parameter of the correction (default: coverage.beta of --config)")
    ap.add_argument("--checkpoint-ref", default=None,
                    help="Single mode: reference model trained on the shifted (eval) data")
    ap.add_argument("--label", default=None, help="Single mode: name of the main model in legends")
    ap.add_argument("--ref-label", default="reference DPF (trained on eval data)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--num-particles", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3, help="Filter runs per trajectory")
    ap.add_argument("--max-files", type=int, default=50)
    ap.add_argument("--max-frames", type=int, default=3000, help="Images used for the divergence figure")
    ap.add_argument("--grid-x", type=int, default=60, help="x points in the uniform pose grid")
    ap.add_argument("--grid-theta", type=int, default=60, help="θ points in the uniform pose grid")
    ap.add_argument("--bins", type=int, default=18, help="Bins on each x-axis")
    ap.add_argument("--mse-yscale", choices=["log", "linear"], default="log",
                    help="Y-axis scale of the MSE-vs-state plot")
    add_support_args(ap)
    ap.add_argument("--no-proposer", action="store_true")
    ap.add_argument("--out-dir", default="output/plots")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent      # project root
    out = Path(args.out_dir if Path(args.out_dir).is_absolute() else root / args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / "report.txt")
    print("evaluate_plots.py\n  " + " ".join(sys.argv))

    n_pol = len(args.split_train)
    if n_pol not in (1, 2) or len(args.checkpoint) != n_pol:
        raise SystemExit("--split-train / --checkpoint: one each (single mode) or two each (cross mode)")
    cross = n_pol == 2
    if not cross and not args.eval_split:
        raise SystemExit("single mode needs --eval-split (the shifted policy)")
    if not cross and Path(args.eval_split).resolve() == Path(args.split_train[0]).resolve():
        raise SystemExit("--eval-split must be the SHIFTED policy, not --split-train")
    names = args.names or [infer_name(s) for s in args.split_train]
    covs = per_policy(args.coverage, n_pol, "--coverage")
    pfs = per_policy(args.pf_perception, n_pol, "--pf-perception")
    pf_noise = per_policy(args.pf_noise, n_pol, "--pf-noise")
    knets = per_policy(args.kalmannet, n_pol, "--kalmannet")

    device = torch.device(args.device)
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else root / args.config
    cfg = load_config(str(cfg_path))
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    N = args.num_particles

    pols = []
    for i in range(n_pol):
        m = load_model(cfg, args.checkpoint[i], device, use_proposer)
        cov = get_coverage(m, cfg, args.split_train[i], covs[i], device, args.seed, names[i])
        from coverage import beta_note, config_beta
        stored_beta = float(cov.beta)
        cov.set_beta(args.beta if args.beta is not None else config_beta(cfg, cov))
        print(f"[{names[i]}] correction: alpha_hat = {cov.alpha:.4f}, {beta_note(cov.beta, cov, stored_beta)}")
        m.set_coverage(cov, enabled=False)
        bl = {}
        if pfs[i]:
            from baselines.filters import load_pf_baseline
            bl["pf"] = load_pf_baseline(pfs[i], device, pf_noise[i], N)
        if knets[i]:
            from baselines.filters import load_kalmannet_baseline
            bl["kalmannet"] = load_kalmannet_baseline(knets[i], device)
        label = (args.label or "DPF") if not cross else f"{names[i]} DPF"
        pols.append(dict(name=names[i], split=args.split_train[i], model=m, cov=cov, baselines=bl,
                         label=label, support=support_from_args(args.split_train[i], args)))

    def pick(paths, train_split):
        own = set(manifest_paths(train_split))          # files of the model's own split: never evaluated
        paths = [p for p in paths if p.exists() and p not in own]
        if not paths:
            raise RuntimeError("No readable evaluation trajectories.")
        rng = np.random.RandomState(args.seed)
        if len(paths) > args.max_files:
            paths = [paths[i] for i in sorted(rng.choice(len(paths), args.max_files, replace=False))]
        return paths

    summaries = {}
    if cross:
        for i, p in enumerate(pols):
            q = pols[1 - i]
            shifted = pick(manifest_paths(q["split"], train=False), p["split"])
            ref = dict(model=q["model"], label=f"{q['name']} DPF (trained on this policy)")
            summaries[f"{p['name']}_on_{q['name']}"] = run_case(
                p, shifted, ref, args, cfg, device, out / f"{p['name']}_on_{q['name']}", N)
    else:
        p = pols[0]
        files = pick(manifest_paths(args.eval_split, train=not args.test_only), p["split"])
        ref = (dict(model=load_model(cfg, args.checkpoint_ref, device, use_proposer), label=args.ref_label)
               if args.checkpoint_ref else None)
        summaries["main"] = run_case(p, files, ref, args, cfg, device, out, N)

    with open(out / "summary.json", "w") as fh:
        json.dump(summaries, fh, indent=2)
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
