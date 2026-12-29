#!/usr/bin/env python3
"""
plot_error_vs_state.py
======================
Error of several filters against the ground-truth state on trajectories of a
SHIFTED policy (--eval-split; never the policy the main model was trained on).  By default
--max-files 400 trajectories are drawn at random (seed --seed) from the shifted policy's
test_files (--eval-files all also allows its train_files):

    Original   the nominal DPF                         (--checkpoint)
    Corrected  the same DPF with the corrected likelihood (coverage.py)
    Gated      the same DPF with OOD gating             (dpf.py, use_gating):
                 ID image   -> the learned likelihood for every particle
                 OOD image  -> proposer off, its slots filled with
                               motion-updated resampled particles
                               (init_particles_reset on the first frame);
                               OOD-state particles get the mean likelihood
                               of the ID particles (neither favoured nor
                               penalised)
    Ablations  the corrected DPF with one part switched off (--ablations, optional):
                 no_zx    every state treated as ID
                 no_zy    every image treated as ID
                 no_rates (1-beta)/(1-alpha) and beta/alpha replaced by 1
    PF         baseline: perception point estimate + conventional particle
               filter (baselines/pf; --pf-perception [--pf-noise], optional)
    KalmanNet  baseline: Latent-KalmanNet, DPF encoder architecture + 128 -> 3
               latent trained end-to-end with the gain (baselines/kalmannet;
               --kalmannet, optional)
    WoLF       baseline: the SAME trained Latent-KalmanNet with the WoLF measurement update
               (baselines/kalmannet/wolf_kalmannet.py; Duran-Martin et al., ICML 2024), nothing
               retrained.  c is swept: each --wolf-quantiles q sets c to the q-quantile of the
               unweighted filter's innovation norms on held-out trajectories of the TRAINING
               policy (test_files of --split-train; no evaluation data), or --wolf-c gives c
               directly.  Every c is in the tables / overall.csv; only --wolf-plot-quantile's
               (or the first --wolf-c) is drawn in the figures.  Needs --kalmannet.
    Reference  a DPF trained on the evaluated policy     (--checkpoint-ref, optional)
    KalmanNet / WoLF reference  the Latent-KalmanNet trained on the evaluated policy, plain and
               with WoLF (--kalmannet-ref, optional); its c sweep is calibrated on the evaluated
               policy's test_files that are NOT in the evaluation set.

Proposer (--proposer, default both): every DPF above (original, corrected, gated, ablations,
reference) is run WITH and WITHOUT the proposer, from the same checkpoint (a checkpoint trained
with the proposer simply has its proposer.* weights unused; without the proposer the particles
start from init_particles_reset).  Both appear in every table, overall.csv and every figure:
same colour per filter, no-proposer runs dashed and labelled "[no proposer]" (keys *_np).
Without the proposer the gated DPF keeps only its state part (OOD-state particles get the mean
ID likelihood); the image part (switch proposals off on OOD images) needs the proposer.
--proposer on / off (or --no-proposer) runs only one of the two.

All filters run on whole trajectories from t = 0, with the same random seeds.

In-support / out-of-support (state_support.py) are properties of time steps, not of
datasets: a time step of the shifted policy is in-support if its ground-truth pose
(x, theta) lies inside the (1 - delta_x) highest-density region of the coverage model's
state KDE p_train (fitted on the main model's TRAINING trajectories; log p_train(x, theta)
>= log tau_x, the green contour of the heatmaps), out-of-support otherwise (--support kde,
default).  --support grid uses the (x, theta) cells visited by the training trajectories
(>= --support-min-share of its training poses) instead.  Images are labelled through their pose (both
policies use the same blur / contrast conditions).  These are ground-truth labels,
not the detector labels z_x / z_y of the coverage model.

Figure 1 -- error_vs_state.png / .csv
    left:  average squared x error (m^2) against the ground-truth cart position x
    right: average squared theta error (rad^2, wrapped) against the ground-truth
           pole angle theta
    Shaded bands: 95% bootstrap confidence intervals, resampling whole
    trajectories (--n-boot resamples).  Green background: share of the evaluated
    time steps in each bin that are in-support (darker = more in-support; white = all
    out-of-support).

Figure 2 -- error_heatmap.png / .npz
    Mean squared x error (top row) and theta error (bottom row) in each
    (x, theta) bin, one column per filter, plus a panel with the number of
    frames per bin.  Bins with fewer than --min-count frames are blank.  White
    contour: the state-KDE HDR of the coverage model (= the in-support region with
    --support kde); white dashed (--support grid only): boundary of the visited grid cells.

Figure 3 -- error_vs_time_x.png, error_vs_time_theta.png, error_vs_time_pose.png / error_vs_time.csv
    mean squared x error, theta error and pose error (dx^2 + dtheta^2) against the time
    step, one figure each, every filter, 95% trajectory-bootstrap bands; green background:
    share of the trajectories that are in-support at that step.

Figure 4 -- estimate_vs_time_{x,theta,pose}_<trajectory>.png / estimates_vs_time.csv
    position and angle ESTIMATES against the time step for --estimate-trajs trajectories
    (the one with the most out-of-support steps + random others), one panel per filter:
    ground truth (black), the filter's estimate, out-of-support steps shaded; the pose figure
    stacks each filter's x and theta panels.

WoLF figures -- wolf/wolf_{1_calibration,2_mechanism,3_trajectory,4_summary}.png, summary.json
    (with --kalmannet; baselines/kalmannet/visualize_wolf.py): how c is fitted, what the
    reweighted gain does, one trajectory, and the summary over all trajectories and all c.

Example
-------
  python plot_error_vs_state.py \
      --split-train splits/split_cartpole_right_decoupled_blur.json \
      --eval-split  splits/split_cartpole_left_decoupled_blur.json \
      --checkpoint  output/checkpoints/best_model_right.pt \
      --coverage    output/checkpoints/coverage_right.pt \
      --checkpoint-ref output/checkpoints/best_model_left.pt \
      --pf-perception output/baselines/pf/checkpoints/perception_right.pt \
      --kalmannet output/baselines/kalmannet/checkpoints/kalmannet_right.pt \
      --ablations no_zx no_zy no_rates \
      --max-files 400 --out-dir output/plots_gating     # -> output/plots_gating/<timestamp>/

MSE and RMSE of pose (dx^2 + dtheta^2), position x and angle theta -- un-normalised and
NORMALISED by the state ranges (dx / 4.8 m, dtheta / 2 pi) -- per filter on the
in-support time steps, the out-of-support time steps and all time steps combined are
printed (95% CIs from a cluster bootstrap over trajectories, paired across filters; change
vs the original DPF with its paired CI) and saved to
overall.csv.
"""

from __future__ import annotations

import argparse
import platform
from datetime import datetime
import csv
import json
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from coverage import CoverageModel, X_MAX, X_MIN, manifest_files
from evaluate import length_batches, load_traj
from state_support import add_support_args, support_from_args
from train import build_dpf, load_config

COLOURS = {"orig": "tab:red", "corr": "tab:blue", "gated": "tab:orange", "ref": "tab:green",
           "pf": "tab:brown", "knet": "tab:cyan", "wolf": "tab:pink",
           "knet_ref": "darkcyan", "wolf_ref": "mediumvioletred",
           "no_zx": "tab:purple", "no_zy": "tab:olive", "no_rates": "tab:gray"}
ABLATIONS = {"no_zx": "use_zx", "no_zy": "use_zy", "no_rates": "use_rates"}
NP = "_np"                       # key suffix of the DPF runs WITHOUT the proposer
NP_LABEL = " [no proposer]"


def colour(key, default="k"):
    """Line colour of a filter: one colour per filter, with or without the proposer."""
    base = key.split(":")[0]
    return COLOURS.get(base[:-len(NP)] if base.endswith(NP) else base, default)


def lstyle(key):
    """Dashed for the DPF runs without the proposer, solid otherwise."""
    return "--" if key.split(":")[0].endswith(NP) else "-"


def wrap_np(a):
    return np.arctan2(np.sin(a), np.cos(a))


def load_model(cfg, path, device, use_proposer):
    """
    Build the DPF and load a checkpoint.  A checkpoint trained WITH the proposer can be run without
    it (--no-proposer): its proposer.* weights are dropped.  A checkpoint trained without the
    proposer is always run without it (there are no weights to propose with).
    """
    ck = torch.load(path, map_location=device)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    has_proposer = any(k.startswith("proposer.") for k in sd)
    if use_proposer and not has_proposer:
        print(f"[warn] {path} has no proposer weights: running it without the proposer")
        use_proposer = False
    if not use_proposer and has_proposer:
        sd = {k: v for k, v in sd.items() if not k.startswith("proposer.")}
        print(f"{path}: trained with the proposer, run WITHOUT it (proposer weights not loaded)")
    m = build_dpf(cfg, use_proposer, device)
    m.load_state_dict(sd)
    return m.eval()


# ── running the filters ────────────────────────────────────────────────────

@torch.no_grad()
def run_filter(model, batches, N, device, repeats, seed, mode, cov_flags=None):
    """
    mode: "plain", "corrected" or "gated"; cov_flags (corrected only), e.g.
    {"use_zx": False}, switches parts of the correction off (ablations).
    `model` may also be a baseline adapter (baselines/filters.py), run with
    mode "plain".  Returns a list (one entry per
    trajectory, in batch order) of dicts with per-frame arrays
    gt_x, gt_theta, se_x, se_theta; repeats are concatenated per trajectory.
    """
    model.use_correction = mode == "corrected"
    model.use_gating = mode == "gated"
    cov = model._coverage[0] if getattr(model, "_coverage", None) else None
    if cov is not None:
        for k in ABLATIONS.values():
            setattr(cov, k, (cov_flags or {}).get(k, True))
    out = []
    for bi, files in enumerate(batches):
        data = [load_traj(f) for f in files]
        images = torch.from_numpy(np.stack([d[0] for d in data])).to(device)
        states = np.stack([d[1] for d in data])
        actions = torch.from_numpy(np.stack([d[2] for d in data])).to(device)
        per = [dict(gt_x=[], gt_theta=[], se_x=[], se_theta=[], t=[], est_x=[], est_theta=[]) for _ in files]
        for r in range(repeats):
            torch.manual_seed(seed + 1000 * r + bi)          # same randomness for every filter
            part, wts, _, _ = model(images, actions, N)
            w = wts.unsqueeze(-1)
            est_x = (w * part[..., 0:1]).sum(-2)[..., 0].cpu().numpy()
            est_t = torch.atan2((w * torch.sin(part[..., 2:3])).sum(-2),
                                (w * torch.cos(part[..., 2:3])).sum(-2))[..., 0].cpu().numpy()
            for i in range(len(files)):
                per[i]["gt_x"].append(states[i, :, 0])
                per[i]["gt_theta"].append(wrap_np(states[i, :, 2]))
                per[i]["se_x"].append((est_x[i] - states[i, :, 0]) ** 2)
                per[i]["se_theta"].append(wrap_np(est_t[i] - states[i, :, 2]) ** 2)
                per[i]["t"].append(np.arange(states.shape[1]))
                per[i]["est_x"].append(est_x[i])
                per[i]["est_theta"].append(wrap_np(est_t[i]))
        out += [{k: np.concatenate(v) for k, v in d.items()} for d in per]
        del images, actions
    model.use_correction = model.use_gating = False
    if cov is not None:
        for k in ABLATIONS.values():
            setattr(cov, k, True)
    return out


# ── binned means with trajectory-bootstrap CIs ─────────────────────────────

def per_traj_bin_sums(trajs, key_bin, key_val, edges):
    """(n_traj, n_bins) sums and counts of key_val binned by key_bin."""
    nb = len(edges) - 1
    S = np.zeros((len(trajs), nb)); C = np.zeros((len(trajs), nb))
    for i, d in enumerate(trajs):
        idx = np.clip(np.digitize(d[key_bin], edges) - 1, 0, nb - 1)
        S[i] = np.bincount(idx, weights=d[key_val], minlength=nb)
        C[i] = np.bincount(idx, minlength=nb)
    return S, C


def bootstrap_bins(S, C, n_boot, rng):
    """Pooled bin means and 95% CIs, resampling trajectories with replacement."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S.sum(0) / C.sum(0)
        boots = np.empty((n_boot, S.shape[1]))
        for b in range(n_boot):
            idx = rng.integers(0, S.shape[0], S.shape[0])
            boots[b] = S[idx].sum(0) / C[idx].sum(0)
    with warnings.catch_warnings():                 # bins without data: all-NaN columns
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return mean, lo, hi, C.sum(0)


def shade_training(ax, train_vals, edges, min_share, label):
    """Shade contiguous runs of bins holding at least min_share of the training poses."""
    h, _ = np.histogram(train_vals, bins=edges)
    on = h / max(h.sum(), 1) >= min_share
    first = True
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            ax.axvspan(edges[i], edges[j + 1], color="tab:green", alpha=0.10,
                       label=label if first else None)
            first = False
            i = j + 1
        else:
            i += 1


def shade_id_share(ax, trajs, key_bin, edges, label):
    """Shade each bin by the share of the evaluated time steps in it that are in-support."""
    v = np.concatenate([d[key_bin] for d in trajs])
    ins = np.concatenate([d["in_support"] for d in trajs])
    nb = len(edges) - 1
    idx = np.clip(np.digitize(v, edges) - 1, 0, nb - 1)
    n = np.bincount(idx, minlength=nb)
    k = np.bincount(idx, weights=ins.astype(float), minlength=nb)
    share = np.divide(k, n, out=np.zeros(nb), where=n > 0)
    first = True
    for i in range(nb):
        if share[i] > 0:
            ax.axvspan(edges[i], edges[i + 1], color="tab:green", alpha=0.25 * share[i], lw=0,
                       label=label if first else None)
            first = False


def add_id_masks(results, support):
    """Per-frame ground-truth mask 'in_support' for every trajectory of every filter."""
    for _label, trajs in results.values():
        for d in trajs:
            d["in_support"] = support.contains(d["gt_x"], d["gt_theta"])


def plot_lines(results, args, out_png, out_csv, rng):
    panels = [("gt_x", "se_x", np.linspace(X_MIN, X_MAX, args.bins_x + 1),
               "Ground-truth cart position x (m)", "Average squared x error (m$^2$)", 0),
              ("gt_theta", "se_theta", np.linspace(-np.pi, np.pi, args.bins_theta + 1),
               "Ground-truth pole angle θ (rad)", "Average squared θ error (rad$^2$)", 1)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    rows = []
    for ax, (kb, kv, edges, xlabel, ylabel, col) in zip(axes, panels):
        centers = 0.5 * (edges[:-1] + edges[1:])
        shade_id_share(ax, next(iter(results.values()))[1], kb, edges,
                       f"share of in-support time steps ({args.label} {SUPPORT_TEXT[1]})")
        for key, (label, trajs) in results.items():
            S, C = per_traj_bin_sums(trajs, kb, kv, edges)
            mean, lo, hi, cnt = bootstrap_bins(S, C, args.n_boot, rng)
            ok = cnt >= args.min_count
            ax.plot(centers[ok], mean[ok], marker="o", ls=lstyle(key), ms=4, lw=1.8, color=colour(key), label=label)
            ax.fill_between(centers[ok], lo[ok], hi[ok], color=colour(key), alpha=0.2 if lstyle(key) == "-" else 0.1, lw=0)
            for c, m_, l_, h_, n_ in zip(centers, mean, lo, hi, cnt):
                rows.append([label, kb, f"{c:.4f}", f"{m_:.6g}", f"{l_:.6g}", f"{h_:.6g}", int(n_)])
        ax.set_yscale(args.yscale)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_xlim(edges[0], edges[-1])
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=9, loc="best")
    fig.suptitle(f"Error vs state on {len(next(iter(results.values()))[1])} trajectories "
                 f"of the shifted policy\nshaded: 95% CI (bootstrap over trajectories, "
                 f"{args.n_boot} resamples)")
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(out_png, dpi=150); plt.close(fig)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filter", "bin_by", "bin_center", "mean_sq_error", "ci_low", "ci_high", "frames"])
        w.writerows(rows)


TIME_PANELS = (("x", "se_x", "Mean squared x error (m$^2$)", "Position"),
               ("theta", "se_theta", "Mean squared θ error (rad$^2$)", "Angle"),
               ("pose", "se_pose", "Mean squared pose error, dx$^2$ + dθ$^2$", "Pose"))


def plot_time(results, args, out, rng):
    """
    Mean squared x / theta / pose error against the time step, one figure each
    (error_vs_time_{x,theta,pose}.png), 95% trajectory-bootstrap CIs; all rows in error_vs_time.csv.
    """
    first = next(iter(results.values()))[1]
    T = int(max(d["t"].max() for d in first)) + 1
    edges = np.arange(T + 1) - 0.5
    centers = np.arange(T)
    rows = []
    for name, kv, ylabel, title in TIME_PANELS:
        fig, ax = plt.subplots(figsize=(13, 5.5))
        shade_id_share(ax, first, "t", edges, f"share of in-support time steps ({args.label} {SUPPORT_TEXT[1]})")
        for key, (label, trajs) in results.items():
            if kv == "se_pose":
                trajs = [dict(t=d["t"], se_pose=d["se_x"] + d["se_theta"]) for d in trajs]
            S, C = per_traj_bin_sums(trajs, "t", kv, edges)
            mean, lo, hi, cnt = bootstrap_bins(S, C, args.n_boot, rng)
            col = colour(key)
            ax.plot(centers, mean, ls=lstyle(key), lw=1.5, color=col, label=label)
            ax.fill_between(centers, lo, hi, color=col, alpha=0.15 if lstyle(key) == "-" else 0.08, lw=0)
            rows += [[label, name, int(c), f"{m_:.6g}", f"{l_:.6g}", f"{h_:.6g}", int(n_)]
                     for c, m_, l_, h_, n_ in zip(centers, mean, lo, hi, cnt)]
        ax.set_yscale(args.yscale)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("time step")
        ax.set_xlim(0, T - 1)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, loc="best", ncol=2)
        ax.set_title(f"{title} error vs time on {len(first)} trajectories of the shifted policy\n"
                     f"shaded: 95% CI (bootstrap over trajectories, {args.n_boot} resamples); green: share of "
                     f"the trajectories that are in-support at that step", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"error_vs_time_{name}.png", dpi=150); plt.close(fig)
    with open(out / "error_vs_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filter", "error", "t", "mean_sq_error", "ci_low", "ci_high", "frames"])
        w.writerows(rows)


def _wrap_breaks(t, a):
    """NaN where a wrapped angle jumps by more than pi, so lines do not cross the plot."""
    a = a.astype(float).copy()
    jump = np.abs(np.diff(a)) > np.pi
    a[1:][jump] = np.nan
    return t, a


def pick_estimate_trajs(results, n, seed):
    """Indices of the trajectories drawn in the estimate plots: the one with the most out-of-support
    steps, then random others."""
    first = next(iter(results.values()))[1]
    n_out = [int((~d["in_support"]).sum()) for d in first]
    picks = [int(np.argmax(n_out))]
    rest = [i for i in range(len(first)) if i != picks[0]]
    picks += sorted(random.Random(seed).sample(rest, min(max(n - 1, 0), len(rest))))
    return picks


def plot_estimates(results, order, args, out):
    """
    Position and angle ESTIMATES vs time for a few trajectories: one figure per trajectory and
    quantity (estimate_vs_time_{x,theta}_<traj>.png), one panel per filter (ground truth in black,
    the filter's estimate in its colour, out-of-support steps shaded).  First filter repeat only.
    Values in estimates_vs_time.csv.
    """
    picks = pick_estimate_trajs(results, args.estimate_trajs, args.seed)
    keys = list(results)
    ncol = min(3, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    rows = []
    for i in picks:
        name = Path(order[i]).stem
        ref = results[keys[0]][1][i]
        T = int(ref["t"].max()) + 1
        t = np.arange(T)
        out_mask = ~ref["in_support"][:T]
        for q, gt_key, est_key, ylabel in (("x", "gt_x", "est_x", "x (m)"),
                                           ("theta", "gt_theta", "est_theta", "θ (rad)")):
            fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 2.6 * nrow), sharex=True, sharey=True,
                                     squeeze=False)
            gt = ref[gt_key][:T]
            for ax, key in zip(axes.flat, keys):
                label, trajs = results[key]
                d = trajs[i]
                est = d[est_key][:T]
                ax.fill_between(t, 0, 1, where=out_mask, transform=ax.get_xaxis_transform(),
                                color="tab:gray", alpha=0.15, lw=0, step="mid")
                if q == "theta":
                    ax.plot(*_wrap_breaks(t, gt), color="k", lw=1.6, label="ground truth")
                    ax.plot(*_wrap_breaks(t, est), color=colour(key, "tab:blue"), lw=1.3,
                            label="estimate")
                else:
                    ax.plot(t, gt, color="k", lw=1.6, label="ground truth")
                    ax.plot(t, est, color=colour(key, "tab:blue"), lw=1.3, label="estimate")
                ax.set_title(label, fontsize=8.5)
                ax.grid(alpha=0.3)
                if q == "theta":
                    ax.set_ylim(-np.pi * 1.05, np.pi * 1.05)
                rows += [[name, label, q, int(tt), f"{g:.6g}", f"{e:.6g}", bool(o)]
                         for tt, g, e, o in zip(t, gt, est, out_mask)]
            for ax in axes.flat[len(keys):]:
                ax.axis("off")
            for ax in axes[:, 0]:
                ax.set_ylabel(ylabel)
            for ax in axes[-1, :]:
                ax.set_xlabel("time step")
            axes.flat[0].legend(fontsize=7.5, loc="best")
            fig.suptitle(f"{'Position' if q == 'x' else 'Angle'} estimate vs time -- {name} "
                         f"({int(out_mask.sum())} of {T} steps out-of-support, shaded)", fontsize=10)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(out / f"estimate_vs_time_{q}_{name}.png", dpi=130)
            plt.close(fig)
        # pose = (x, theta) together: per filter an x panel with its theta panel underneath
        fig = plt.figure(figsize=(5.2 * ncol, 4.8 * nrow))
        gs = fig.add_gridspec(3 * nrow, ncol, height_ratios=[1, 1, 0.38] * nrow, hspace=0.08, wspace=0.08,
                              left=0.07, right=0.98, top=1 - 0.5 / (4.8 * nrow), bottom=0.5 / (4.8 * nrow))
        first_ax = None
        for k in range(len(keys)):
            r, cidx = 3 * (k // ncol), k % ncol
            ax_x = fig.add_subplot(gs[r, cidx], sharex=first_ax)
            first_ax = first_ax or ax_x
            ax_t = fig.add_subplot(gs[r + 1, cidx], sharex=first_ax)
            ax_x.tick_params(labelbottom=False)
            label, trajs = results[keys[k]]
            d = trajs[i]
            col = colour(keys[k], "tab:blue")
            for ax in (ax_x, ax_t):
                ax.fill_between(t, 0, 1, where=out_mask, transform=ax.get_xaxis_transform(),
                                color="tab:gray", alpha=0.15, lw=0, step="mid")
                ax.grid(alpha=0.3)
            ax_x.plot(t, ref["gt_x"][:T], color="k", lw=1.6, label="ground truth")
            ax_x.plot(t, d["est_x"][:T], color=col, lw=1.3, label="estimate")
            ax_t.plot(*_wrap_breaks(t, ref["gt_theta"][:T]), color="k", lw=1.6)
            ax_t.plot(*_wrap_breaks(t, d["est_theta"][:T]), color=col, lw=1.3)
            ax_x.set_ylim(X_MIN, X_MAX); ax_t.set_ylim(-np.pi * 1.05, np.pi * 1.05)
            ax_x.set_title(label, fontsize=8.5)
            if cidx == 0:
                ax_x.set_ylabel("x (m)"); ax_t.set_ylabel("θ (rad)")
            else:
                ax_x.tick_params(labelleft=False); ax_t.tick_params(labelleft=False)
            if k + ncol >= len(keys):                         # bottom panel of its column
                ax_t.set_xlabel("time step")
            else:
                ax_t.tick_params(labelbottom=False)
            if k == 0:
                ax_x.legend(fontsize=7.5, loc="best")
        fig.suptitle(f"Pose estimate (x and θ) vs time -- {name} ({int(out_mask.sum())} of {T} steps "
                     f"out-of-support, shaded)", fontsize=10, y=1 - 0.15 / (4.8 * nrow))
        fig.savefig(out / f"estimate_vs_time_pose_{name}.png", dpi=130)
        plt.close(fig)
    with open(out / "estimates_vs_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["trajectory", "filter", "quantity", "t", "ground_truth", "estimate", "out_of_support"])
        w.writerows(rows)
    print(f"Estimate-vs-time plots for {len(picks)} trajectories: "
          + ", ".join(Path(order[i]).stem for i in picks))


# ── heatmap ────────────────────────────────────────────────────────────────

def plot_heatmap(results, cov, support, device, args, out_png, out_npz):
    ex = np.linspace(X_MIN, X_MAX, args.heat_bins_x + 1)
    et = np.linspace(-np.pi, np.pi, args.heat_bins_theta + 1)
    keys = list(results)
    maps, counts = {}, None
    for key in keys:
        trajs = results[key][1]
        gx = np.concatenate([d["gt_x"] for d in trajs]); gt = np.concatenate([d["gt_theta"] for d in trajs])
        cnt, _, _ = np.histogram2d(gx, gt, bins=[ex, et])
        for err in ("se_x", "se_theta"):
            s, _, _ = np.histogram2d(gx, gt, bins=[ex, et], weights=np.concatenate([d[err] for d in trajs]))
            with np.errstate(invalid="ignore", divide="ignore"):
                m = s / cnt
            m[cnt < args.min_count] = np.nan
            maps[(key, err)] = m
        counts = cnt

    # the coverage detector's state HDR, for the contour
    with torch.no_grad():
        cx = torch.linspace(X_MIN, X_MAX, 160, device=device)
        ct = torch.linspace(-np.pi, np.pi, 160, device=device)
        GX, GT = torch.meshgrid(cx, ct, indexing="ij")
        margin = (cov.state_logdensity(GX, GT) - cov.log_tau_x).cpu().numpy()

    grid = hasattr(support, "cells")
    if grid:
        scx = 0.5 * (support.ex[:-1] + support.ex[1:]); sct = 0.5 * (support.et[:-1] + support.et[1:])
        sup = support.cells.T.astype(float)

    def contours(ax):
        ax.contour(cx.cpu().numpy(), ct.cpu().numpy(), margin.T, levels=[0.0],
                   colors="tab:green", linewidths=1.0)
        if grid and 0 < sup.sum() < sup.size:
            ax.contour(scx, sct, sup, levels=[0.5], colors="white", linewidths=1.0, linestyles="--")

    ncol = len(keys) + 1
    fig, axes = plt.subplots(2, ncol, figsize=(4.0 * ncol + 1.5, 8.5), squeeze=False,
                             constrained_layout=True)
    for r, (err, unit) in enumerate((("se_x", "m$^2$"), ("se_theta", "rad$^2$"))):
        vals = np.concatenate([maps[(k, err)][np.isfinite(maps[(k, err)])] for k in keys])
        vals = vals[vals > 0]
        norm = LogNorm(vmin=max(vals.min(), 1e-6), vmax=vals.max()) if len(vals) else None
        for c, key in enumerate(keys):
            ax = axes[r, c]
            im = ax.imshow(np.ma.masked_invalid(maps[(key, err)]).T, origin="lower", aspect="auto",
                           extent=[X_MIN, X_MAX, -np.pi, np.pi], cmap="magma", norm=norm,
                           interpolation="nearest")
            contours(ax)
            ax.set_title(f"{results[key][0]}\nmean squared {'x' if err == 'se_x' else 'θ'} error",
                         fontsize=9)
            ax.set_xlabel("x (m)"); ax.set_ylabel("θ (rad)")
            ax.set_facecolor("#dddddd")
        fig.colorbar(im, ax=axes[r, ncol - 2], label=f"mean squared error ({unit}, log)")
    for r in range(2):
        ax = axes[r, ncol - 1]
        if r == 0:
            imc = ax.imshow(np.ma.masked_equal(counts, 0).T, origin="lower", aspect="auto",
                            extent=[X_MIN, X_MAX, -np.pi, np.pi], cmap="viridis",
                            norm=LogNorm(vmin=1, vmax=max(counts.max(), 1)), interpolation="nearest")
            contours(ax)
            ax.set_title("frames per bin\n" + ("(white dashed: grid support; green: state-KDE HDR)" if grid
                         else "(green: state-KDE HDR = in-support region)"), fontsize=9)
            ax.set_xlabel("x (m)"); ax.set_ylabel("θ (rad)"); ax.set_facecolor("#dddddd")
            fig.colorbar(imc, ax=ax, label="frames")
        else:
            ax.axis("off")
    fig.suptitle(f"Mean squared error per (x, θ) bin; blank: fewer than {args.min_count} frames")
    fig.savefig(out_png, dpi=140); plt.close(fig)
    np.savez(out_npz, x_edges=ex, theta_edges=et, counts=counts,
             **{f"{k}_{e}": v for (k, e), v in maps.items()})


# ── error tables ───────────────────────────────────────────────────────────

GROUPS = ("in", "out", "all")
GROUP_NAMES = {"in": "in-support", "out": "out-of-support", "all": "combined"}
QUANTS = (("pose", "pose (dx^2 + dθ^2)", ""), ("x", "position x", "m"), ("theta", "angle θ", "rad"),
          ("pose_n", "NORMALISED pose ((dx/4.8)^2 + (dθ/2π)^2)", ""),
          ("x_n", "NORMALISED position x (dx / 4.8 m, the x range)", ""),
          ("theta_n", "NORMALISED angle θ (dθ / 2π, the θ range)", ""))
X_RANGE = 4.8                  # 2.4 - (-2.4) m
THETA_RANGE = 2 * np.pi        # pi - (-pi) rad


def bootstrap_index(n_traj, n_boot, seed):
    """(n_boot, n_traj) trajectory resamples, shared by every filter (paired CIs of differences)."""
    return np.random.default_rng(seed + 7).integers(0, n_traj, size=(n_boot, n_traj))


def error_stats(trajs, repeats, boot_idx):
    """
    Per group (in-support / out-of-support / all time steps) and per quantity (pose =
    dx^2 + dtheta^2, x, theta): MSE pooled over time steps and repeats, RMSE = sqrt(MSE), and
    95% CIs from a cluster bootstrap over trajectories (boot_idx: the same resamples for every
    filter; RMSE bounds = sqrt of the MSE bounds).  The bootstrap MSE replicates are kept
    ("boot_mse_<q>") for paired CIs of differences between filters.
    """
    out = {}
    for g in GROUPS:
        S = {q: [] for q, _n, _u in QUANTS}
        C = []
        for d in trajs:
            m = d["in_support"] if g == "in" else (~d["in_support"] if g == "out"
                                                   else np.ones_like(d["in_support"]))
            sx, st = d["se_x"][m].sum(), d["se_theta"][m].sum()
            S["x"].append(sx); S["theta"].append(st); S["pose"].append(sx + st)
            S["x_n"].append(sx / X_RANGE ** 2); S["theta_n"].append(st / THETA_RANGE ** 2)
            S["pose_n"].append(sx / X_RANGE ** 2 + st / THETA_RANGE ** 2)
            C.append(m.sum())
        C = np.asarray(C, dtype=float)
        tot = C.sum()
        res = dict(n_frames=int(tot // max(repeats, 1)))
        Cb = C[boot_idx].sum(1)
        for q, _name, _unit in QUANTS:
            Sq = np.asarray(S[q], dtype=float)
            mse = float(Sq.sum() / tot) if tot else float("nan")
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = Sq[boot_idx].sum(1) / Cb
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                lo, hi = (np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any()
                          else (float("nan"), float("nan")))
            res[f"mse_{q}"], res[f"mse_{q}_lo"], res[f"mse_{q}_hi"] = mse, float(lo), float(hi)
            res[f"rmse_{q}"] = float(np.sqrt(mse))
            res[f"rmse_{q}_lo"], res[f"rmse_{q}_hi"] = float(np.sqrt(lo)), float(np.sqrt(hi))
            res[f"boot_mse_{q}"] = boot
        out[g] = res
    return out


def diff_ci(s, nom, g, metric, q):
    """Paired 95% bootstrap CI of (filter - nominal) for an MSE or RMSE."""
    a, b = s[g][f"boot_mse_{q}"], nom[g][f"boot_mse_{q}"]
    if metric == "rmse":
        a, b = np.sqrt(a), np.sqrt(b)
    d = a - b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return tuple(float(v) for v in np.nanpercentile(d, [2.5, 97.5])) if np.isfinite(d).any() \
            else (float("nan"), float("nan"))


SUPPORT_TEXT = ["state-KDE HDR of the coverage model"]     # set in main from --support


def print_error_tables(results, stats, nominal_label, n_boot):
    """MSE and RMSE of pose / position / angle on in-support, out-of-support and all time steps."""
    first = next(iter(stats.values()))
    n = {g: first[g]["n_frames"] for g in GROUPS}
    nom = stats.get("orig", first)
    n_traj = len(next(iter(results.values()))[1])
    print(f"\nErrors on the shifted-policy data | {n_traj} trajectories, {n['all']} time steps -- "
          f"in-support {n['in']} ({100 * n['in'] / max(n['all'], 1):.1f}%), out-of-support {n['out']} "
          f"({100 * n['out'] / max(n['all'], 1):.1f}%)\n"
          f"  in-support / out-of-support: ground-truth pose (x, θ) inside / outside the {SUPPORT_TEXT[0]}"
          f"\n  [lo, hi] = 95% CI, cluster bootstrap over trajectories "
          f"({n_boot} resamples, paired across filters);  Δ = change vs {nominal_label}, with paired 95% CI")
    w = 26
    hdr = "".join(f"{GROUP_NAMES[g]:>{w}}" for g in GROUPS)
    for metric in ("mse", "rmse"):
        for q, name, unit in QUANTS:
            u = (f" ({unit}^2)" if metric == "mse" else f" ({unit})") if unit else ""
            print(f"\n  {metric.upper()} of {name}{u}")
            print(f"  {'filter':<64}{hdr}{'Δ in-support':>28}{'Δ out-of-support':>28}")
            for key, (label, _t) in results.items():
                st = stats[key]
                cells = "".join(f"{st[g][f'{metric}_{q}']:>9.4f} [{st[g][f'{metric}_{q}_lo']:.4f}, "
                                f"{st[g][f'{metric}_{q}_hi']:.4f}]".rjust(w) for g in GROUPS)
                ds = ""
                for g in ("in", "out"):
                    lo, hi = diff_ci(st, nom, g, metric, q)
                    ds += f"{st[g][f'{metric}_{q}'] - nom[g][f'{metric}_{q}']:+.4f} [{lo:+.4f}, {hi:+.4f}]".rjust(28)
                print(f"  {label:<64}{cells}{ds}")


def write_overall_csv(results, stats, path, N, repeats, n_boot):
    nom = stats.get("orig", next(iter(stats.values())))
    names = {"in": "in_support", "out": "out_of_support", "all": "combined"}
    keys = [f"{a}_{q}{b}" for a in ("mse", "rmse") for q, _n, _u in QUANTS for b in ("", "_lo", "_hi")]
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["filter"] + [f"{k}_{names[g]}" for g in GROUPS for k in keys + ["n_frames"]]
                    + [f"{a}_pose_{names[g]}_minus_nominal{b}" for a in ("mse", "rmse") for g in GROUPS
                       for b in ("", "_lo", "_hi")]
                    + ["n_traj", "num_particles", "repeats", "n_boot"])
        for key, (label, trajs) in results.items():
            st = stats[key]
            row = [label] + [f"{st[g][k]:.6g}" for g in GROUPS for k in keys + ["n_frames"]]
            for a in ("mse", "rmse"):
                for g in GROUPS:
                    lo, hi = diff_ci(st, nom, g, a, "pose")
                    row += [f"{st[g][f'{a}_pose'] - nom[g][f'{a}_pose']:.6g}", f"{lo:.6g}", f"{hi:.6g}"]
            wr.writerow(row + [len(trajs), N, repeats, n_boot])


# ── WoLF-KalmanNet sweep ───────────────────────────────────────────────────

def run_wolf(kn, batches, N, device, args, out, calib_files=None, label=None, prefix="wolf",
             calib_split=None, json_name="wolf_calibration.json"):
    """
    WoLF-KalmanNet on the trained Latent-KalmanNet `kn.model`, one run per c, calibrated on
    `calib_files` (default: test_files of --split-train).  Returns
    ({"<prefix>:<tag>": (label, trajs)}, key drawn in the figures or None, context for the WoLF figures).
    """
    label = label or args.label
    calib_split = calib_split or args.split_train
    from baselines.common import X_HALF
    from baselines.filters import KalmanNetBaseline
    from baselines.kalmannet.visualize_wolf import calibration_pass
    from baselines.kalmannet.wolf_kalmannet import WoLFLatentKalmanNet, innovation_quantiles
    if not args.wolf_c and not args.wolf_quantiles:
        return {}, None, None
    if calib_files is None:
        calib_files = manifest_files(args.split_train, ("test_files",))
    if not calib_files:
        print(f"[warn] {prefix}: no calibration trajectories left; WoLF skipped")
        return {}, None, None
    if args.wolf_calib_files and len(calib_files) > args.wolf_calib_files:
        calib_files = sorted(random.Random(args.seed).sample(calib_files, args.wolf_calib_files))
    calib = calibration_pass(kn.model, calib_files, device, seed=args.seed)
    innov = calib["d"]
    print(f"WoLF-KalmanNet ({label}): {len(innov)} innovations of the unweighted filter on {len(calib_files)} "
          f"held-out {label} trajectories (median {np.median(innov):.4f})")
    if args.wolf_c:
        cs = [(f"c={c:g}", c, None) for c in args.wolf_c]
    else:
        qs = list(args.wolf_quantiles)
        cs = [(f"q{q:g}", c, q) for q, c in zip(qs, innovation_quantiles(innov, qs))]
    rows, res, models = [], {}, {}
    for tag, c, q in cs:
        print(f"  WoLF-{args.wolf_weight} {tag}: c = {c:.4f} (normalised; a pure-x innovation of "
              f"{c * X_HALF:.3f} m)")
        wolf = WoLFLatentKalmanNet(kn.model, c, args.wolf_weight, args.wolf_gain_mode, args.wolf_sigma_path)
        res[f"{prefix}:{tag}"] = (f"WoLF-KalmanNet ({label}, {tag}, c={c:.3g})",
                                  run_filter(KalmanNetBaseline(wolf), batches, N, device, 1, args.seed, "plain"))
        models[f"{prefix}:{tag}"] = (wolf, c, q)
        rows.append(dict(tag=tag, quantile=q, c=c, c_x_metres=c * X_HALF))
    with open(out / json_name, "w") as fh:
        json.dump(dict(weight=args.wolf_weight, gain_mode=args.wolf_gain_mode,
                       sigma_path=args.wolf_sigma_path, runs=rows,
                       calibration_split=None if args.wolf_c else calib_split,
                       calibration_files=[str(f) for f in calib_files],
                       n_calibration_files=len(calib_files), n_innovations=int(len(innov))), fh, indent=2)
    if args.wolf_c:
        plot_key = f"{prefix}:{cs[0][0]}"
    else:
        plot_key = f"{prefix}:{min(cs, key=lambda t: abs(t[2] - args.wolf_plot_quantile))[0]}"
    wolf, c, q = models[plot_key]
    ctx = dict(calib=calib, wolf=wolf, models=models,
               c_source="--wolf-c" if q is None else f"q{q:g} of calibration set",
               quantile_txt=("given (--wolf-c)" if q is None else
                             f"the {q:g} quantile of ||innovation|| over {len(innov)} held-out "
                             f"{label} steps ({len(calib_files)} files)"))
    return res, plot_key, ctx


def wolf_figures(ctx, kn, plot_key, results, stats, batches, support, device, args, out):
    """The WoLF-KalmanNet figures (baselines/kalmannet/visualize_wolf.py) for the plotted c."""
    from baselines.kalmannet.visualize_wolf import make_figures
    sweep = []
    for key, (_wolf, c, _q) in ctx["models"].items():
        st = stats[key]
        sweep.append(dict(c=c, **{f"{g}{b}": st[g][f"rmse_pose{b}"] for g in GROUPS for b in ("", "_lo", "_hi")}))
    make_figures(out / "wolf", kn.model, ctx["wolf"], batches, support, ctx["calib"], ctx["c_source"],
                 ctx["quantile_txt"], stats["knet"], stats[plot_key], sweep, args.label, device)


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-train", required=True,
                    help="Split the main model was trained on (training range; coverage refit)")
    ap.add_argument("--eval-split", required=True,
                    help="Manifest of the shifted policy (the only data evaluated; files of --split-train "
                         "are dropped)")
    ap.add_argument("--eval-files", choices=["test", "all"], default="test",
                    help="Trajectories of --eval-split to sample from: test = its test_files (default), "
                         "all = train_files + test_files")
    ap.add_argument("--test-only", action="store_true", help=argparse.SUPPRESS)   # old flag; now the default
    ap.add_argument("--checkpoint", required=True, help="Main model (original / corrected / gated)")
    ap.add_argument("--coverage", required=True, help="coverage.pt of the main model (refit if missing)")
    ap.add_argument("--checkpoint-ref", default=None,
                    help="Optional reference model trained on the evaluated policy")
    ap.add_argument("--ablations", nargs="*", default=[], choices=sorted(ABLATIONS),
                    help="Corrected-DPF ablations to add (at the same beta)")
    ap.add_argument("--pf-perception", default=None,
                    help="PF baseline: perception checkpoint of the main policy (baselines/pf)")
    ap.add_argument("--pf-noise", default=None,
                    help="PF baseline: tuned noise JSON (default: beside the perception checkpoint)")
    ap.add_argument("--kalmannet", default=None,
                    help="Latent-KalmanNet checkpoint of the main policy (baselines/kalmannet)")
    ap.add_argument("--estimate-trajs", type=int, default=3,
                    help="Trajectories drawn in the estimate-vs-time plots (the one with the most "
                         "out-of-support steps + random others; 0 = none)")
    ap.add_argument("--kalmannet-ref", default=None,
                    help="Latent-KalmanNet checkpoint trained on the evaluated (shifted) policy; also run with "
                         "WoLF, c calibrated on that policy's test_files that are not evaluated")
    ap.add_argument("--wolf-quantiles", type=float, nargs="*", default=[0.5, 0.75, 0.9, 0.95, 0.99],
                    help="WoLF-KalmanNet: c = these quantiles of the clean innovation norms (sweep); "
                         "pass with no values to skip WoLF")
    ap.add_argument("--wolf-c", type=float, nargs="*", default=None,
                    help="WoLF-KalmanNet: explicit c values (normalised units) instead of quantiles")
    ap.add_argument("--wolf-plot-quantile", type=float, default=0.95,
                    help="The swept quantile drawn in the figures (all are in the tables)")
    ap.add_argument("--wolf-weight", choices=["imq", "threshold"], default="imq")
    ap.add_argument("--wolf-gain-mode", choices=["exact", "simple"], default="exact")
    ap.add_argument("--wolf-sigma-path", choices=["weighted", "raw"], default="weighted")
    ap.add_argument("--wolf-calib-files", type=int, default=100,
                    help="Held-out trajectories of --split-train (test_files) used to calibrate c")
    ap.add_argument("--beta", type=float, default=None, help="beta of the correction (default: coverage.beta of --config)")
    ap.add_argument("--label", default="right", help="Name of the main model's training policy")
    ap.add_argument("--ref-label", default="left", help="Name of the reference model's training policy")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--num-particles", type=int, default=None)
    ap.add_argument("--max-files", type=int, default=400,
                    help="Random subset (seeded by --seed) of the evaluated trajectories; 0 or a negative "
                         "value = all of them")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=1, help="Filter runs per trajectory")
    ap.add_argument("--bins-x", type=int, default=24)
    ap.add_argument("--bins-theta", type=int, default=24)
    ap.add_argument("--heat-bins-x", type=int, default=24)
    ap.add_argument("--heat-bins-theta", type=int, default=24)
    ap.add_argument("--min-count", type=int, default=20,
                    help="Bins with fewer frames are not drawn")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--support", choices=["kde", "grid"], default="kde",
                    help="in-support region: kde = inside the coverage model's state-KDE (1 - delta_x) HDR "
                         "(default); grid = (x, theta) cells visited by the training trajectories "
                         "(--support-bins-* / --support-min-share)")
    add_support_args(ap)
    ap.add_argument("--yscale", choices=["log", "linear"], default="log")
    ap.add_argument("--proposer", choices=["both", "on", "off"], default="both",
                    help="DPF runs: both (default) = every DPF (original, corrected, gated, ablations, "
                         "reference) WITH and WITHOUT the proposer, in the same tables and figures "
                         "(no-proposer runs: key suffix _np, label '[no proposer]', dashed lines); "
                         "on = with the proposer only; off = without it only")
    ap.add_argument("--no-proposer", action="store_true", help="alias of --proposer off")
    ap.add_argument("--out-dir", default="output/plots_gating",
                    help="Parent directory: every run writes into a new <out-dir>/<YYYYmmdd-HHMMSS> "
                         "sub-directory (unless --no-timestamp)")
    ap.add_argument("--no-timestamp", action="store_true",
                    help="Write directly into --out-dir (overwrites the previous run's files)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out_dir)
    if not args.no_timestamp:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = out / stamp
        n = 1
        while out.exists():                                 # two runs started in the same second
            out = Path(args.out_dir) / f"{stamp}_{n}"; n += 1
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run_info.json", "w") as fh:            # how this directory was produced
        json.dump(dict(command=" ".join([sys.executable] + sys.argv), args=vars(args),
                       started=datetime.now().isoformat(timespec="seconds"),
                       host=platform.node()), fh, indent=2, default=str)
    print(f"Output directory: {out.resolve()}")
    root = Path(__file__).resolve().parent
    cfg = load_config(str(Path(args.config) if Path(args.config).is_absolute() else root / args.config))
    if args.no_proposer:
        args.proposer = "off"
    if not cfg["model"]["use_proposer"] and args.proposer != "off":
        print(f"config has model.use_proposer = false: running the DPFs without the proposer only")
        args.proposer = "off"
    # (key suffix, label suffix, use_proposer) of every DPF variant to run
    variants = {"both": [("", "", True), (NP, NP_LABEL, False)],
                "on": [("", "", True)], "off": [("", "", False)]}[args.proposer]
    print(f"DPF runs: {', '.join('with' if p else 'without' for _, _, p in variants)} the proposer")
    N = args.num_particles or cfg["filter"]["num_particles"]

    models = {suf: load_model(cfg, args.checkpoint, device, p) for suf, _, p in variants}
    model = models[""]
    from evaluate import load_or_fit_coverage
    cov = load_or_fit_coverage(model, args.split_train, args.coverage, cfg, device, args.seed)
    from coverage import beta_note, config_beta
    stored_beta = float(cov.beta)
    cov.set_beta(args.beta if args.beta is not None else config_beta(cfg, cov))
    print(f"Correction {beta_note(cov.beta, cov, stored_beta)}")
    for m in models.values():
        m.set_coverage(cov, enabled=False)
    print(f"Correction: alpha = {cov.alpha:.4f}, beta = {cov.beta:.4f};  "
          f"gating uses the hard HDR labels (delta_x = {cov.delta_x}, delta_y = {cov.delta_y})")
    refs = ({suf: load_model(cfg, args.checkpoint_ref, device, p) for suf, _, p in variants}
            if args.checkpoint_ref else {})

    if Path(args.eval_split).resolve() == Path(args.split_train).resolve():
        raise SystemExit("--eval-split must be the SHIFTED policy, not --split-train")
    if args.support == "kde":
        from state_support import KDESupport
        support = KDESupport(cov)
        SUPPORT_TEXT[:] = ["(1 - delta_x) HDR of the coverage model's state KDE (log p_train >= log tau_x)",
                           "state-KDE HDR"]
    else:
        support = support_from_args(args.split_train, args)
        SUPPORT_TEXT[:] = ["(x, θ) cells visited by the training trajectories", "training poses"]
    print(f"In-support region ({args.label}): {support.describe()}")
    which = ("test_files",) if args.eval_files == "test" or args.test_only else ("train_files", "test_files")
    own = set(manifest_files(args.split_train, ("train_files", "test_files")))
    files = [f for f in manifest_files(args.eval_split, which) if f not in own]
    n_pool = len(files)
    if args.max_files is not None and 0 < args.max_files < len(files):
        files = sorted(random.Random(args.seed).sample(files, args.max_files))
    print(f"Evaluation data: {len(files)} random trajectories (seed {args.seed}) of {n_pool} "
          f"{' + '.join(which)} of {args.eval_split}")
    batches = list(length_batches(files, args.batch_size))
    order = [f for b in batches for f in b]
    print(f"Evaluating {len(order)} trajectories, {N} particles, {args.repeats} repeat(s)")

    results = {}
    for suf, lab, _p in variants:                   # the DPF with (key "orig") / without ("orig_np") proposer
        m = models[suf]
        results["orig" + suf] = (f"Original {args.label} DPF{lab}",
                                 run_filter(m, batches, N, device, args.repeats, args.seed, "plain"))
        results["corr" + suf] = (f"Corrected {args.label} DPF{lab}",
                                 run_filter(m, batches, N, device, args.repeats, args.seed, "corrected"))
        results["gated" + suf] = (f"Gated {args.label} DPF (OOD off){lab}",
                                  run_filter(m, batches, N, device, args.repeats, args.seed, "gated"))
    for suf, lab, _p in variants:
        for a in args.ablations:
            results[a + suf] = (f"Corrected {args.label} DPF, {a}{lab}",
                                run_filter(models[suf], batches, N, device, args.repeats, args.seed, "corrected",
                                           {ABLATIONS[a]: False}))
    if args.pf_perception:
        from baselines.filters import load_pf_baseline
        pf = load_pf_baseline(args.pf_perception, device, args.pf_noise, N)
        with open(pf.meta["noise_file"]) as fh:
            tuned = json.load(fh)
        print(f"PF baseline: tuned measurement noise from {pf.meta['noise_file']}\n"
              f"  sigma_x = {pf.pf.meas_std_x:.4g}, sigma_theta = {pf.pf.meas_std_theta:.4g} "
              f"(criterion {tuned.get('criterion', '?')}, scale {tuned.get('scale', float('nan')):.4g}, "
              f"tuned on {tuned.get('split', '?')})")
        if tuned.get("split") and Path(tuned["split"]).resolve() != Path(args.split_train).resolve():
            print(f"  [warn] the PF noise was tuned on {tuned['split']}, not --split-train {args.split_train}")
        results["pf"] = (f"PF baseline ({args.label})",
                         run_filter(pf, batches, N, device, args.repeats, args.seed, "plain"))
    if args.kalmannet:
        from baselines.filters import load_kalmannet_baseline
        kn = load_kalmannet_baseline(args.kalmannet, device)
        results["knet"] = (f"Latent-KalmanNet ({args.label})",
                           run_filter(kn, batches, N, device, 1, args.seed, "plain"))   # deterministic
        wolf_runs, wolf_plot_key, wolf_ctx = run_wolf(kn, batches, N, device, args, out)
        results.update(wolf_runs)
    wolf_ref_plot_key = None
    if args.kalmannet_ref:
        from baselines.filters import load_kalmannet_baseline
        kn_ref = load_kalmannet_baseline(args.kalmannet_ref, device)
        results["knet_ref"] = (f"Latent-KalmanNet ({args.ref_label}, trained on this policy)",
                               run_filter(kn_ref, batches, N, device, 1, args.seed, "plain"))
        # calibrate c on held-out trajectories of the evaluated policy that are NOT evaluated here
        evaluated = set(order)
        ref_calib = [f for f in manifest_files(args.eval_split, ("test_files",)) if f not in evaluated]
        print(f"WoLF-KalmanNet ({args.ref_label}): calibrating c on {args.ref_label} test_files that are not in "
              f"the evaluation set ({len(ref_calib)} available)")
        wolf_ref_runs, wolf_ref_plot_key, _ = run_wolf(
            kn_ref, batches, N, device, args, out, calib_files=ref_calib, label=args.ref_label,
            prefix="wolf_ref", calib_split=args.eval_split, json_name="wolf_ref_calibration.json")
        for k, (lab, tr) in wolf_ref_runs.items():
            results[k] = (lab.replace(f"({args.ref_label},", f"({args.ref_label}, trained on this policy,"), tr)
    for suf, lab, _p in variants:
        if suf in refs:
            results["ref" + suf] = (f"{args.ref_label} DPF (trained on this policy){lab}",
                                    run_filter(refs[suf], batches, N, device, args.repeats, args.seed, "plain"))

    if not args.kalmannet:
        wolf_plot_key = None
    # each no-proposer run right after the same DPF with the proposer (tables, legends, panels)
    keys = [k for k in results if not k.endswith(NP)]
    keys = [kk for k in keys for kk in (k, k + NP) if kk in results]
    results = {k: results[k] for k in keys}
    add_id_masks(results, support)
    boot_idx = bootstrap_index(len(order), args.n_boot, args.seed)
    stats = {key: error_stats(trajs, args.repeats, boot_idx) for key, (_label, trajs) in results.items()}
    print_error_tables(results, stats, f"Original {args.label} DPF", args.n_boot)
    write_overall_csv(results, stats, out / "overall.csv", N, args.repeats, args.n_boot)

    rng = np.random.default_rng(args.seed)
    plotted = {k: v for k, v in results.items()
               if not (k.startswith("wolf:") or k.startswith("wolf_ref:")) or k in (wolf_plot_key, wolf_ref_plot_key)}
    plot_lines(plotted, args, out / "error_vs_state.png", out / "error_vs_state.csv", rng)
    plot_time(plotted, args, out, rng)
    if args.estimate_trajs > 0:
        plot_estimates(plotted, order, args, out)
    plot_heatmap(plotted, cov, support, device, args, out / "error_heatmap.png", out / "error_heatmap.npz")
    if wolf_plot_key is not None and wolf_ctx is not None:
        wolf_figures(wolf_ctx, kn, wolf_plot_key, results, stats, batches, support, device, args, out)
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
