#!/usr/bin/env python3
"""
plot_delta_beta_sweep.py  (CartPole port)
=========================================
RMSE of the corrected-likelihood DPF over a (delta x beta) grid, plotted as

    heatmap_<metric>_<group>.png              heatmap: delta on the y-axis, beta on the x-axis,
                                              colour = RMSE, best cell outlined
    vary_delta/beta<b>_<metric>_<group>.png   mean RMSE +- 1 std versus delta, beta FIXED at b
    vary_delta/overview_<metric>_<group>.png  the same, one panel per fixed beta
    vary_beta/delta<d>_<metric>_<group>.png   mean RMSE +- 1 std versus beta, delta FIXED at d
    vary_beta/overview_<metric>_<group>.png   the same, one panel per fixed delta
    rmse_vs_beta_avg_over_delta_<metric>_<group>.png   x = beta,  y = RMSE averaged over the deltas
    rmse_vs_delta_avg_over_beta_<metric>_<group>.png   x = delta, y = RMSE averaged over the betas
    sweep_results.npz / sweep_results.csv     everything needed to re-plot / tabulate
    run_info.json                             command and arguments

Metrics (--metrics)
-------------------
    pose     sqrt(mean(dx^2 + dtheta^2))                  (dtheta wrapped)
    x        sqrt(mean dx^2)            [m]
    theta    sqrt(mean dtheta^2)        [rad]
    pose_n   sqrt(mean((dx/4.8)^2 + (dtheta/2pi)^2))      normalised by the state ranges
    x_n      sqrt(mean (dx/4.8)^2)      theta_n  sqrt(mean (dtheta/2pi)^2)

Groups (--groups): time steps of the evaluated (shifted-policy) trajectories
-------------------------------------------------------------------------
    in   in-support: the ground-truth pose is inside the state-KDE HDR of --coverage
         (log p_train >= log tau_x; plot_error_vs_state.py --support kde).  This region is FIXED
         for every (delta, beta), so all cells are compared on the same time steps.
         (--support grid: visited (x, theta) cells of the training poses instead.)
    out  out-of-support: the rest
    all  every time step

Definitions
-----------
Same protocol as plot_error_vs_state.py / sweep_coverage_params.py: by default 400 trajectories
drawn at random (seed --seed) from the shifted policy's test_files (the same draw), whole
trajectories from t = 0, the same seeds for every (delta, beta).  For each delta the coverage
model is refit (fit part: train_files of --split-train; held-out part: its test_files; the
remaining coverage settings, including kappa, from the config unless --kappa); beta needs no refit.

    heatmap value      pooled RMSE = sqrt(mean squared error over all time steps of the group)
    mean / std (lines) per-TRAJECTORY RMSE (sqrt of each trajectory's MSE over its time steps in the
                       group, repeats pooled), then mean and sample std (ddof=1) across trajectories.
                       The band is the spread between trajectories, not a CI.
    marginal plots     mean and sample std (ddof=1) of the heatmap's pooled RMSE across the grid values
                       of the other parameter, so the band is the sensitivity to it.
    baseline           dashed grey line = the same DPF without correction.

Usage (from the project root)
-----------------------------
  python plot_delta_beta_sweep.py \\
      --split-train splits/split_cartpole_right_decoupled_blur.json \\
      --eval-split  splits/split_cartpole_left_decoupled_blur.json \\
      --checkpoint  output/checkpoints/best_model_right.pt \\
      --coverage    output/checkpoints/coverage_right.pt \\
      --out-dir output/delta_beta_right          # -> output/delta_beta_right/<timestamp>/

  # re-plot a finished sweep without running the filter
  python plot_delta_beta_sweep.py --from-results output/delta_beta_right/<timestamp>/sweep_results.npz \\
      --out-dir output/delta_beta_right_replot
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

GROUPS = ("in", "out", "all")
GROUP_NAMES = {"in": "in-support", "out": "out-of-support", "all": "combined"}
METRICS = ("pose", "x", "theta", "pose_n", "x_n", "theta_n")
METRIC_LABEL = {"pose": "Pose RMSE", "x": "Position RMSE", "theta": "Angle RMSE",
                "pose_n": "Normalised pose RMSE", "x_n": "Normalised position RMSE",
                "theta_n": "Normalised angle RMSE"}
METRIC_UNIT = {"pose": "RMSE (dx² + dθ²)", "x": "RMSE (m)", "theta": "RMSE (rad)",
               "pose_n": "RMSE (fraction of range)", "x_n": "RMSE (fraction of 4.8 m)",
               "theta_n": "RMSE (fraction of 2π)"}
X_RANGE, THETA_RANGE = 4.8, 2 * np.pi

# ── style (single-hue sequential ramp for magnitude; one blue for the single series) ──
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
SERIES, BASE = "#2a78d6", "#52514e"
SEQ = LinearSegmentedColormap.from_list("rmse_blue", ["#eaf2fb", "#a9cbf0", "#5a9be0", "#2a78d6", "#14407a"])


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ══════════════════════════════════════════════════════════════════════════
# 1. computing the sweep
# ══════════════════════════════════════════════════════════════════════════

def per_frame_sq(d: dict) -> Dict[str, np.ndarray]:
    sx, st = d["se_x"], d["se_theta"]
    return dict(pose=sx + st, x=sx, theta=st, pose_n=sx / X_RANGE ** 2 + st / THETA_RANGE ** 2,
                x_n=sx / X_RANGE ** 2, theta_n=st / THETA_RANGE ** 2)


def summarize(trajs: List[dict], masks: List[Dict[str, np.ndarray]]):
    """pooled[m][g] (float) and per-trajectory RMSE traj[m][g] (K,) for every metric and group."""
    K = len(trajs)
    pooled = {m: {} for m in METRICS}
    traj = {m: {} for m in METRICS}
    S = {m: {g: np.zeros(K) for g in GROUPS} for m in METRICS}
    C = {g: np.zeros(K) for g in GROUPS}
    for k, (d, mk) in enumerate(zip(trajs, masks)):
        sq = per_frame_sq(d)
        for g in GROUPS:
            sel = mk[g]
            C[g][k] = sel.sum()
            for m in METRICS:
                S[m][g][k] = sq[m][sel].sum()
    for m in METRICS:
        for g in GROUPS:
            tot = C[g].sum()
            pooled[m][g] = float(np.sqrt(S[m][g].sum() / tot)) if tot else np.nan
            with np.errstate(all="ignore"):
                traj[m][g] = np.where(C[g] > 0, np.sqrt(S[m][g] / np.maximum(C[g], 1)), np.nan)
    return pooled, traj


def run_sweep(args) -> Dict:
    import torch
    from coverage import CoverageModel, encode_split, fit_kwargs, manifest_files
    from evaluate import length_batches
    from plot_error_vs_state import load_model, run_filter
    from state_support import KDESupport, training_support
    from train import load_config

    device = torch.device(args.device)
    root = Path(__file__).resolve().parent
    cfg = load_config(str(Path(args.config) if Path(args.config).is_absolute() else root / args.config))
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    N = args.num_particles or cfg["filter"]["num_particles"]
    cc = cfg.get("coverage", {}) or {}
    if args.kappa is None:
        kappa_x, kappa_y = cc.get("kappa_x"), cc.get("kappa_y")
    else:
        from sweep_coverage_params import parse_kappa
        kappa_x = kappa_y = parse_kappa(args.kappa)

    dpf = load_model(cfg, args.checkpoint, device, use_proposer)

    # ── evaluation trajectories: the same draw as plot_error_vs_state.py ──
    if Path(args.eval_split).resolve() == Path(args.split_train).resolve():
        raise SystemExit("--eval-split must be the SHIFTED policy, not --split-train")
    which = ("test_files",) if args.eval_files == "test" else ("train_files", "test_files")
    own = set(manifest_files(args.split_train, ("train_files", "test_files")))
    files = [f for f in manifest_files(args.eval_split, which) if f not in own]
    if not files:
        raise SystemExit("No readable evaluation trajectories.")
    n_pool = len(files)
    if args.max_files is not None and 0 < args.max_files < len(files):
        files = sorted(random.Random(args.seed).sample(files, args.max_files))
    batches = list(length_batches(files, args.batch_size))
    print(f"Evaluation data: {len(files)} random trajectories (seed {args.seed}) of {n_pool} "
          f"{' + '.join(which)} of {args.eval_split}")

    # ── in-support region, FIXED for every (delta, beta) ──
    if args.support == "kde":
        support = KDESupport(CoverageModel.load(args.coverage, device))
    else:
        support = training_support(args.split_train, (args.support_bins_x, args.support_bins_theta),
                                   args.support_min_share)
    print(f"In-support region: {support.describe()}")

    def run(mode):
        trajs = run_filter(dpf, batches, N, device, args.repeats, args.seed, mode)
        return trajs

    base_trajs = run("plain")
    masks = []
    for d in base_trajs:
        ins = support.contains(d["gt_x"], d["gt_theta"])
        masks.append({"in": ins, "out": ~ins, "all": np.ones_like(ins)})
    n = {g: int(sum(m[g].sum() for m in masks)) for g in GROUPS}
    print(f"time steps: in-support {n['in']} ({100 * n['in'] / max(n['all'], 1):.1f}%), "
          f"out-of-support {n['out']}, total {n['all']}")
    bp, bt = summarize(base_trajs, masks)
    print("baseline (no correction), pose RMSE: " + "  ".join(f"{GROUP_NAMES[g]} {bp['pose'][g]:.4f}"
                                                              for g in GROUPS))

    data = encode_split(dpf, args.split_train, cfg, device, args.seed, verbose=True)
    fit_pose, fit_enc, fit_traj = data["fit"]
    ho_pose, ho_enc, _ = data["held_out"]

    deltas, betas = list(args.deltas), list(args.betas)
    K = len(base_trajs)
    pooled = {m: {g: np.full((len(deltas), len(betas)), np.nan) for g in GROUPS} for m in METRICS}
    traj = {m: {g: np.full((len(deltas), len(betas), K), np.nan) for g in GROUPS} for m in METRICS}
    alphas = np.full(len(deltas), np.nan)

    total, done, t0 = len(deltas) * len(betas), 0, time.time()
    for i, dlt in enumerate(deltas):
        c = copy.deepcopy(cfg)
        c.setdefault("coverage", {}).update(kappa_x=kappa_x, kappa_y=kappa_y, delta_x=dlt, delta_y=dlt,
                                            beta=betas[0])
        try:
            cov = CoverageModel.fit(fit_pose, fit_enc, ho_pose, ho_enc, device, fit_traj=fit_traj,
                                    **fit_kwargs(c), seed=args.seed, verbose=False)
        except Exception as exc:                                    # keep sweeping; cells stay NaN
            print(f"  FIT FAILED delta={dlt:g}: {exc}")
            done += len(betas)
            continue
        alphas[i] = float(cov.alpha)
        dpf.set_coverage(cov, enabled=False)
        for j, b in enumerate(betas):
            cov.set_beta(b)
            p, t = summarize(run("corrected"), masks)
            for m in METRICS:
                for g in GROUPS:
                    pooled[m][g][i, j], traj[m][g][i, j] = p[m][g], t[m][g]
            done += 1
            eta = (time.time() - t0) / done * (total - done) / 60
            print(f"[{done:>3}/{total}] delta={dlt:<6g} beta={b:<4g} alpha={alphas[i]:.4f}  pose RMSE " +
                  "  ".join(f"{GROUP_NAMES[g]} {p['pose'][g]:.4f}" for g in GROUPS) + f"   [ETA {eta:.1f} min]")
    dpf.set_coverage(None, enabled=False)

    R = dict(deltas=np.array(deltas), betas=np.array(betas), alphas=alphas,
             meta=np.array(json.dumps(dict(kappa_x=kappa_x, kappa_y=kappa_y, num_particles=N,
                                           repeats=args.repeats, n_traj=K, support=support.describe(),
                                           eval_split=args.eval_split, split_train=args.split_train,
                                           checkpoint=args.checkpoint, seed=args.seed), default=str)))
    for m in METRICS:
        for g in GROUPS:
            R[f"pooled_{m}_{g}"] = pooled[m][g]
            R[f"traj_{m}_{g}"] = traj[m][g]
            R[f"base_pooled_{m}_{g}"] = np.array(bp[m][g])
            R[f"base_traj_{m}_{g}"] = bt[m][g]
    return R


# ══════════════════════════════════════════════════════════════════════════
# 2. plotting (numpy + matplotlib only)
# ══════════════════════════════════════════════════════════════════════════

def _mean_std(x: np.ndarray, axis=-1):
    """NaN-aware mean and sample std (ddof=1)."""
    n = np.sum(np.isfinite(x), axis=axis)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(x, axis=axis)
        std = np.nanstd(x, axis=axis, ddof=1)
    return mean, np.where(n > 1, std, np.nan)


def plot_heatmap(R: Dict, m: str, g: str, path: Path):
    deltas, betas, G = R["deltas"], R["betas"], R[f"pooled_{m}_{g}"]
    fig, ax = plt.subplots(figsize=(1.1 * len(betas) + 2.6, 0.85 * len(deltas) + 1.9))
    fin = G[np.isfinite(G)]
    vmin, vmax = (fin.min(), fin.max()) if fin.size else (0.0, 1.0)
    im = ax.imshow(G, origin="lower", cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(betas)), [f"{b:g}" for b in betas])
    ax.set_yticks(range(len(deltas)), [f"{d:g}" for d in deltas])
    ax.set_xlabel(r"$\beta$", color=INK)
    ax.set_ylabel(r"$\delta$", color=INK)
    ax.tick_params(colors=INK2, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    mid = 0.5 * (vmin + vmax)
    for a in range(len(deltas)):
        for b in range(len(betas)):
            v = G[a, b]
            ax.text(b, a, "n/a" if not np.isfinite(v) else f"{v:.4f}", ha="center", va="center",
                    fontsize=8.5, color="white" if np.isfinite(v) and v > mid else INK)
    if fin.size:
        a, b = np.unravel_index(np.nanargmin(G), G.shape)
        ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec="#eb6834", lw=2.2))
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(METRIC_UNIT[m], color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    base = float(R[f"base_pooled_{m}_{g}"])
    ax.set_title(f"{METRIC_LABEL[m]} over ($\\delta$, $\\beta$) - {GROUP_NAMES[g]} time steps\n"
                 f"orange box = lowest RMSE;  no correction: {base:.4f}", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _line_panel(ax, x, mean, std, xlabel, title, base_mean=None, annotate=True):
    ok = np.isfinite(mean)
    sd = np.where(np.isfinite(std), std, 0.0)
    lo, hi = np.maximum(mean - sd, 0.0), mean + sd
    ax.fill_between(x[ok], lo[ok], hi[ok], color=SERIES, alpha=0.18, lw=0)
    ax.plot(x[ok], mean[ok], "-o", color=SERIES, lw=2, ms=6, mec="white", mew=1.5, zorder=3)
    if base_mean is not None and np.isfinite(base_mean):
        ax.axhline(base_mean, color=BASE, ls="--", lw=1.4, zorder=2)
        if annotate:
            ax.annotate("no correction", (x.max(), base_mean), xytext=(0, 4), textcoords="offset points",
                        ha="right", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlabel(xlabel, color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_ylim(bottom=0)
    _style(ax)


def plot_vary(R: Dict, m: str, g: str, vary: str, out_dir: Path):
    """vary='delta': one plot per fixed beta;  vary='beta': one plot per fixed delta."""
    deltas, betas = R["deltas"], R["betas"]
    mean, std = _mean_std(R[f"traj_{m}_{g}"])           # (n_delta, n_beta)
    bmean, _ = _mean_std(R[f"base_traj_{m}_{g}"])
    x_all, fixed_vals = (deltas, betas) if vary == "delta" else (betas, deltas)
    xlabel = r"$\delta$" if vary == "delta" else r"$\beta$"
    fix_sym, fix_name = ("beta", r"$\beta$") if vary == "delta" else ("delta", r"$\delta$")
    sub = out_dir / f"vary_{vary}"
    sub.mkdir(parents=True, exist_ok=True)

    def series(k):
        return (mean[:, k], std[:, k]) if vary == "delta" else (mean[k, :], std[k, :])

    for k, fv in enumerate(fixed_vals):
        mu, s = series(k)
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        _line_panel(ax, np.asarray(x_all), mu, s, xlabel,
                    f"{METRIC_LABEL[m]} vs {xlabel} with {fix_name} = {fv:g} - {GROUP_NAMES[g]}\n"
                    "mean $\\pm$ 1 std over trajectories", base_mean=float(bmean))
        ax.set_ylabel(METRIC_UNIT[m], color=INK2)
        fig.tight_layout()
        fig.savefig(sub / f"{fix_sym}{fv:g}_{m}_{g}.png", dpi=200)
        plt.close(fig)

    n = len(fixed_vals)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n + 0.4, 3.6), sharey=True, squeeze=False)
    for k, fv in enumerate(fixed_vals):
        mu, s = series(k)
        _line_panel(axes[0, k], np.asarray(x_all), mu, s, xlabel, f"{fix_name} = {fv:g}",
                    base_mean=float(bmean), annotate=(k == n - 1))
        if k == 0:
            axes[0, k].set_ylabel(METRIC_UNIT[m], color=INK2)
    fig.suptitle(f"{METRIC_LABEL[m]} vs {xlabel}, one panel per fixed {fix_name} - {GROUP_NAMES[g]}  "
                 "(mean $\\pm$ 1 std over trajectories)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(sub / f"overview_{m}_{g}.png", dpi=200)
    plt.close(fig)


def plot_marginals(R: Dict, m: str, g: str, out_dir: Path):
    """RMSE vs one parameter, averaged over the other (mean +- 1 std across its grid values)."""
    deltas, betas, G = np.asarray(R["deltas"]), np.asarray(R["betas"]), R[f"pooled_{m}_{g}"]
    base = float(R[f"base_pooled_{m}_{g}"])
    for x, other_axis, xl, ol, ocurves, fname in (
            (betas, 0, r"$\beta$", r"$\delta$", G, f"rmse_vs_beta_avg_over_delta_{m}_{g}.png"),
            (deltas, 1, r"$\delta$", r"$\beta$", G.T, f"rmse_vs_delta_avg_over_beta_{m}_{g}.png")):
        mean, std = _mean_std(G, axis=other_axis)
        n_other = G.shape[other_axis]
        fig, ax = plt.subplots(figsize=(5.8, 3.9))
        for curve in ocurves:
            ax.plot(x, curve, "-", color=INK2, lw=0.9, alpha=0.35, zorder=1)
        _line_panel(ax, x, mean, std, xl,
                    f"{METRIC_LABEL[m]} vs {xl}, averaged over {ol} - {GROUP_NAMES[g]}\n"
                    f"mean $\\pm$ 1 std over {n_other} values of {ol} (faint lines: each {ol})",
                    base_mean=base)
        ax.set_ylabel(METRIC_UNIT[m], color=INK2)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)


def write_table(R: Dict, metrics: List[str], groups: List[str], path: Path):
    deltas, betas = R["deltas"], R["betas"]
    alphas = R.get("alphas", np.full(len(deltas), np.nan))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "group", "delta", "beta", "alpha", "pooled_rmse", "mean_traj_rmse",
                    "std_traj_rmse", "n_traj"])
        for m in metrics:
            for g in groups:
                T = R[f"traj_{m}_{g}"]
                mean, std = _mean_std(T)
                n = np.sum(np.isfinite(T), axis=-1)
                for i, d in enumerate(deltas):
                    for j, b in enumerate(betas):
                        w.writerow([m, g, f"{d:g}", f"{b:g}", alphas[i], R[f"pooled_{m}_{g}"][i, j],
                                    mean[i, j], std[i, j], n[i, j]])
                bm, bs = _mean_std(R[f"base_traj_{m}_{g}"])
                w.writerow([m, g, "baseline", "baseline", "", float(R[f"base_pooled_{m}_{g}"]), bm, bs,
                            int(np.sum(np.isfinite(R[f"base_traj_{m}_{g}"])))])


def plot_all(R: Dict, metrics: List[str], groups: List[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in metrics:
        for g in groups:
            plot_heatmap(R, m, g, out_dir / f"heatmap_{m}_{g}.png")
            plot_vary(R, m, g, "delta", out_dir)
            plot_vary(R, m, g, "beta", out_dir)
            plot_marginals(R, m, g, out_dir)
    write_table(R, metrics, groups, out_dir / "sweep_results.csv")
    print("\nBest (delta, beta) per metric / group (pooled RMSE; baseline in brackets):")
    for m in metrics:
        for g in groups:
            G = R[f"pooled_{m}_{g}"]
            if np.isfinite(G).any():
                a, b = np.unravel_index(np.nanargmin(G), G.shape)
                print(f"  {m:<8} {GROUP_NAMES[g]:<15} delta={R['deltas'][a]:<6g} beta={R['betas'][b]:<4g} "
                      f"RMSE={G[a, b]:.4f}   (no correction {float(R[f'base_pooled_{m}_{g}']):.4f})")


# ══════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True,
                    help="Parent directory: each run writes into <out-dir>/<YYYYmmdd-HHMMSS> (unless --no-timestamp)")
    ap.add_argument("--no-timestamp", action="store_true")
    ap.add_argument("--from-results", default=None, help="sweep_results.npz of an earlier run: plot only")
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS),
                    help="time-step groups to plot: in(-support), out(-of-support), all")
    ap.add_argument("--metrics", nargs="+", choices=METRICS, default=["pose", "x", "theta", "pose_n"])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.025, 0.05, 0.075, 0.10])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    # sweep inputs (ignored with --from-results)
    ap.add_argument("--split-train", help="split the DPF was trained on (coverage fitting)")
    ap.add_argument("--eval-split", help="split of the SHIFTED policy (the only data evaluated)")
    ap.add_argument("--checkpoint", help="DPF trained on --split-train")
    ap.add_argument("--coverage", default="output/checkpoints/coverage_right.pt",
                    help="coverage model whose state-KDE HDR defines in-support (--support kde)")
    ap.add_argument("--support", choices=["kde", "grid"], default="kde")
    ap.add_argument("--support-bins-x", type=int, default=24)
    ap.add_argument("--support-bins-theta", type=int, default=24)
    ap.add_argument("--support-min-share", type=float, default=1e-4)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--kappa", default=None, help="none | number | ratio (default: config coverage.kappa_x/kappa_y)")
    ap.add_argument("--eval-files", choices=("test", "all"), default="test")
    ap.add_argument("--num-particles", type=int, default=None, help="default: config filter.num_particles")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-files", type=int, default=400,
                    help="random subset of the evaluation trajectories (0 = all); same draw as plot_error_vs_state.py")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-proposer", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    if not args.no_timestamp:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out, n = out / stamp, 1
        while out.exists():
            out = Path(args.out_dir) / f"{stamp}_{n}"; n += 1
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run_info.json", "w") as fh:
        json.dump(dict(command=" ".join([sys.executable] + sys.argv), args=vars(args),
                       started=datetime.now().isoformat(timespec="seconds"), host=platform.node()),
                  fh, indent=2, default=str)
    print(f"Output directory: {out.resolve()}")

    if args.from_results:
        with np.load(args.from_results) as z:
            R = {k: z[k] for k in z.files}
    else:
        missing = [n for n in ("split_train", "eval_split", "checkpoint") if getattr(args, n) is None]
        if missing:
            ap.error("running a sweep needs --split-train --eval-split --checkpoint (or use --from-results)")
        if args.device is None:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        R = run_sweep(args)
        np.savez(out / "sweep_results.npz", **R)

    plot_all(R, list(args.metrics), list(args.groups), out)
    print(f"Plots -> {out.resolve()}  (heatmap_*.png, vary_delta/, vary_beta/, rmse_vs_*.png, sweep_results.csv)")


if __name__ == "__main__":
    main()
