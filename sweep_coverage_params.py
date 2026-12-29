#!/usr/bin/env python3
"""
sweep_coverage_params.py
========================
Grid search over the hyperparameters of the corrected likelihood (coverage.py):

    kappa : None (hard labels) | sigmoid sharpness numbers | "ratio"
            (applied to both kappa_x and kappa_y)
    delta : delta_x = delta_y         (default 0.01 0.025 0.05)
    beta  : hyperparameter            (default 0.9 0.7 0.5 0.3 0.1)

For every (kappa, delta, beta) the DPF trained on --split-train is run WITH the
corrected likelihood on trajectories of the SHIFTED policy (--eval-split; the
only data evaluated -- files of --split-train are dropped); the uncorrected
filter is run once as the reference ("baseline").  Same protocol as evaluate.py and
plot_error_vs_state.py: whole trajectories from t = 0, batched by length, seeds
seed + 1000 * repeat + batch index, identical for every variant.

Error
-----
Per time step, the squared error of the weighted-mean pose (circular mean for theta):
    pose  = dx^2 + dtheta^2       (dtheta wrapped; the risk R of evaluate.py)
    x     = dx^2   [m^2]          theta = dtheta^2   [rad^2]
Configurations are ranked by the pose RMSE = sqrt(mean pose squared error).

Evaluation data: by default --max-files 400 trajectories drawn at random (seed --seed) from
the shifted policy's test_files: the same draw as plot_error_vs_state.py.

ID / OOD are properties of TIME STEPS of the shifted data (state_support.py)
---------------------------------------------------------------------------
    support = --support kde (default): the state-KDE HDR of --coverage (log p_train >= log
              tau_x), the in-support region of plot_error_vs_state.py.  It is FIXED for every
              (kappa, delta, beta), so the ID / OOD split is the same for all configurations.
              --support grid: (x, theta) cells of a --support-bins-x x --support-bins-theta
              grid that hold at least --support-min-share of the training poses
    ID      = time steps whose ground-truth pose (and hence image) was visited in training
    OOD     = time steps whose ground-truth pose lies outside the support
    Overall = all time steps of the shifted data
CartPole poses are 2-D, so the support is a set of grid cells rather than the 1-D
position range [min, max] of MountainCar.  Images are labelled through their pose
(both policies use the same blur / contrast conditions).  These are ground-truth
labels, not the detector labels z_x / z_y.

Fitting (not evaluation) is exactly CoverageModel.fit_from_split: the train_files of
--split-train are the fit part (KDEs, lbar) and its test_files the held-out part
(tau_x, tau_y, alpha; coverage.held_out_source in the config).  They are encoded once and refit
for every (kappa, delta); beta does not need a refit.  All other coverage settings
(bandwidths, PCA dim, ...) come from the config.

Error and confidence intervals
------------------------------
95% CIs (--ci-level) are percentile intervals of a CLUSTER BOOTSTRAP: whole
trajectories (all their time steps and all filter repeats) are resampled.  The same
bootstrap draws are used for every configuration, so comparisons between
configurations are paired.  CIs of the RMSE are the square roots of the MSE CIs.

Outputs (in --out-dir)
----------------------
    results.md / results.csv / results.json   ID, OOD, overall error + CI per config
                                              (json also holds the per-bin curves)
    summary_heatmaps.png                      pose RMSE over (delta x beta), one column per kappa
    support.png                               the ID support (training-pose cells) and the
                                              evaluated (shifted-policy) poses
    plots/baseline.png, plots/topNN_*.png     squared x error vs x and theta error vs theta
                                              (as plot_error_vs_state.py Figure 1)
    plots/top_configs_error_vs_state.png      baseline + the top-k configs overlaid
    Green shading in the curve plots: share of the evaluated time steps in each bin that
    are ID (darker = more ID).

Example
-------
  python sweep_coverage_params.py \
      --split-train splits/split_cartpole_right_decoupled_blur.json \
      --eval-split  splits/split_cartpole_left_decoupled_blur.json --test-only \
      --checkpoint  output/checkpoints/best_model_right.pt \
      --max-files 100 --out-dir output/param_sweep_right_on_left
"""

from __future__ import annotations

import argparse
import copy
import random
import csv
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from coverage import X_MAX, X_MIN, CoverageModel, encode_split, fit_kwargs, manifest_files
from state_support import KDESupport, add_support_args, support_from_args, wrap_np
from evaluate import length_batches
from plot_error_vs_state import load_model, run_filter, shade_id_share
from train import load_config

Kappa = Optional[Union[float, str]]
GROUPS = ("id", "ood", "overall")
METRICS = ("pose", "x", "theta")
STATS = ("mse", "mse_lo", "mse_hi", "rmse", "rmse_lo", "rmse_hi")
BASELINE = "baseline"


# ── kappa ──────────────────────────────────────────────────────────────────

def parse_kappa(s: str) -> Kappa:
    t = s.strip().lower()
    if t in ("none", "null", "hard"):
        return None
    if t == "ratio":
        return "ratio"
    return float(t)


def kappa_label(k: Kappa) -> str:
    if k is None:
        return "none"
    return k if isinstance(k, str) else f"{k:g}"


# ── evaluation data + statistics ───────────────────────────────────────────

class Evaluation:
    """
    Evaluation trajectories, the filter runs on them and the cluster-bootstrap statistics.
    Time steps are classified ID / OOD by their true pose (inside / outside the support).
    """

    def __init__(self, files, support, args, device):
        self.batches = list(length_batches(files, args.batch_size))
        self.K = sum(len(b) for b in self.batches)
        self.support, self.args, self.device = support, args, device
        self.ex = np.linspace(X_MIN, X_MAX, args.bins_x + 1)
        self.et = np.linspace(-np.pi, np.pi, args.bins_theta + 1)
        rng = np.random.default_rng(args.seed + 12345)        # fixed draws shared by all configs (paired)
        self.W = (rng.multinomial(self.K, np.full(self.K, 1.0 / self.K), size=args.n_boot).astype(float)
                  if self.K >= 2 else None)
        self.masks = None                                       # per trajectory, set on the first run

    def run(self, model, mode: str) -> List[dict]:
        a = self.args
        trajs = run_filter(model, self.batches, a.num_particles, self.device, a.repeats, a.seed, mode)
        if self.masks is None:
            self.masks = []
            for d in trajs:
                ins = self.support.contains(d["gt_x"], d["gt_theta"])
                self.masks.append({"id": ins, "ood": ~ins, "overall": np.ones_like(ins)})
            self.id_masks = [m["id"] for m in self.masks]
            n = {g: int(sum(m[g].sum() for m in self.masks)) for g in GROUPS}
            print(f"Evaluation: {self.K} trajectories x {a.repeats} repeat(s) | time steps: "
                  f"ID {n['id']} ({100 * n['id'] / max(n['overall'], 1):.1f}%), OOD {n['ood']}, "
                  f"total {n['overall']}")
            if n["id"] == 0 or n["ood"] == 0:
                print("  WARNING: one of ID / OOD has no time steps; its error will be NaN.")
        return trajs

    def _ci(self, S, C):
        if self.W is None:
            return np.full(S.shape[1:], np.nan), np.full(S.shape[1:], np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # empty bins -> all-NaN slice
            v = (self.W @ S) / (self.W @ C)
            q = (1.0 - self.args.ci_level) / 2.0
            lo, hi = np.nanquantile(v, [q, 1.0 - q], axis=0)
        return lo, hi

    def _curve(self, trajs, key_bin, key_val, edges):
        nb = len(edges) - 1
        S = np.zeros((self.K, nb)); C = np.zeros((self.K, nb))
        for i, d in enumerate(trajs):
            idx = np.clip(np.digitize(d[key_bin], edges) - 1, 0, nb - 1)
            S[i] = np.bincount(idx, weights=d[key_val], minlength=nb)
            C[i] = np.bincount(idx, minlength=nb)
        tot = C.sum(0)
        with np.errstate(all="ignore"):
            mean = S.sum(0) / tot
        lo, hi = self._ci(S, C)
        bad = tot < self.args.min_bin_count
        nan = lambda v: np.where(bad, np.nan, v)
        return dict(mean=nan(mean), lo=nan(lo), hi=nan(hi), count=tot.astype(int))

    def summarize(self, trajs: List[dict]) -> Dict:
        rec: Dict = {}
        se = {"x": [d["se_x"] for d in trajs], "theta": [d["se_theta"] for d in trajs]}
        se["pose"] = [a + b for a, b in zip(se["x"], se["theta"])]
        for g in GROUPS:
            C = np.array([m[g].sum() for m in self.masks], dtype=float)
            rec[g] = {"n": int(C.sum())}
            for met in METRICS:
                if C.sum() == 0:
                    rec[g][met] = {k: float("nan") for k in STATS}
                    continue
                S = np.array([e[m[g]].sum() for e, m in zip(se[met], self.masks)])
                mse = float(S.sum() / C.sum())
                lo, hi = self._ci(S[:, None], C[:, None])
                lo, hi = float(lo[0]), float(hi[0])
                rec[g][met] = dict(mse=mse, mse_lo=lo, mse_hi=hi, rmse=mse ** 0.5,
                                   rmse_lo=max(lo, 0.0) ** 0.5 if lo == lo else lo,
                                   rmse_hi=max(hi, 0.0) ** 0.5 if hi == hi else hi)
        rec["curve"] = {"x": self._curve(trajs, "gt_x", "se_x", self.ex),
                        "theta": self._curve(trajs, "gt_theta", "se_theta", self.et)}
        return rec


# ── plotting (style follows plot_error_vs_state.py, Figure 1) ──────────────

PANELS = (("x", "Ground-truth cart position x (m)", "Average squared x error (m$^2$)"),
          ("theta", "Ground-truth pole angle θ (rad)", "Average squared θ error (rad$^2$)"))


def _band(ax, x, c, colour, yscale, alpha=0.15):
    lo = np.where(np.isnan(c["lo"]), c["lo"], np.maximum(c["lo"], 1e-12)) if yscale == "log" else c["lo"]
    ax.fill_between(x, lo, c["hi"], color=colour, alpha=alpha, lw=0)


def _axes(ev, base_trajs, args):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for d, m in zip(base_trajs, ev.id_masks):
        d["id"] = d["in_support"] = m
    for ax, (key, xl, yl), edges in zip(axes, PANELS, (ev.ex, ev.et)):
        shade_id_share(ax, base_trajs, "gt_x" if key == "x" else "gt_theta", edges,
                       f"share of ID time steps ({args.label} training poses)")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_xlim(edges[0], edges[-1])
    return fig, axes


def _finish(fig, axes, args, title):
    for ax in axes:
        ax.set_yscale(args.yscale)
        if args.yscale == "linear":
            ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, which="both")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])


def _centers(edges):
    return 0.5 * (edges[:-1] + edges[1:])


def _draw(axes, ev, rec, fmt, colour, label, yscale, alpha=0.15, **kw):
    for ax, (key, _, _), edges in zip(axes, PANELS, (ev.ex, ev.et)):
        c = rec["curve"][key]
        x = _centers(edges)
        ok = ~np.isnan(c["mean"])
        ax.plot(x[ok], c["mean"][ok], fmt, color=colour, label=label, **kw)
        _band(ax, x, c, colour, yscale, alpha)


def _stat_line(rec) -> str:
    return "   ".join(f"{g.upper()} {rec[g]['pose']['rmse']:.4f}" for g in GROUPS)


def _ci_note(args):
    return f"shaded: {int(round(args.ci_level * 100))}% CI (bootstrap over trajectories)"


def plot_config(rec, base, ev, base_trajs, args, title, path):
    fig, axes = _axes(ev, base_trajs, args)
    if rec is not base:
        _draw(axes, ev, base, "--o", "tab:red", "no correction", args.yscale, ms=4)
    _draw(axes, ev, rec, "-o", "tab:blue", title, args.yscale, ms=4)
    _finish(fig, axes, args, f"{title}\npose RMSE: {_stat_line(rec)}\n{_ci_note(args)}")
    fig.savefig(path, dpi=150); plt.close(fig)


def plot_overlay(base, picks, ev, base_trajs, args, path):
    fig, axes = _axes(ev, base_trajs, args)
    _draw(axes, ev, base, "--", "k", "no correction", args.yscale, alpha=0.10, lw=1.5)
    cmap = plt.get_cmap("tab10")
    for j, r in enumerate(picks):
        lab = f"#{r['rank']} kappa={r['kappa']}, delta={r['delta']:g}, beta={r['beta']:g}"
        _draw(axes, ev, r, "-o", cmap(j), lab, args.yscale, alpha=0.08, ms=3)
    _finish(fig, axes, args, f"Baseline and best configurations\n{_ci_note(args)}")
    fig.savefig(path, dpi=150); plt.close(fig)


def plot_heatmaps(results, kappas, deltas, betas, path):
    lookup = {(r["kappa"], r["delta"], r["beta"]): r for r in results}
    fig, axes = plt.subplots(len(GROUPS), len(kappas), figsize=(3.1 * len(kappas) + 0.6, 2.5 * len(GROUPS)),
                             squeeze=False)
    for i, m in enumerate(GROUPS):
        grids = []
        for k in kappas:
            G = np.full((len(deltas), len(betas)), np.nan)
            for a, d in enumerate(deltas):
                for b, be in enumerate(betas):
                    r = lookup.get((kappa_label(k), d, be))
                    if r is not None:
                        G[a, b] = r[m]["pose"]["rmse"]
            grids.append(G)
        fin = np.concatenate([g[np.isfinite(g)] for g in grids])
        vmin, vmax = (fin.min(), fin.max()) if fin.size else (0.0, 1.0)
        for j, (k, G) in enumerate(zip(kappas, grids)):
            ax = axes[i, j]
            ax.imshow(G, vmin=vmin, vmax=vmax, cmap="viridis_r", aspect="auto")
            ax.set_xticks(range(len(betas)))
            ax.set_xticklabels([f"{b:g}" for b in betas], fontsize=7)
            ax.set_yticks(range(len(deltas)))
            ax.set_yticklabels([f"{d:g}" for d in deltas], fontsize=7)
            for a in range(len(deltas)):
                for b in range(len(betas)):
                    if np.isfinite(G[a, b]):
                        ax.text(b, a, f"{G[a, b]:.4f}", ha="center", va="center", fontsize=6,
                                color="w" if G[a, b] > 0.5 * (vmin + vmax) else "k")
            if np.isfinite(G).any():
                a, b = np.unravel_index(np.nanargmin(G), G.shape)
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec="red", lw=1.8))
            if i == 0:
                ax.set_title(f"kappa = {kappa_label(k)}", fontsize=9)
            if i == len(GROUPS) - 1:
                ax.set_xlabel("beta", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{m.upper()}\ndelta", fontsize=8)
    fig.suptitle("Pose RMSE sqrt(mean dx² + dθ²); red box = best cell per panel; "
                 "colour scale shared within each row", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_support(support, trajs, args, path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    if hasattr(support, "cells"):
        ax.pcolormesh(support.ex, support.et, support.cells.T, cmap="Greens", alpha=0.35, vmin=0, vmax=1.5)
        title = f"ID support (green): cells with ≥ {support.min_share:g} of the {args.label} training poses"
    else:
        cx = np.linspace(X_MIN, X_MAX, 200); ct = np.linspace(-np.pi, np.pi, 200)
        GX, GT = np.meshgrid(cx, ct, indexing="ij")
        inside = support.contains(GX.ravel(), GT.ravel()).reshape(GX.shape)
        ax.pcolormesh(cx, ct, inside.T.astype(float), cmap="Greens", alpha=0.35, vmin=0, vmax=1.5, shading="auto")
        title = (f"ID support (green): state-KDE HDR of {Path(args.coverage).name} "
                 f"(log p_train ≥ log tau_x, delta_x = {float(support.cov.delta_x):g}), fixed for every config")
    gx = np.concatenate([d["gt_x"] for d in trajs]); gt = np.concatenate([d["gt_theta"] for d in trajs])
    ins = support.contains(gx, gt)
    step = max(1, len(gx) // 20000)
    ax.scatter(gx[ins][::step], gt[ins][::step], s=1, c="tab:blue", alpha=0.3, label="evaluated, ID")
    ax.scatter(gx[~ins][::step], gt[~ins][::step], s=1, c="tab:red", alpha=0.3, label="evaluated, OOD")
    ax.set_xlabel("x (m)"); ax.set_ylabel("θ (rad)")
    ax.set_title(title + "\npoints: shifted-policy time steps", fontsize=9)
    ax.legend(fontsize=8, markerscale=8, loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ── reporting ──────────────────────────────────────────────────────────────

def _cell(m):
    return f"{m['rmse']:.4f} [{m['rmse_lo']:.4f}, {m['rmse_hi']:.4f}]"


def _key(r, rank_by):
    v = r[rank_by]["pose"]["rmse"]
    return v if v == v else float("inf")


def render_markdown(rows, rank_by, level):
    head = ["rank", "kappa", "delta", "beta", "alpha", "ID RMSE", "OOD RMSE", "Overall RMSE"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join([
            str(r.get("rank", "--")), r["kappa"],
            "--" if r["delta"] is None else f"{r['delta']:g}",
            "--" if r["beta"] is None else f"{r['beta']:g}",
            "--" if r["alpha"] is None else f"{r['alpha']:.4f}",
            _cell(r["id"]["pose"]), _cell(r["ood"]["pose"]), _cell(r["overall"]["pose"])]) + " |")
    return (f"Pose RMSE sqrt(mean dx^2 + dtheta^2), with {int(round(level * 100))}% CI (bootstrap over "
            f"trajectories); sorted by {rank_by} (lower is better)\n\n" + "\n".join(lines))


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return _clean(o.item())
    if isinstance(o, float) and o != o:
        return None
    return o


def write_outputs(out_dir, base, results, args, ev):
    ranked = sorted(results, key=lambda r: _key(r, args.rank_by))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    (out_dir / "results.md").write_text(
        render_markdown([dict(base, rank="--")] + ranked, args.rank_by, args.ci_level) + "\n")
    with open(out_dir / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kappa", "delta", "beta", "alpha"]
                   + [f"{g}_{m}_{s}" for g in GROUPS for m in METRICS for s in STATS]
                   + [f"n_{g}" for g in GROUPS] + [f"rank_{args.rank_by}"])
        for r in [dict(base, rank="")] + results:
            w.writerow([r["kappa"], r["delta"], r["beta"], r["alpha"]]
                       + [r[g][m][s] for g in GROUPS for m in METRICS for s in STATS]
                       + [r[g]["n"] for g in GROUPS] + [r.get("rank", "")])
    with open(out_dir / "results.json", "w") as fh:
        json.dump(_clean(dict(args=vars(args), bin_centers_x=_centers(ev.ex),
                              bin_centers_theta=_centers(ev.et),
                              support=ev.support.to_dict(),
                              baseline=base, results=results)), fh, indent=1)
    return ranked


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-train", required=True,
                    help="Split the DPF was trained on: coverage fitting (its train_files) and the ID "
                         "support (all its files)")
    ap.add_argument("--eval-split", required=True,
                    help="Manifest of the SHIFTED policy (the only data evaluated)")
    ap.add_argument("--eval-files", choices=["test", "all"], default="test",
                    help="Trajectories of --eval-split to sample from: test = its test_files (default), all = "
                         "train_files + test_files")
    ap.add_argument("--test-only", action="store_true", help=argparse.SUPPRESS)   # old flag; now the default
    ap.add_argument("--support", choices=["kde", "grid"], default="kde",
                    help="ID region: kde = state-KDE HDR of --coverage (default; FIXED for every config, so the "
                         "ID / OOD split is the same for all of them); grid = visited (x, theta) cells")
    ap.add_argument("--coverage", default="output/checkpoints/coverage_right.pt",
                    help="Coverage model whose state-KDE HDR defines ID with --support kde (the one "
                         "plot_error_vs_state.py uses)")
    ap.add_argument("--checkpoint", required=True, help="DPF trained on --split-train")
    ap.add_argument("--label", default="right", help="Name of the training policy (plot labels)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--kappas", nargs="+", default=["none", "1", "3", "10", "ratio"],
                    help="none | sigmoid sharpness numbers | ratio")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.025, 0.05])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.9, 0.7, 0.5, 0.3, 0.1])
    ap.add_argument("--rank-by", choices=GROUPS, default="overall", help="group used to pick the best configs")
    ap.add_argument("--top-k", type=int, default=5, help="number of best configs to plot")
    ap.add_argument("--plots", choices=("top", "all", "none"), default="top")
    ap.add_argument("--num-particles", type=int, default=None, help="default: config filter.num_particles")
    ap.add_argument("--repeats", type=int, default=1, help="Filter runs per trajectory")
    ap.add_argument("--max-files", type=int, default=400,
                    help="Random subset of evaluated trajectories (each config reruns the filter on all of them)")
    ap.add_argument("--batch-size", type=int, default=16, help="Trajectories filtered at once")
    ap.add_argument("--bins-x", type=int, default=24, help="x bins of the curve plots")
    ap.add_argument("--bins-theta", type=int, default=24, help="theta bins of the curve plots")
    ap.add_argument("--min-bin-count", type=int, default=20, help="Bins with fewer time steps are left blank")
    add_support_args(ap)
    ap.add_argument("--yscale", choices=["log", "linear"], default="log")
    ap.add_argument("--ci-level", type=float, default=0.95)
    ap.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples (over trajectories)")
    ap.add_argument("--no-proposer", action="store_true")
    ap.add_argument("--out-dir", default="output/param_sweep")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out_dir)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    cfg = load_config(str(Path(args.config) if Path(args.config).is_absolute() else root / args.config))
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    args.num_particles = args.num_particles or cfg["filter"]["num_particles"]
    kappas = [parse_kappa(k) for k in args.kappas]
    deltas, betas = list(args.deltas), list(args.betas)

    # ── trained filter ──
    dpf = load_model(cfg, args.checkpoint, device, use_proposer)

    # ── ID support from the training poses ──
    if Path(args.eval_split).resolve() == Path(args.split_train).resolve():
        raise SystemExit("--eval-split must be the SHIFTED policy, not --split-train")
    if args.support == "kde":
        support = KDESupport(CoverageModel.load(args.coverage, device))
    else:
        support = support_from_args(args.split_train, args)
    print(f"ID support ({args.label}): {support.describe()}")

    # ── shifted-policy trajectories (files of the training split are never evaluated) ──
    which = ("test_files",) if args.eval_files == "test" or args.test_only else ("train_files", "test_files")
    own = set(manifest_files(args.split_train, ("train_files", "test_files")))
    files = [f for f in manifest_files(args.eval_split, which) if f not in own]
    if not files:
        raise RuntimeError("No readable shifted-policy trajectories.")
    n_pool = len(files)
    if args.max_files is not None and 0 < args.max_files < len(files):      # same draw as plot_error_vs_state.py
        files = sorted(random.Random(args.seed).sample(files, args.max_files))
    print(f"Evaluation data: {len(files)} random trajectories (seed {args.seed}) of {n_pool} "
          f"{' + '.join(which)} of {args.eval_split}")
    ev = Evaluation(files, support, args, device)

    # ── fit-side features (encoded once, as CoverageModel.fit_from_split) ──
    data = encode_split(dpf, args.split_train, cfg, device, args.seed, verbose=True)
    fit_pose, fit_enc, fit_traj = data["fit"]
    ho_pose, ho_enc, _ = data["held_out"]

    # ── baseline: no correction ──
    t0 = time.time()
    base_trajs = ev.run(dpf, "plain")
    base = dict(kappa=BASELINE, delta=None, beta=None, alpha=None, **ev.summarize(base_trajs))
    print(f"baseline (no correction)  pose RMSE  ID {_cell(base['id']['pose'])}  "
          f"OOD {_cell(base['ood']['pose'])}  overall {_cell(base['overall']['pose'])}   "
          f"[{time.time() - t0:.0f}s]")
    plot_support(support, base_trajs, args, out / "support.png")
    plot_config(base, base, ev, base_trajs, args, "no correction", out / "plots" / "baseline.png")

    # ── sweep ──
    total = len(kappas) * len(deltas) * len(betas)
    results: List[Dict] = []
    failed: List[str] = []
    done, t_sweep = 0, time.time()
    for kappa in kappas:
        for delta in deltas:
            c = copy.deepcopy(cfg)
            c.setdefault("coverage", {}).update(kappa_x=kappa, kappa_y=kappa, delta_x=delta, delta_y=delta,
                                                beta=betas[0])
            try:
                cov = CoverageModel.fit(fit_pose, fit_enc, ho_pose, ho_enc, device, fit_traj=fit_traj,
                                        **fit_kwargs(c), seed=args.seed, verbose=False)
            except Exception as exc:                                  # keep sweeping
                failed.append(f"kappa={kappa_label(kappa)} delta={delta:g}: {exc}")
                print(f"  FIT FAILED  {failed[-1]}")
                done += len(betas)
                continue
            dpf.set_coverage(cov, enabled=False)
            for beta in betas:
                cov.set_beta(beta)
                rec = dict(kappa=kappa_label(kappa), delta=delta, beta=beta, alpha=float(cov.alpha),
                           **ev.summarize(ev.run(dpf, "corrected")))
                results.append(rec)
                done += 1
                eta = (time.time() - t_sweep) / done * (total - done) / 60
                print(f"[{done:>3}/{total}] kappa={rec['kappa']:<6} delta={delta:<6g} beta={beta:<4g} "
                      f"alpha={rec['alpha']:.3f}  pose RMSE ID {rec['id']['pose']['rmse']:.4f}  "
                      f"OOD {rec['ood']['pose']['rmse']:.4f}  overall {rec['overall']['pose']['rmse']:.4f}"
                      f"   [ETA {eta:.1f} min]")
    dpf.set_coverage(None, enabled=False)
    if not results:
        raise SystemExit("every configuration failed to fit:\n  " + "\n  ".join(failed))

    ranked = write_outputs(out, base, results, args, ev)
    print("\n" + render_markdown([dict(base, rank="--")] + ranked[:10], args.rank_by, args.ci_level))
    print("\nBest configuration per group (pose RMSE):")
    for g in GROUPS:
        r = min(ranked, key=lambda x: _key(x, g))
        print(f"  {g:>7}: kappa={r['kappa']:<6} delta={r['delta']:<6g} beta={r['beta']:<4g} "
              f"RMSE={_cell(r[g]['pose'])}   (baseline {_cell(base[g]['pose'])})")
    if failed:
        print("\nFailed fits (skipped):\n  " + "\n  ".join(failed))

    # ── plots ──
    plot_heatmaps(results, kappas, deltas, betas, out / "summary_heatmaps.png")
    if args.plots != "none":
        picks = ranked if args.plots == "all" else ranked[:args.top_k]
        for r in picks:
            title = f"kappa={r['kappa']}, delta={r['delta']:g}, beta={r['beta']:g}"
            fname = f"top{r['rank']:02d}_kappa{r['kappa']}_d{r['delta']:g}_b{r['beta']:g}.png"
            plot_config(r, base, ev, base_trajs, args, title, out / "plots" / fname)
        plot_overlay(base, ranked[:args.top_k], ev, base_trajs, args,
                     out / "plots" / "top_configs_error_vs_state.png")
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
