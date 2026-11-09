#!/usr/bin/env python3
"""
plot_error_vs_state.py
======================
Error of several filters against the ground-truth state on trajectories of a
(shifted) policy:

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
    Reference  a DPF trained on the evaluated policy     (--checkpoint-ref, optional)

All filters run on whole trajectories from t = 0, with the same random seeds.

Figure 1 -- error_vs_state.png / .csv
    left:  average squared x error (m^2) against the ground-truth cart position x
    right: average squared theta error (rad^2, wrapped) against the ground-truth
           pole angle theta
    Shaded bands: 95% bootstrap confidence intervals, resampling whole
    trajectories (--n-boot resamples).  Green background: bins visited by the
    main model's training data (at least --train-min-share of its poses).

Figure 2 -- error_heatmap.png / .npz
    Mean squared x error (top row) and theta error (bottom row) in each
    (x, theta) bin, one column per filter, plus a panel with the number of
    frames per bin.  Bins with fewer than --min-count frames are blank.  The
    contour is the boundary of the state HDR (ID region) of the coverage model.

Example
-------
  python plot_error_vs_state.py \
      --split-train splits/split_cartpole_right_decoupled_blur.json \
      --eval-split  splits/split_cartpole_left_decoupled_blur.json \
      --checkpoint  output/checkpoints/best_model_right.pt \
      --coverage    output/checkpoints/coverage_right.pt \
      --checkpoint-ref output/checkpoints/best_model_left.pt \
      --max-files 200 --out-dir output/plots_gating
"""

from __future__ import annotations

import argparse
import csv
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
from train import build_dpf, load_config

COLOURS = {"orig": "tab:red", "corr": "tab:blue", "gated": "tab:orange", "ref": "tab:green"}


def wrap_np(a):
    return np.arctan2(np.sin(a), np.cos(a))


def load_model(cfg, path, device, use_proposer):
    m = build_dpf(cfg, use_proposer, device)
    ck = torch.load(path, map_location=device)
    m.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    return m.eval()


# ── running the filters ────────────────────────────────────────────────────

@torch.no_grad()
def run_filter(model, batches, N, device, repeats, seed, mode):
    """
    mode: "plain", "corrected" or "gated".  Returns a list (one entry per
    trajectory, in batch order) of dicts with per-frame arrays
    gt_x, gt_theta, se_x, se_theta; repeats are concatenated per trajectory.
    """
    model.use_correction = mode == "corrected"
    model.use_gating = mode == "gated"
    out = []
    for bi, files in enumerate(batches):
        data = [load_traj(f) for f in files]
        images = torch.from_numpy(np.stack([d[0] for d in data])).to(device)
        states = np.stack([d[1] for d in data])
        actions = torch.from_numpy(np.stack([d[2] for d in data])).to(device)
        per = [dict(gt_x=[], gt_theta=[], se_x=[], se_theta=[]) for _ in files]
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
        out += [{k: np.concatenate(v) for k, v in d.items()} for d in per]
        del images, actions
    model.use_correction = model.use_gating = False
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


def plot_lines(results, train_pose, args, out_png, out_csv, rng):
    panels = [("gt_x", "se_x", np.linspace(X_MIN, X_MAX, args.bins_x + 1),
               "Ground-truth cart position x (m)", "Average squared x error (m$^2$)", 0),
              ("gt_theta", "se_theta", np.linspace(-np.pi, np.pi, args.bins_theta + 1),
               "Ground-truth pole angle θ (rad)", "Average squared θ error (rad$^2$)", 1)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    rows = []
    for ax, (kb, kv, edges, xlabel, ylabel, col) in zip(axes, panels):
        centers = 0.5 * (edges[:-1] + edges[1:])
        shade_training(ax, train_pose[:, col], edges, args.train_min_share,
                       f"{args.label} training range")
        for key, (label, trajs) in results.items():
            S, C = per_traj_bin_sums(trajs, kb, kv, edges)
            mean, lo, hi, cnt = bootstrap_bins(S, C, args.n_boot, rng)
            ok = cnt >= args.min_count
            ax.plot(centers[ok], mean[ok], "-o", ms=4, lw=1.8, color=COLOURS[key], label=label)
            ax.fill_between(centers[ok], lo[ok], hi[ok], color=COLOURS[key], alpha=0.2, lw=0)
            for c, m_, l_, h_, n_ in zip(centers, mean, lo, hi, cnt):
                rows.append([label, kb, f"{c:.4f}", f"{m_:.6g}", f"{l_:.6g}", f"{h_:.6g}", int(n_)])
        ax.set_yscale(args.yscale)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_xlim(edges[0], edges[-1])
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=9, loc="best")
    fig.suptitle(f"Error vs state on {len(next(iter(results.values()))[1])} trajectories "
                 f"of the evaluated policy\nshaded: 95% CI (bootstrap over trajectories, "
                 f"{args.n_boot} resamples)")
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(out_png, dpi=150); plt.close(fig)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filter", "bin_by", "bin_center", "mean_sq_error", "ci_low", "ci_high", "frames"])
        w.writerows(rows)


# ── heatmap ────────────────────────────────────────────────────────────────

def plot_heatmap(results, cov, device, args, out_png, out_npz):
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

    # ID region of the state space (the state HDR), for the contour
    with torch.no_grad():
        cx = torch.linspace(X_MIN, X_MAX, 160, device=device)
        ct = torch.linspace(-np.pi, np.pi, 160, device=device)
        GX, GT = torch.meshgrid(cx, ct, indexing="ij")
        margin = (cov.state_logdensity(GX, GT) - cov.log_tau_x).cpu().numpy()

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
            ax.contour(cx.cpu().numpy(), ct.cpu().numpy(), margin.T, levels=[0.0],
                       colors="tab:green", linewidths=1.0)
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
            ax.contour(cx.cpu().numpy(), ct.cpu().numpy(), margin.T, levels=[0.0],
                       colors="tab:green", linewidths=1.0)
            ax.set_title("frames per bin\n(green: state HDR boundary)", fontsize=9)
            ax.set_xlabel("x (m)"); ax.set_ylabel("θ (rad)"); ax.set_facecolor("#dddddd")
            fig.colorbar(imc, ax=ax, label="frames")
        else:
            ax.axis("off")
    fig.suptitle(f"Mean squared error per (x, θ) bin; blank: fewer than {args.min_count} frames")
    fig.savefig(out_png, dpi=140); plt.close(fig)
    np.savez(out_npz, x_edges=ex, theta_edges=et, counts=counts,
             **{f"{k}_{e}": v for (k, e), v in maps.items()})


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-train", required=True,
                    help="Split the main model was trained on (training range; coverage refit)")
    ap.add_argument("--eval-split", required=True, help="Manifest of the evaluated (shifted) policy")
    ap.add_argument("--test-only", action="store_true", help="Use only test_files of --eval-split")
    ap.add_argument("--checkpoint", required=True, help="Main model (original / corrected / gated)")
    ap.add_argument("--coverage", required=True, help="coverage.pt of the main model (refit if missing)")
    ap.add_argument("--checkpoint-ref", default=None,
                    help="Optional reference model trained on the evaluated policy")
    ap.add_argument("--beta", type=float, default=None, help="beta of the correction (default: fitted)")
    ap.add_argument("--label", default="right", help="Name of the main model's training policy")
    ap.add_argument("--ref-label", default="left", help="Name of the reference model's training policy")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--num-particles", type=int, default=None)
    ap.add_argument("--max-files", type=int, default=200, help="Random subset of evaluated trajectories")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=1, help="Filter runs per trajectory")
    ap.add_argument("--bins-x", type=int, default=24)
    ap.add_argument("--bins-theta", type=int, default=24)
    ap.add_argument("--heat-bins-x", type=int, default=24)
    ap.add_argument("--heat-bins-theta", type=int, default=24)
    ap.add_argument("--min-count", type=int, default=20,
                    help="Bins with fewer frames are not drawn")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--train-min-share", type=float, default=0.001,
                    help="Training-range shading: bins with at least this share of training poses")
    ap.add_argument("--max-train-files", type=int, default=400,
                    help="Training trajectories read for the training-range shading")
    ap.add_argument("--yscale", choices=["log", "linear"], default="log")
    ap.add_argument("--no-proposer", action="store_true")
    ap.add_argument("--out-dir", default="output/plots_gating")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    cfg = load_config(str(Path(args.config) if Path(args.config).is_absolute() else root / args.config))
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    N = args.num_particles or cfg["filter"]["num_particles"]

    model = load_model(cfg, args.checkpoint, device, use_proposer)
    if os.path.exists(args.coverage):
        cov = CoverageModel.load(args.coverage, device)
        print(f"Loaded coverage model: {args.coverage}")
    else:
        cov = CoverageModel.fit_from_split(model, args.split_train, cfg, device, seed=args.seed)
        cov.save(args.coverage)
    if args.beta is not None:
        cov.set_beta(args.beta)
    model.set_coverage(cov, enabled=False)
    print(f"Correction: alpha = {cov.alpha:.4f}, beta = {cov.beta:.4f};  "
          f"gating uses the hard HDR labels (delta_x = {cov.delta_x}, delta_y = {cov.delta_y})")
    ref = load_model(cfg, args.checkpoint_ref, device, use_proposer) if args.checkpoint_ref else None

    which = ("test_files",) if args.test_only else ("train_files", "test_files")
    files = manifest_files(args.eval_split, which, args.max_files, args.seed)
    batches = list(length_batches(files, args.batch_size))
    order = [f for b in batches for f in b]
    print(f"Evaluating {len(order)} trajectories, {N} particles, {args.repeats} repeat(s)")

    results = {
        "orig": (f"Original {args.label} DPF", run_filter(model, batches, N, device, args.repeats, args.seed, "plain")),
        "corr": (f"Corrected {args.label} DPF", run_filter(model, batches, N, device, args.repeats, args.seed, "corrected")),
        "gated": (f"Gated {args.label} DPF (OOD off)", run_filter(model, batches, N, device, args.repeats, args.seed, "gated")),
    }
    if ref is not None:
        results["ref"] = (f"{args.ref_label} DPF (trained on this policy)",
                          run_filter(ref, batches, N, device, args.repeats, args.seed, "plain"))

    print("\nOverall mean squared error (all frames)")
    for key, (label, trajs) in results.items():
        sx = np.concatenate([d["se_x"] for d in trajs]); st = np.concatenate([d["se_theta"] for d in trajs])
        print(f"  {label:<40} x {sx.mean():.4f} m^2   θ {st.mean():.4f} rad^2   pose {(sx + st).mean():.4f}")

    tr_files = manifest_files(args.split_train, ("train_files",), args.max_train_files, args.seed)
    train_pose = np.concatenate([np.load(f)["states"][:, (0, 2)] for f in tr_files])
    train_pose[:, 1] = wrap_np(train_pose[:, 1])

    rng = np.random.default_rng(args.seed)
    plot_lines(results, train_pose, args, out / "error_vs_state.png", out / "error_vs_state.csv", rng)
    plot_heatmap(results, cov, device, args, out / "error_heatmap.png", out / "error_heatmap.npz")
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
