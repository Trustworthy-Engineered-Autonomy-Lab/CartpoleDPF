#!/usr/bin/env python3
"""
visualize_filters.py
====================
Animation of four filters running on one trajectory of the shifted policy:

    Original   the nominal DPF                              (--checkpoint)
    Corrected  the same DPF with the corrected likelihood   (coverage.py)
    Gated      the same DPF with OOD gating                 (dpf.py, use_gating)
    Shifted    a DPF trained on the shifted policy          (--checkpoint-ref)

Every filter is run once over the whole trajectory with dpf.forward -- the
same code evaluate.py and plot_error_vs_state.py use -- and with the same
random seed; the animation then replays the stored particles and weights.

Panels (per frame)
    top row     observation image (with its ID/OOD labels) | x(t) | θ(t) | pose error(t)
    bottom row  weighted particles of each filter in the (x, θ) plane
                (after the likelihood update, before resampling), over the
                ID region (state HDR) of the main model's coverage model

The trajectory is a random one from --eval-split (a new one on every run;
the seed used is printed -- pass it back with --pick-seed), or --trajectory.

Example
-------
  python visualize_filters.py \
      --eval-split splits/split_cartpole_left_decoupled_blur.json \
      --checkpoint output/checkpoints/best_model_right.pt \
      --coverage   output/checkpoints/coverage_right.pt \
      --checkpoint-ref output/checkpoints/best_model_left.pt \
      --output-video output/filters_live.mp4
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter, writers

from coverage import CoverageModel, X_MAX, X_MIN
from evaluate import load_traj
from train import build_dpf, load_config
from visualize_corrected import manifest_paths, random_trajectory, with_wrap_breaks

COLOURS = {"orig": "tab:red", "corr": "tab:blue", "gated": "tab:orange", "ref": "tab:green"}


def wrap_np(a):
    return np.arctan2(np.sin(a), np.cos(a))


def load_model(cfg, path, device, use_proposer):
    m = build_dpf(cfg, use_proposer, device)
    ck = torch.load(path, map_location=device)
    m.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    return m.eval()


@torch.no_grad()
def run(model, images, actions, N, seed, mode):
    """Run one filter over the whole trajectory; returns numpy arrays over time."""
    model.use_correction = mode == "corrected"
    model.use_gating = mode == "gated"
    torch.manual_seed(seed)
    part, wts, _, _ = model(images[None], actions[None], N)
    model.use_correction = model.use_gating = False
    p = part[0].cpu().numpy()                     # (T, N, 4)
    w = wts[0].cpu().numpy()                      # (T, N)
    w = w / np.clip(w.sum(1, keepdims=True), 1e-12, None)
    est_x = (w * p[..., 0]).sum(1)
    est_t = np.arctan2((w * np.sin(p[..., 2])).sum(1), (w * np.cos(p[..., 2])).sum(1))
    return dict(x=p[..., 0], theta=wrap_np(p[..., 2]), w=w, est_x=est_x, est_theta=est_t,
                ess=1.0 / np.clip((w ** 2).sum(1), 1e-12, None))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-split", required=True, help="Manifest of the shifted policy (trajectory pool)")
    ap.add_argument("--checkpoint", required=True, help="Main model (original / corrected / gated)")
    ap.add_argument("--coverage", required=True, help="coverage.pt of the main model")
    ap.add_argument("--checkpoint-ref", required=True, help="Model trained on the shifted policy")
    ap.add_argument("--beta", type=float, default=None, help="beta of the correction (default: fitted)")
    ap.add_argument("--label", default="right", help="Name of the main model's training policy")
    ap.add_argument("--ref-label", default="left", help="Name of the shifted policy")
    ap.add_argument("--trajectory", default=None, help="Explicit .npz trajectory (overrides the random pick)")
    ap.add_argument("--pick-seed", type=int, default=None,
                    help="Seed of the random pick (default: a new trajectory every run)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--num-particles", type=int, default=None)
    ap.add_argument("--no-proposer", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="Filter random seed (same for every filter)")
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--output-video", default="output/filters_live.mp4")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    root = Path(__file__).resolve().parent
    cfg = load_config(str(Path(args.config) if Path(args.config).is_absolute() else root / args.config))
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    N = args.num_particles or cfg["filter"]["num_particles"]

    main_m = load_model(cfg, args.checkpoint, device, use_proposer)
    ref_m = load_model(cfg, args.checkpoint_ref, device, use_proposer)
    cov = CoverageModel.load(args.coverage, device)
    if args.beta is not None:
        cov.set_beta(args.beta)
    main_m.set_coverage(cov, enabled=False)
    print(f"Correction: alpha = {cov.alpha:.4f}, beta = {cov.beta:.4f}")

    # ── trajectory ──
    if args.trajectory:
        traj_path = Path(args.trajectory)
        print(f"Using trajectory: {traj_path}")
    else:
        traj_path = random_trajectory(manifest_paths(args.eval_split), args.pick_seed)
    images_np, states_np, actions_np = load_traj(str(traj_path))
    T = len(images_np)
    gt_x, gt_th = states_np[:, 0], wrap_np(states_np[:, 2])
    images = torch.from_numpy(images_np).to(device)
    actions = torch.from_numpy(actions_np).to(device)

    # ── run the four filters ──
    filters = {
        "orig": (f"Original ({args.label})", run(main_m, images, actions, N, args.seed, "plain")),
        "corr": (f"Corrected ({args.label})", run(main_m, images, actions, N, args.seed, "corrected")),
        "gated": (f"Gated ({args.label}, OOD off)", run(main_m, images, actions, N, args.seed, "gated")),
        "ref": (f"Trained on {args.ref_label}", run(ref_m, images, actions, N, args.seed, "plain")),
    }
    for key, (label, r) in filters.items():
        r["err"] = np.hypot(r["est_x"] - gt_x, wrap_np(r["est_theta"] - gt_th))

    # labels of the true state and of every image (main model's coverage model)
    with torch.no_grad():
        zx_gt = cov.state_out_of_hdr(torch.from_numpy(gt_x).to(device),
                                     torch.from_numpy(gt_th).to(device)).cpu().numpy()
        zy = cov.image_out_of_hdr(torch.cat([main_m.encoder(images[i:i + 256])
                                             for i in range(0, T, 256)])).cpu().numpy()
        gx_t = torch.linspace(X_MIN, X_MAX, 160, device=device)
        gth_t = torch.linspace(-np.pi, np.pi, 160, device=device)
        GX, GT = torch.meshgrid(gx_t, gth_t, indexing="ij")
        margin = (cov.state_logdensity(GX, GT) - cov.log_tau_x).cpu().numpy()
    gx, gth = gx_t.cpu().numpy(), gth_t.cpu().numpy()

    # ── figure ──
    fig, axs = plt.subplots(2, 4, figsize=(22, 10.5))
    ax_img, ax_x, ax_th, ax_err = axs[0]
    im = ax_img.imshow(images_np[0, 0], cmap="gray", vmin=0, vmax=1)
    ax_img.axis("off")

    ts = np.arange(T)
    lines = {}
    for ax, gt, ylim, ylabel, title in ((ax_x, gt_x, (X_MIN, X_MAX), "Cart position x (m)", "Cart position"),
                                        (ax_th, gt_th, (-np.pi, np.pi), "Pole angle θ (rad)", "Pole angle")):
        ax.plot(*((ts, gt) if ax is ax_x else with_wrap_breaks(ts, gt)), color="k", lw=1.0, alpha=0.25)
        g, = ax.plot([], [], "k", lw=1.8, label="Ground truth")
        lines[ax] = {"gt": g}
        for key, (label, _) in filters.items():
            lines[ax][key], = ax.plot([], [], color=COLOURS[key], lw=1.3, label=label)
        ax.set_xlim(0, T - 1); ax.set_ylim(*ylim)
        ax.set_xlabel("Timestep"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(alpha=0.2)
    ax_x.legend(fontsize=8, loc="best")

    err_lines = {key: ax_err.plot([], [], color=COLOURS[key], lw=1.3, label=label)[0]
                 for key, (label, _) in filters.items()}
    emax = max(r["err"].max() for _, r in filters.values())
    ax_err.set_xlim(0, T - 1); ax_err.set_ylim(0, 1.05 * max(emax, 0.05))
    ax_err.set_xlabel("Timestep"); ax_err.set_ylabel("sqrt(dx² + dθ²)")
    ax_err.set_title("Pose error of the weighted mean (grey: true state OOD)")
    for t in np.nonzero(zx_gt)[0]:                       # shade frames with an OOD true state
        ax_err.axvspan(t - 0.5, t + 0.5, color="0.85", lw=0, zorder=0)
    ax_err.grid(alpha=0.2); ax_err.legend(fontsize=8, loc="upper left")

    scat = {}
    for ax, (key, (label, _)) in zip(axs[1], filters.items()):
        ax.contourf(gx, gth, margin.T, levels=[0.0, np.inf], colors=["tab:green"], alpha=0.12)
        ax.contour(gx, gth, margin.T, levels=[0.0], colors=["tab:green"], linewidths=1)
        sc = ax.scatter([], [], s=9, c=[], cmap="viridis", vmin=0, vmax=1, edgecolors="none")
        gt_pt, = ax.plot([], [], "k*", ms=14, mec="white", label="Ground truth")
        est_pt, = ax.plot([], [], "X", color=COLOURS[key], ms=11, mec="white", label="Weighted mean")
        ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(-np.pi, np.pi)
        ax.set_xlabel("Particle x (m)"); ax.set_ylabel("Particle θ (rad)")
        ax.legend(fontsize=7, loc="upper left")
        scat[key] = (ax, sc, gt_pt, est_pt, label)

    status = fig.suptitle("")
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3.5)

    # ── writer ──
    out = Path(args.output_video).expanduser()
    if out.suffix.lower() == ".gif":
        writer = PillowWriter(fps=args.fps)
    elif writers.is_available("ffmpeg"):
        out = out.with_suffix(".mp4")
        writer = FFMpegWriter(fps=args.fps, codec="h264", bitrate=4000)
    else:
        out = out.with_suffix(".gif")
        warnings.warn(f"FFmpeg unavailable; saving GIF instead: {out}")
        writer = PillowWriter(fps=args.fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Rendering {T} frames to {out}")

    with writer.saving(fig, str(out), dpi=100):
        for t in range(T):
            xs = ts[:t + 1]
            im.set_data(images_np[t, 0])
            ax_img.set_title(f"{traj_path.name}\nt = {t}/{T - 1}   true x = {gt_x[t]:+.2f} m, θ = {gt_th[t]:+.2f} rad\n"
                             f"true state {'OOD' if zx_gt[t] else 'ID'},  image {'OOD' if zy[t] else 'ID'}",
                             fontsize=9)
            lines[ax_x]["gt"].set_data(xs, gt_x[:t + 1])
            lines[ax_th]["gt"].set_data(*with_wrap_breaks(xs, gt_th[:t + 1]))
            for key, (label, r) in filters.items():
                lines[ax_x][key].set_data(xs, r["est_x"][:t + 1])
                lines[ax_th][key].set_data(*with_wrap_breaks(xs, r["est_theta"][:t + 1]))
                err_lines[key].set_data(xs, r["err"][:t + 1])
                ax, sc, gt_pt, est_pt, _ = scat[key]
                w = r["w"][t]
                order = np.argsort(w)                     # heaviest particles drawn on top
                sc.set_offsets(np.column_stack([r["x"][t][order], r["theta"][t][order]]))
                sc.set_array(w[order] / max(float(w.max()), 1e-12))
                gt_pt.set_data([gt_x[t]], [gt_th[t]])
                est_pt.set_data([r["est_x"][t]], [r["est_theta"][t]])
                ax.set_title(f"{label}\nerror {r['err'][t]:.3f}   mean so far {r['err'][:t + 1].mean():.3f}   "
                             f"ESS {r['ess'][t]:.0f}/{N}", fontsize=9)
            status.set_text("Weighted particles (colour = weight / max weight), green = ID region of the "
                            f"{args.label} model  |  t = {t + 1}/{T}")
            writer.grab_frame()

    plt.close(fig)
    print(f"Saved: {out.resolve()}")
    print("Mean pose error over the trajectory:")
    for key, (label, r) in filters.items():
        print(f"  {label:<28} {r['err'].mean():.4f}   (mean squared {np.mean(r['err'] ** 2):.4f})")


if __name__ == "__main__":
    main()
