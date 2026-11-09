#!/usr/bin/env python3
"""
visualize_corrected.py
======================
Side-by-side animation of the ORIGINAL CartPole DPF (plain learned likelihood)
and the CORRECTED DPF (corrected likelihood of coverage.py, paper eq. 10)
running on the same trajectory.

Panels (per timestep)
    top row
      1. observation image
      2. cart position x over time: ground truth, original mean, corrected mean
      3. pole angle θ over time:    ground truth, original mean, corrected mean
      4. labels over time: z_x at the ground-truth state, z_y of the current
         image (1 = OOD; soft values in [0, 1] with sigmoid labels), and the
         z_x-weighted share of the corrected filter's weight (weight on OOD states)
    bottom row
      5. weighted particles in the (x, θ) plane, ORIGINAL   (after likelihood
         update, before resampling -- same ordering as dpf.py), on top of the
         ID region of the state space (the (1 - delta_x) HDR of p_train)
      6. same, CORRECTED (same colour scale)
      7. effective sample size over time
      8. pose error over time (sqrt(dx^2 + dθ^2))

Both filters use the same checkpoint, the same initial particles and the same
random numbers at every step, so differences come only from the likelihood.

The trajectory is chosen (unless --trajectory is given) from --eval-split, or
from the training split if omitted:
    --pick ood     (default) the one that spends the most frames at OOD states
                   (z_x > 0.5 at the ground truth) -- a worst case, the same
                   trajectory on every run
    --pick random  a uniformly random one; a new one on every run unless
                   --pick-seed is given (the seed used is printed)

Example
-------
  python visualize_corrected.py \
      --split      splits/split_cartpole_right_decoupled_blur.json \
      --eval-split splits/split_cartpole_left_decoupled_blur.json \
      --checkpoint output/checkpoints/best_model_right.pt \
      --coverage   output/checkpoints/coverage_right.pt \
      --num-particles 200 \
      --output-video output/original_vs_corrected.mp4

Saves MP4 if FFmpeg is available, otherwise a GIF.  Use --live to also show
the window while rendering.
"""

from __future__ import annotations

import argparse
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
if "--live" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter, writers

from coverage import CoverageModel, X_MAX, X_MIN
from dataset import _abs
from train import build_dpf, load_config


def wrap_np(a):
    return np.arctan2(np.sin(a), np.cos(a))


def with_wrap_breaks(t, theta):
    """Insert NaNs where θ wraps across ±π so line plots don't draw a vertical jump."""
    t, theta = np.asarray(t, float), np.asarray(theta, float)
    if len(theta) < 2:
        return t, theta
    jumps = np.where(np.abs(np.diff(theta)) > np.pi)[0] + 1
    return np.insert(t, jumps, np.nan), np.insert(theta, jumps, np.nan)


# ── data helpers ───────────────────────────────────────────────────────────

def manifest_paths(path: str, train: bool = True, test: bool = True):
    with open(path) as fh:
        m = json.load(fh)
    names = (m.get("train_files", []) if train else []) + (m.get("test_files", []) if test else [])
    return [Path(n) if Path(n).is_absolute() else Path(_abs(n)) for n in names]


@torch.no_grad()
def choose_trajectory(paths, cov, device):
    """Pick the trajectory with the most frames at OOD states."""
    best = None
    for p in paths:
        if not p.exists():
            continue
        try:
            with np.load(p) as d:
                st = np.asarray(d["states"], dtype=np.float32)
        except Exception:
            continue
        x = torch.from_numpy(st[:, 0]).to(device)
        th = torch.from_numpy(st[:, 2]).to(device)
        m = (cov.state_logdensity(x, th) - cov.log_tau_x).cpu().numpy()
        key = (int(np.count_nonzero(m < 0)), -float(m.mean()))
        if best is None or key > best[0]:
            best = (key, p, len(m))
    if best is None:
        raise RuntimeError("No readable candidate trajectories.")
    (count, _), path, T = best
    print(f"Selected trajectory: {path}")
    print(f"  frames at OOD states: {count}/{T}")
    if count == 0:
        warnings.warn("No candidate visits OOD states; using the best anyway.")
    return path


def random_trajectory(paths, seed=None):
    """Pick a uniformly random existing trajectory; returns (path, seed used)."""
    paths = [p for p in paths if p.exists()]
    if not paths:
        raise RuntimeError("No readable candidate trajectories.")
    if seed is None:
        seed = random.SystemRandom().randrange(2 ** 31)
    path = random.Random(seed).choice(paths)
    print(f"Selected trajectory (random, --pick-seed {seed}): {path}")
    return path


def load_trajectory(path):
    with np.load(path) as d:
        images = np.asarray(d["images"], dtype=np.float32)
        states = np.asarray(d["states"], dtype=np.float32)
        actions = np.asarray(d["actions"], dtype=np.float32).reshape(-1)
    if images.ndim == 3:
        images = images[:, None]
    T = min(len(images), len(states), len(actions))
    return images[:T], states[:T], actions[:T]


# ── one filter step (mirrors DifferentiableParticleFilter.forward) ─────────

@torch.no_grad()
def filter_step(model, t, particles, weights, encoding, actions, N, correction, seed):
    """Advance one timestep. Returns (particles, weights) after the likelihood update."""
    torch.manual_seed(seed + t)           # identical randomness for both variants
    model.use_correction = correction
    if t > 0:
        particles_r = model.resample(particles, weights)
        n_prop = max(0, min(N, int(round(model.propose_ratio * N)))) if model.use_proposer else 0
        n_std = N - n_prop
        if model.use_proposer and n_prop > 0:
            if n_std > 0:
                standard = model.motion_update(particles_r[:, :n_std], actions[t - 1:t])
                proposed = model.propose_particles(encoding, n_prop)
                particles = torch.cat([standard, proposed], dim=1)
            else:
                particles = model.propose_particles(encoding, N)
        else:
            particles = model.motion_update(particles_r, actions[t - 1:t])
        weights = torch.full((1, N), 1.0 / N, device=particles.device)
    liks = model.compute_likelihoods(encoding, particles)
    weights = weights * liks
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
    return particles, weights


def summarize(particles, weights):
    """(x, θ, w) of the particles and the weighted-mean pose (circular in θ)."""
    x = particles[0, :, 0].cpu().numpy()
    th = wrap_np(particles[0, :, 2].cpu().numpy())
    w = weights[0].cpu().numpy()
    w = w / max(float(w.sum()), 1e-12)
    est_x = float((x * w).sum())
    est_th = float(np.arctan2((np.sin(th) * w).sum(), (np.cos(th) * w).sum()))
    return x, th, w, est_x, est_th


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="Training split manifest (fits coverage)")
    ap.add_argument("--eval-split", default=None, help="Manifest to pick the trajectory from (default: --split)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--coverage", default=None, help="coverage.pt from coverage_fit.py (refit if missing)")
    ap.add_argument("--beta", type=float, default=None,
                    help="beta hyper-parameter of the correction (default: the fitted value)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--trajectory", default=None, help="Explicit .npz trajectory (overrides --pick)")
    ap.add_argument("--pick", choices=["ood", "random"], default="ood",
                    help="ood: trajectory with the most OOD-state frames; random: a random one")
    ap.add_argument("--pick-seed", type=int, default=None,
                    help="Seed for --pick random (default: a new random trajectory every run)")
    ap.add_argument("--num-particles", type=int, default=200)
    ap.add_argument("--no-proposer", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--output-video", default="output/original_vs_corrected.mp4")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--live", action="store_true", help="Also show the window while rendering")
    args = ap.parse_args()

    device = torch.device(args.device)
    N = args.num_particles
    root = Path(__file__).resolve().parent   # project root
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else root / args.config
    cfg = load_config(str(cfg_path))

    # ── model + coverage ──
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    model = build_dpf(cfg, use_proposer, device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    model.eval()

    if args.coverage and os.path.exists(args.coverage):
        cov = CoverageModel.load(args.coverage, device)
        print(f"Loaded coverage statistics: {args.coverage}")
    else:
        cov = CoverageModel.fit_from_split(model, args.split, cfg, device, seed=args.seed)
        if args.coverage:
            cov.save(args.coverage)
    if args.beta is not None:
        cov.set_beta(args.beta)
    print(f"Correction: alpha_hat = {cov.alpha:.4f}, beta = {cov.beta:.4f}")
    model.set_coverage(cov, enabled=False)

    # ── trajectory ──
    if args.trajectory:
        traj_path = Path(args.trajectory)
        print(f"Using trajectory: {traj_path}")
    else:
        candidates = manifest_paths(args.eval_split or args.split)
        if args.pick == "random":
            traj_path = random_trajectory(candidates, args.pick_seed)
        else:
            traj_path = choose_trajectory(candidates, cov, device)
    images_np, states_np, actions_np = load_trajectory(traj_path)
    gt_x = states_np[:, 0]
    gt_th = wrap_np(states_np[:, 2])
    T = len(images_np)
    images = torch.from_numpy(images_np).to(device)
    actions = torch.from_numpy(actions_np).to(device)
    with torch.no_grad():
        zx_gt = cov.state_ood(torch.from_numpy(gt_x).to(device),
                              torch.from_numpy(gt_th).to(device)).cpu().numpy().astype(float)
        zy_all = cov.image_ood(torch.cat([model.encoder(images[i:i + 256])
                                          for i in range(0, T, 256)])).cpu().numpy().astype(float)

    # ── shared initial particles ──
    with torch.no_grad():
        torch.manual_seed(args.seed)
        enc0 = model.encoder(images[0:1])
        if model.use_proposer:
            init = model.propose_particles(enc0, N)
        else:
            init = model.init_particles_reset(1, N, device)
    uniform = torch.full((1, N), 1.0 / N, device=device)
    st = {"orig": (init.clone(), uniform.clone()), "corr": (init.clone(), uniform.clone())}

    # ── figure ──
    fig, axs = plt.subplots(2, 4, figsize=(22, 10.5))
    ax_img, ax_x, ax_th, ax_cov = axs[0]
    ax_po, ax_pc, ax_ess, ax_err = axs[1]
    if args.live:
        plt.ion()
    im = ax_img.imshow(images_np[0, 0], cmap="gray", vmin=0, vmax=1)
    ax_img.axis("off")

    lines = {}
    for ax, ylim, ylabel, title in ((ax_x, (X_MIN, X_MAX), "Cart position x (m)", "Cart position estimate"),
                                    (ax_th, (-np.pi, np.pi), "Pole angle θ (rad)", "Pole angle estimate")):
        lines[ax] = (ax.plot([], [], "k", lw=1.6, label="Ground truth")[0],
                     ax.plot([], [], color="tab:red", lw=1.4, label="Original mean")[0],
                     ax.plot([], [], color="tab:blue", lw=1.4, label="Corrected mean")[0])
        ax.set_xlim(0, max(1, T - 1)); ax.set_ylim(*ylim)
        ax.set_xlabel("Timestep"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.2)

    zx_line, = ax_cov.plot([], [], color="tab:green", lw=1.6, drawstyle="steps-post",
                           label="z_x of ground-truth state")
    zy_line, = ax_cov.plot([], [], color="tab:purple", lw=1.6, drawstyle="steps-post",
                           label="z_y of image (offset +0.04)")
    wood_line, = ax_cov.plot([], [], color="tab:blue", lw=1.2, alpha=0.8,
                             label="corrected: weight on OOD-state particles")
    ax_cov.set_xlim(0, max(1, T - 1)); ax_cov.set_ylim(-0.05, 1.12)
    ax_cov.set_xlabel("Timestep"); ax_cov.set_ylabel("0 = ID, 1 = OOD  /  weight share")
    ax_cov.set_title("ID / OOD labels"); ax_cov.legend(fontsize=8, loc="center right"); ax_cov.grid(alpha=0.2)

    # ID region of the state space (the (1 - delta_x) HDR) behind the particle plots
    with torch.no_grad():
        gx_t = torch.linspace(X_MIN, X_MAX, 160, device=device)
        gth_t = torch.linspace(-np.pi, np.pi, 160, device=device)
        GX, GT = torch.meshgrid(gx_t, gth_t, indexing="ij")
        margin_map = (cov.state_logdensity(GX, GT) - cov.log_tau_x).cpu().numpy()   # (Gx, Gθ)
    gx, gth = gx_t.cpu().numpy(), gth_t.cpu().numpy()
    scat = {}
    for key, ax, title in (("orig", ax_po, "ORIGINAL: weighted particles"),
                           ("corr", ax_pc, "CORRECTED: weighted particles")):
        ax.contourf(gx, gth, margin_map.T, levels=[0.0, np.inf], colors=["tab:green"], alpha=0.12)
        ax.contour(gx, gth, margin_map.T, levels=[0.0], colors=["tab:green"], linewidths=1)
        sc = ax.scatter([], [], s=10, c=[], cmap="viridis", vmin=0, vmax=1, edgecolors="none")
        gt_pt, = ax.plot([gt_x[0]], [gt_th[0]], "k*", ms=14, mec="white", label="Ground truth")
        est_pt, = ax.plot([], [], "X", color="tab:red" if key == "orig" else "tab:blue",
                          ms=11, mec="white", label="Weighted mean")
        ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(-np.pi, np.pi)
        ax.set_xlabel("Particle x (m)"); ax.set_ylabel("Particle θ (rad)")
        ax.set_title(title + "\n(colour = weight / max weight; green = ID states)")
        ax.legend(fontsize=8, loc="upper left")
        scat[key] = (sc, gt_pt, est_pt)

    ess_o_line, = ax_ess.plot([], [], color="tab:red", lw=1.6, label="Original")
    ess_c_line, = ax_ess.plot([], [], color="tab:blue", lw=1.6, label="Corrected")
    ax_ess.set_xlim(0, max(1, T - 1)); ax_ess.set_ylim(0, N)
    ax_ess.set_xlabel("Timestep"); ax_ess.set_ylabel("ESS = 1 / sum(w^2)")
    ax_ess.set_title(f"Effective sample size (of {N})"); ax_ess.legend(fontsize=8); ax_ess.grid(alpha=0.2)

    err_o_line, = ax_err.plot([], [], color="tab:red", lw=1.6, label="Original")
    err_c_line, = ax_err.plot([], [], color="tab:blue", lw=1.6, label="Corrected")
    ax_err.set_xlim(0, max(1, T - 1))
    ax_err.set_xlabel("Timestep"); ax_err.set_ylabel("sqrt(dx² + dθ²)")
    ax_err.set_title("Pose error of weighted mean"); ax_err.legend(fontsize=8); ax_err.grid(alpha=0.2)

    status = fig.suptitle("Initializing…")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    # ── writer ──
    out = Path(args.output_video).expanduser()
    if out.suffix.lower() == ".gif":
        writer = PillowWriter(fps=max(args.fps, 0.1))
    elif writers.is_available("ffmpeg"):
        out = out.with_suffix(".mp4")
        writer = FFMpegWriter(fps=max(args.fps, 0.1), codec="h264", bitrate=4000)
    else:
        out = out.with_suffix(".gif")
        warnings.warn(f"FFmpeg unavailable; saving GIF instead: {out}")
        writer = PillowWriter(fps=max(args.fps, 0.1))
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving animation to: {out}")

    hist = {k: [] for k in ("ox", "oth", "cx", "cth", "wood", "ess_o", "ess_c", "err_o", "err_c")}
    with writer.saving(fig, str(out), dpi=100):
        for t in range(T):
            enc = model.encoder(images[t:t + 1]).detach()
            res = {}
            for key, corr in (("orig", False), ("corr", True)):
                p, w = st[key]
                p, w = filter_step(model, t, p, w, enc, actions, N, corr, args.seed)
                st[key] = (p, w)
                res[key] = summarize(p, w)

            for key, pfx in (("orig", "o"), ("corr", "c")):
                _, _, w, ex, eth = res[key]
                hist[f"{pfx}x"].append(ex); hist[f"{pfx}th"].append(eth)
                hist[f"ess_{pfx}"].append(1.0 / max(float((w ** 2).sum()), 1e-12))
                hist[f"err_{pfx}"].append(float(np.hypot(ex - gt_x[t], wrap_np(eth - gt_th[t]))))
            with torch.no_grad():
                pc = st["corr"][0]
                zx_p = cov.state_ood(pc[0, :, 0], pc[0, :, 2]).cpu().numpy()
            hist["wood"].append(float((res["corr"][2] * zx_p).sum()))

            im.set_data(images_np[t, 0])
            ax_img.set_title(f"observation t={t}/{T-1}\nGT x={gt_x[t]:+.3f} m  θ={gt_th[t]:+.3f} rad\n"
                             f"z_x={zx_gt[t]:.2f}   z_y={zy_all[t]:.2f}")
            xs = np.arange(t + 1)
            g, o, c = lines[ax_x]
            g.set_data(xs, gt_x[:t + 1]); o.set_data(xs, hist["ox"]); c.set_data(xs, hist["cx"])
            g, o, c = lines[ax_th]
            g.set_data(*with_wrap_breaks(xs, gt_th[:t + 1]))
            o.set_data(*with_wrap_breaks(xs, hist["oth"]))
            c.set_data(*with_wrap_breaks(xs, hist["cth"]))
            zx_line.set_data(xs, zx_gt[:t + 1]); zy_line.set_data(xs, zy_all[:t + 1] + 0.04)
            wood_line.set_data(xs, hist["wood"])

            for key in ("orig", "corr"):
                px, pth, w, ex, eth = res[key]
                sc, gt_pt, est_pt = scat[key]
                order = np.argsort(w)                       # heaviest particles drawn on top
                sc.set_offsets(np.column_stack([px[order], pth[order]]))
                sc.set_array(w[order] / max(float(w.max()), 1e-12))
                gt_pt.set_data([gt_x[t]], [gt_th[t]])
                est_pt.set_data([ex], [eth])

            ess_o_line.set_data(xs, hist["ess_o"]); ess_c_line.set_data(xs, hist["ess_c"])
            err_o_line.set_data(xs, hist["err_o"]); err_c_line.set_data(xs, hist["err_c"])
            ax_err.set_ylim(0, 1.1 * max(max(hist["err_o"]), max(hist["err_c"]), 0.05))

            status.set_text(
                f"t={t+1}/{T} | GT x={gt_x[t]:+.3f} m, θ={gt_th[t]:+.3f} rad | "
                f"z_x={zx_gt[t]:.2f}, z_y={zy_all[t]:.2f} | "
                f"orig err={hist['err_o'][-1]:.3f} | corrected err={hist['err_c'][-1]:.3f}")
            fig.canvas.draw()
            writer.grab_frame()
            if args.live:
                plt.pause(0.001)

    e_o, e_c = np.array(hist["err_o"]), np.array(hist["err_c"])
    print(f"Saved: {out.resolve()}")
    print(f"Mean pose error  original: {e_o.mean():.5f}   corrected: {e_c.mean():.5f}")
    if args.live:
        plt.ioff(); plt.show()


if __name__ == "__main__":
    main()
