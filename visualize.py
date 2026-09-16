"""
visualize.py
============
Live replay of a trained CartPole DPF on a stored *test-set* trajectory.

Trajectories are selected from the test split of a manifest produced by
make_split.py, so every trajectory shown is genuinely held out — the model
never trained on it.

Layout
──────
  ┌─────────────────┬──────────────────────────────┐
  │  Observation    │  x  (cart position) trace     │
  │  (camera frame) ├──────────────────────────────┤
  │                 │  θ  (pole angle) trace        │
  └─────────────────┴──────────────────────────────┘

  true = red solid, estimate = blue dashed.

Usage
-----
    python visualize.py --checkpoint output/checkpoints/best_model_left.pt \
                        --split splits/split_cartpole_left.json \
                        --config config/config.yaml \
                        [--num-particles 200] [--fps 10] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))

from models.encoder    import ObservationEncoder
from models.likelihood import LikelihoodEstimator
from models.proposer   import ParticleProposer
from dpf               import DifferentiableParticleFilter, BOUNDS

# Project root = directory that contains this file (mirrors dataset.py / make_split.py).
_PROJECT_ROOT = Path(__file__).resolve().parent


# ── circular mean helper (theta lives on [-π, π]) ──────────────────────────
def circular_mean(weights: torch.Tensor, angles: torch.Tensor) -> float:
    """Weighted circular mean of angles (1D tensors)."""
    s = (weights * torch.sin(angles)).sum()
    c = (weights * torch.cos(angles)).sum()
    return float(torch.atan2(s, c))


def wrap(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


# ── test-file discovery from the split manifest ────────────────────────────
def load_test_files(split_manifest: str) -> list[str]:
    """
    Read the split manifest and return absolute paths to the TEST trajectories.

    The manifest stores project-relative POSIX paths (written by make_split.py);
    they are reconstructed against _PROJECT_ROOT exactly as dataset.py does.
    """
    with open(split_manifest) as fh:
        manifest = json.load(fh)

    rel_paths = manifest.get("test_files", [])
    files = [str(_PROJECT_ROOT / p) for p in rel_paths]

    missing = [p for p in files if not os.path.exists(p)]
    if missing:
        print(f"[visualize] WARNING: {len(missing)} test file(s) from the "
              f"manifest not found on disk — skipping them.")
    files = [p for p in files if os.path.exists(p)]

    if not files:
        raise FileNotFoundError(
            f"No test trajectories found from manifest '{split_manifest}'. "
            "Check that the split's test_files exist on disk."
        )
    return files


# ── model loading ──────────────────────────────────────────────────────────
def load_dpf(checkpoint, cfg, device, no_proposer=False):
    ckpt  = torch.load(checkpoint, map_location=device)
    saved = ckpt.get("config", cfg)
    m, f  = saved["model"], saved["filter"]

    use_prop = m.get("use_proposer", True) and not no_proposer
    enc  = ObservationEncoder(encoding_dim=m["encoding_dim"], dropout=0.0)
    lik  = LikelihoodEstimator(encoding_dim=m["encoding_dim"],
                               min_obs_likelihood=m["min_obs_likelihood"])
    prop = ParticleProposer(encoding_dim=m["encoding_dim"], dropout=0.0) if use_prop else None

    dpf = DifferentiableParticleFilter(
        encoder             = enc,
        likelihood          = lik,
        proposer            = prop,
        use_proposer        = use_prop,
        propose_ratio       = float(m.get("propose_ratio", 0.1)),
        process_noise_x     = float(f["process_noise_x"]),
        process_noise_v     = float(f["process_noise_v"]),
        process_noise_theta = float(f["process_noise_theta"]),
        process_noise_w     = float(f["process_noise_w"]),
    )
    dpf.load_state_dict(ckpt["state_dict"], strict=not no_proposer)
    dpf.to(device).eval()
    return dpf


# ── single filter step (inference) ─────────────────────────────────────────
@torch.no_grad()
def filter_step(dpf, obs_t, action_t, particles, weights, N, device):
    """
    obs_t : (1, 84, 84) single frame.  Returns updated particles/weights,
    the posterior weights, and (x_est, theta_est).
    """
    obs_in = obs_t.unsqueeze(0).to(device)                 # (1, 1, 84, 84)
    enc    = dpf.encoder(obs_in)                            # (1, E)

    # measurement update
    liks        = dpf.compute_likelihoods(enc, particles)  # (1, N)
    weights_cur = weights * liks
    weights_cur = weights_cur / (weights_cur.sum(dim=-1, keepdim=True) + 1e-8)

    # state estimate: linear mean for x, circular mean for theta
    x_est     = float((weights_cur[0] * particles[0, :, 0]).sum())
    theta_est = circular_mean(weights_cur[0], particles[0, :, 2])

    # resample (gradient irrelevant at inference)
    particles_r = DifferentiableParticleFilter.resample(
        particles.detach(), weights_cur.detach()
    )

    # predict
    act = action_t.to(device).reshape(1)
    if dpf.use_proposer:
        n_prop = max(0, min(N, int(round(dpf.propose_ratio * N))))
        n_std  = N - n_prop
        if n_std > 0:
            std_p  = dpf.motion_update(particles_r[:, :n_std], act)
            prop_p = dpf.propose_particles(enc, n_prop)
            particles_next = torch.cat([std_p, prop_p], dim=1)
        else:
            particles_next = dpf.propose_particles(enc, N)
    else:
        particles_next = dpf.motion_update(particles_r, act)

    weights_next = torch.full((1, N), 1.0 / N, device=device)
    return particles_next, weights_next, weights_cur, x_est, theta_est


# ── main visualization ─────────────────────────────────────────────────────
def visualize(args):
    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    dpf = load_dpf(args.checkpoint, cfg, device, no_proposer=args.no_proposer)
    N   = args.num_particles

    # ── test-set trajectories only ──────────────────────────────────────────
    files = load_test_files(args.split)
    print(f"Visualizing from test set: {len(files)} trajectory file(s)")

    rng   = np.random.default_rng(args.seed)
    n     = min(args.num_trajectories, len(files))
    paths = list(rng.choice(files, size=n, replace=False))

    x_lo, x_hi = BOUNDS["x"]

    for path in paths:
        print(f"Trajectory : {path}")
        d       = np.load(path)
        images  = torch.from_numpy(d["images"].astype(np.float32))    # (T, 1, 84, 84)
        actions = torch.from_numpy(d["actions"].astype(np.float32))   # (T,)
        states  = d["states"].astype(np.float32)                       # (T, 4)
        T       = states.shape[0]
        print(f"Length     : {T} steps")

        # ── figure ──────────────────────────────────────────────────────────
        plt.ion()
        fig = plt.figure(figsize=(12, 6))
        fig.suptitle("CartPole DPF — state estimate vs truth (test set)", fontweight="bold")
        gs  = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1, 1.6],
                                hspace=0.35, wspace=0.25,
                                left=0.06, right=0.97, bottom=0.10, top=0.90)
        ax_obs = fig.add_subplot(gs[:, 0])   # image spans both rows
        ax_x   = fig.add_subplot(gs[0, 1])
        ax_th  = fig.add_subplot(gs[1, 1])

        # running history
        steps, true_x, est_x, true_th, est_th = [], [], [], [], []

        # ── init particles ──────────────────────────────────────────────────
        with torch.no_grad():
            if dpf.use_proposer:
                enc0      = dpf.encoder(images[0:1].to(device))
                particles = dpf.propose_particles(enc0, N)
            else:
                particles = DifferentiableParticleFilter.init_particles_reset(1, N, device)
            weights = torch.full((1, N), 1.0 / N, device=device)

        delay = 1.0 / max(args.fps, 0.1)

        for t in range(T):
            t_wall = time.time()
            act_t  = actions[t] if t < T - 1 else torch.tensor(0.0)

            particles, weights, w_cur, x_hat, th_hat = filter_step(
                dpf, images[t], act_t, particles, weights, N, device
            )

            steps.append(t)
            true_x.append(float(states[t, 0]));  est_x.append(x_hat)
            true_th.append(wrap(float(states[t, 2])));  est_th.append(th_hat)

            x_err  = abs(x_hat - float(states[t, 0]))
            th_err = abs(wrap(th_hat - float(states[t, 2])))

            # ── observation ─────────────────────────────────────────────────
            ax_obs.clear()
            ax_obs.imshow(images[t, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            ax_obs.set_title(f"t = {t:>3d}", fontsize=9)
            ax_obs.axis("off")

            # ── x trace ─────────────────────────────────────────────────────
            ax_x.clear()
            ax_x.plot(steps, true_x, color="#dd2222", lw=1.4, label="true x")
            ax_x.plot(steps, est_x,  color="#2255dd", lw=1.4, ls="--", label="est x")
            ax_x.set_xlim(0, T); ax_x.set_ylim(x_lo - 0.1, x_hi + 0.1)
            ax_x.set_ylabel("cart x (m)", fontsize=8)
            ax_x.set_title(f"cart position   (err={x_err:.3f} m)", fontsize=9)
            ax_x.legend(fontsize=7, loc="upper left", framealpha=0.6)
            ax_x.tick_params(labelsize=7)

            # ── theta trace ─────────────────────────────────────────────────
            ax_th.clear()
            ax_th.axhline( 0.0, color="#22aa22", lw=0.7, ls=":", alpha=0.7, label="upright")
            ax_th.plot(steps, true_th, color="#dd2222", lw=1.4, label="true θ")
            ax_th.plot(steps, est_th,  color="#2255dd", lw=1.4, ls="--", label="est θ")
            ax_th.set_xlim(0, T); ax_th.set_ylim(-np.pi - 0.2, np.pi + 0.2)
            ax_th.set_xlabel("timestep", fontsize=8)
            ax_th.set_ylabel("pole θ (rad)", fontsize=8)
            ax_th.set_title(f"pole angle   (err={th_err:.3f} rad)", fontsize=9)
            ax_th.legend(fontsize=7, loc="upper left", framealpha=0.6, ncol=3)
            ax_th.tick_params(labelsize=7)

            plt.pause(0.001)
            remaining = delay - (time.time() - t_wall)
            if remaining > 0:
                time.sleep(remaining)

        # ── summary ─────────────────────────────────────────────────────────
        x_rmse  = float(np.sqrt(np.mean((np.array(true_x)  - np.array(est_x))  ** 2)))
        dth     = np.arctan2(np.sin(np.array(true_th) - np.array(est_th)),
                             np.cos(np.array(true_th) - np.array(est_th)))
        th_rmse = float(np.sqrt(np.mean(dth ** 2)))
        print(f"  x RMSE = {x_rmse:.4f} m   θ RMSE = {th_rmse:.4f} rad")

        plt.ioff()
        plt.show()
        plt.close(fig)


# ── CLI ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Live DPF visualization on a held-out (test-set) CartPole trajectory"
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", required=True,
                   help="Path to the split manifest JSON produced by make_split.py; "
                        "trajectories are drawn from its test_files only.")
    p.add_argument("--config",     default="config/config.yaml")
    p.add_argument("--num-particles",     type=int,   default=200)
    p.add_argument("--fps",               type=float, default=10.0)
    p.add_argument("--device",     default=None)
    p.add_argument("--seed",              type=int,   default=0)
    p.add_argument("--num-trajectories",  type=int,   default=1)
    p.add_argument("--no-proposer", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    visualize(parse_args())