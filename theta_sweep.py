"""
theta_sweep.py
==============
Diagnostic: does the trained likelihood network respond to pole angle?

Freezes one frame from a trajectory, fixes a particle's x at the true cart
position, sweeps theta across [-π, π], and plots likelihood vs theta.

  • Peak near true theta  → likelihood reads angle (problem is elsewhere)
  • Flat curve            → likelihood is blind to angle (image/encoder bottleneck)

Usage
-----
    python theta_sweep.py --checkpoint output/checkpoints/best_model_left.pt \
                          --data-dir trajectory_data_cartpole_left \
                          [--config config/config.yaml] [--frame 60] [--seed 0]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))

from models.encoder    import ObservationEncoder
from models.likelihood import LikelihoodEstimator


def load_encoder_likelihood(checkpoint, cfg, device):
    """Load just the encoder + likelihood from a full DPF checkpoint."""
    ckpt  = torch.load(checkpoint, map_location=device)
    saved = ckpt.get("config", cfg)
    m     = saved["model"]

    enc = ObservationEncoder(encoding_dim=m["encoding_dim"], dropout=0.0)
    lik = LikelihoodEstimator(encoding_dim=m["encoding_dim"],
                              min_obs_likelihood=m["min_obs_likelihood"])

    # the checkpoint stores the whole DPF state_dict; pull out the sub-module weights
    sd = ckpt["state_dict"]
    enc.load_state_dict({k[len("encoder."):]: v
                         for k, v in sd.items() if k.startswith("encoder.")})
    lik.load_state_dict({k[len("likelihood."):]: v
                         for k, v in sd.items() if k.startswith("likelihood.")})

    enc.to(device).eval()
    lik.to(device).eval()
    return enc, lik


@torch.no_grad()
def theta_sweep(enc, lik, frame, x_true, device, n=400):
    """
    frame  : (1, 84, 84) float32 tensor
    x_true : scalar cart position to hold fixed
    Returns (thetas, likelihoods) as numpy arrays.
    """
    thetas = torch.linspace(-np.pi, np.pi, n, device=device)      # (n,)

    encoding = enc(frame.unsqueeze(0).to(device))                 # (1, E)
    enc_rep  = encoding.expand(n, -1)                             # (n, E)

    x_col = torch.full((n,), float(x_true), device=device)        # (n,)
    obs   = torch.stack([x_col, torch.sin(thetas), torch.cos(thetas)], dim=-1)  # (n, 3)

    liks = lik(enc_rep, obs).squeeze(-1)                          # (n,)
    return thetas.cpu().numpy(), liks.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir",   default="trajectory_data_cartpole_left")
    ap.add_argument("--config",     default="config/config.yaml")
    ap.add_argument("--frame",      type=int, default=None,
                    help="Frame index within the trajectory (default: a mid-trajectory frame)")
    ap.add_argument("--seed",       type=int, default=0,
                    help="RNG seed for picking which trajectory")
    ap.add_argument("--device",     default=None)
    args = ap.parse_args()

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    enc, lik = load_encoder_likelihood(args.checkpoint, cfg, device)

    # pick a trajectory + frame
    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .npz files under '{args.data_dir}'.")
    rng  = np.random.default_rng(args.seed)
    path = str(rng.choice(files))
    d    = np.load(path)

    T      = d["states"].shape[0]
    frame_idx = args.frame if args.frame is not None else T // 2
    frame_idx = int(np.clip(frame_idx, 0, T - 1))

    frame  = torch.from_numpy(d["images"][frame_idx].astype(np.float32))   # (1, 84, 84)
    state  = d["states"][frame_idx].astype(np.float32)                      # (x, v, theta, w)
    x_true, theta_true = float(state[0]), float(np.arctan2(np.sin(state[2]), np.cos(state[2])))

    print(f"Trajectory : {path}")
    print(f"Frame      : {frame_idx}/{T}")
    print(f"true x     : {x_true:+.3f}")
    print(f"true theta : {theta_true:+.3f} rad")

    thetas, liks = theta_sweep(enc, lik, frame, x_true, device)

    # ── plot ────────────────────────────────────────────────────────────────
    fig, (ax_im, ax_curve) = plt.subplots(1, 2, figsize=(11, 4.5),
                                          gridspec_kw={"width_ratios": [1, 1.6]})

    ax_im.imshow(frame[0].numpy(), cmap="gray", vmin=0, vmax=1)
    ax_im.set_title(f"frame {frame_idx}  (true θ = {theta_true:+.2f})", fontsize=9)
    ax_im.axis("off")

    ax_curve.plot(thetas, liks, color="#2255dd", lw=1.6)
    ax_curve.axvline(theta_true, color="#dd2222", lw=1.5, ls="--", label="true θ")
    peak_theta = thetas[int(np.argmax(liks))]
    ax_curve.axvline(peak_theta, color="#19bb19", lw=1.2, ls=":", label=f"peak θ = {peak_theta:+.2f}")
    ax_curve.set_xlabel("particle θ (rad)")
    ax_curve.set_ylabel("likelihood output")
    ax_curve.set_title("likelihood vs pole angle  (x fixed at truth)", fontsize=9)
    ax_curve.set_xlim(-np.pi, np.pi)
    ax_curve.legend(fontsize=8)
    ax_curve.grid(alpha=0.3)

    # a quick numeric summary of how peaked the curve is
    contrast = (liks.max() - liks.min()) / (liks.max() + 1e-8)
    err      = float(np.arctan2(np.sin(peak_theta - theta_true),
                                np.cos(peak_theta - theta_true)))
    print(f"peak theta : {peak_theta:+.3f} rad  (err vs true = {err:+.3f})")
    print(f"curve range: min={liks.min():.4f}  max={liks.max():.4f}  "
          f"relative contrast={contrast:.3f}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()