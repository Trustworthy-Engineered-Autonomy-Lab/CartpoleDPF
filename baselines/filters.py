"""
filters.py
==========
Adapters that give the baselines the DifferentiableParticleFilter call signature

    filt(images (B,T,1,H,W), actions (B,T), num_particles)
        -> particle_list (B,T,N,4), weight_list (B,T,N), None, None

so evaluate.py, evaluate_plots.py and plot_error_vs_state.py run them through exactly
the same code (weighted particle mean, circular mean for theta) as the DPF.

  PFBaseline         perception point estimate + bootstrap particle filter (pf/pf.py)
  KalmanNetBaseline  Latent-KalmanNet (kalmannet/); one "particle" with weight 1

Both expose `use_correction` / `use_gating` attributes (always ignored) so the scripts
can toggle them on every filter uniformly.

Loaders:
  load_pf_baseline(perception_ckpt, noise_file=None, device)    noise file default:
        meas_noise<suffix>.json beside the perception checkpoint (pf/tune_noise.py)
  load_kalmannet_baseline(kalmannet_ckpt, device)
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch

from baselines.common import (load_perception, load_traj, load_yaml, pose_sq_errors,
                              resolve, weighted_pose, wrap_angle)


class _Adapter:
    use_correction = False
    use_gating = False
    kind = "baseline"

    def eval(self):
        return self

    def to(self, device):
        return self


class PFBaseline(_Adapter):
    kind = "pf"

    def __init__(self, perception, pf, num_particles: int, meta: Optional[dict] = None):
        self.perception, self.pf, self.num_particles = perception.eval(), pf, int(num_particles)
        self.meta = meta or {}

    @property
    def encoder(self):                      # lets coverage.encode_files etc. treat it like a DPF
        return self.perception.encoder

    @torch.no_grad()
    def __call__(self, images, actions, num_particles=None):
        y = self.perception.pose_sequence(images)                         # (B, T, 2)
        part, wts = self.pf.run(y, actions, int(num_particles or self.num_particles))
        return part, wts, None, None

    @torch.no_grad()
    def grid_likelihood(self, images, xs, thetas):
        """
        Measurement likelihood of each image on a set of K poses -> (B, K):
        N(x_hat; x_k, sigma_x) N(wrap(theta_hat - theta_k); 0, sigma_theta).
        """
        y = self.perception.pose(images)                                  # (B, 2)
        dx = (y[:, None, 0] - xs[None]) / self.pf.meas_std_x
        dt = wrap_angle(y[:, None, 1] - thetas[None]) / self.pf.meas_std_theta
        return torch.exp(-0.5 * (dx ** 2 + dt ** 2))


class KalmanNetBaseline(_Adapter):
    kind = "kalmannet"

    def __init__(self, model, meta: Optional[dict] = None):
        self.model = model.eval()
        self.meta = meta or {}

    @property
    def encoder(self):
        return self.model.encoder.encoder

    @torch.no_grad()
    def __call__(self, images, actions, num_particles=None):
        s_hat, _ = self.model(images, actions)                            # (B, T, 4)
        return s_hat.unsqueeze(2), torch.ones(s_hat.shape[:2] + (1,), device=s_hat.device), None, None


# ── loaders ────────────────────────────────────────────────────────────────

def load_pf_baseline(perception_ckpt: str, device, noise_file: Optional[str] = None,
                     num_particles: Optional[int] = None, init_mode: Optional[str] = None) -> PFBaseline:
    from baselines.pf.pf import build_pf
    from baselines.pf.tune_noise import default_noise_path
    ck = torch.load(resolve(perception_ckpt), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    noise_file = resolve(noise_file) if noise_file else default_noise_path(perception_ckpt)
    if not os.path.exists(noise_file):
        raise FileNotFoundError(f"{noise_file} not found: run baselines/pf/tune_noise.py "
                                f"--perception {perception_ckpt} first (or pass the noise file)")
    with open(noise_file) as fh:
        noise = json.load(fh)
    dpf_cfg = load_yaml(cfg.get("dpf_config", "config/config.yaml"))
    pf = build_pf(cfg, dpf_cfg, float(noise["meas_std_x"]), float(noise["meas_std_theta"]), init_mode)
    N = num_particles or int(cfg["filter"]["num_particles"])
    return PFBaseline(load_perception(perception_ckpt, device), pf, N,
                      meta=dict(perception=perception_ckpt, noise_file=noise_file,
                                meas_std_x=pf.meas_std_x, meas_std_theta=pf.meas_std_theta,
                                init_mode=pf.init_mode))


def load_kalmannet_baseline(ckpt: str, device) -> KalmanNetBaseline:
    from baselines.kalmannet.train import load_kalmannet
    return KalmanNetBaseline(load_kalmannet(ckpt, device), meta=dict(checkpoint=ckpt))


# ── whole-trajectory risk (used by the baselines' own evaluate scripts) ───

@torch.no_grad()
def trajectory_risk(filt, batches, N, device, repeats: int = 1, seed: int = 0):
    """Mean over all frames of (dx^2 + dtheta^2, dx^2, dtheta^2), as evaluate.py's risk()."""
    sx = st = 0.0
    n = 0
    for bi, files in enumerate(batches):
        data = [load_traj(f) for f in files]
        images = torch.from_numpy(np.stack([d[0] for d in data])).to(device)
        states = torch.from_numpy(np.stack([d[1] for d in data])).to(device)
        actions = torch.from_numpy(np.stack([d[2] for d in data])).to(device)
        for r in range(repeats):
            torch.manual_seed(seed + 1000 * r + bi)
            part, wts, _, _ = filt(images, actions, N)
            ex, et = pose_sq_errors(*weighted_pose(part, wts), states)
            sx += float(ex.sum()); st += float(et.sum()); n += ex.numel()
    return (sx + st) / n, sx / n, st / n
