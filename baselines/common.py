"""
common.py  (shared by baselines/pf and baselines/kalmannet)
==========================================================
Pieces both CartPole baselines use:

  * PerceptionNet -- the conventional POINT-ESTIMATE perception model.  It is the
    DPF observation encoder (models/encoder.py: same strided ConvNet + FC layer,
    same encoding_dim) followed by an additional head that reduces the encoding
    to a point estimate of the pose:

        image (1, 84, 84) --ObservationEncoder--> e (encoding_dim)
                          --point head--------->  [x / X_HALF, sin theta, cos theta]

    The angle is regressed as (sin, cos) so the target is continuous across
    theta = +-pi; theta_hat = atan2(sin, cos).  The particle filter (pf/) operates
    on this point estimate.  (Latent-KalmanNet (kalmannet/) has its own encoder of the
    same architecture, trained end-to-end through the filter.)

  * cartpole_step -- the noise-free CartPole motion model, identical to
    DifferentiableParticleFilter.motion_update (dpf.py) without the process
    noise: Euler step, then x, v, w clamped to dpf.BOUNDS and theta wrapped.

  * trajectory helpers (whole-trajectory loading, grouping by length) shared by
    the baseline evaluate / tune scripts.

The project root (the directory holding dpf.py) must be importable; every
baseline script inserts it into sys.path.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dpf import (BOUNDS, FORCE_MAG, GRAVITY, HALF_LENGTH, MASS_POLE,  # noqa: E402
                 TAU, TOTAL_MASS)
from models.encoder import ObservationEncoder                          # noqa: E402

X_MIN, X_MAX = (float(b) for b in BOUNDS["x"])
V_MIN, V_MAX = (float(b) for b in BOUNDS["v"])
W_MIN, W_MAX = (float(b) for b in BOUNDS["w"])
X_HALF = max(abs(X_MIN), abs(X_MAX))          # 2.4: normalised x = x / X_HALF


# ── small helpers ──────────────────────────────────────────────────────────

def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def resolve(path: str) -> str:
    """Absolute path; relative paths are taken relative to the project root."""
    p = Path(path)
    return str(p if p.is_absolute() else PROJECT_ROOT / p)


def load_yaml(path: str) -> dict:
    with open(resolve(path)) as fh:
        return yaml.safe_load(fh)


def ckpt_name(base: str, run_id: Optional[str]) -> str:
    if run_id is None:
        return base
    stem, ext = os.path.splitext(base)
    return f"{stem}_{run_id}{ext}"


def subset_loader(loader, fraction: float, max_samples: Optional[int], seed: int):
    """Random subset of a DataLoader's dataset (--train-fraction / --max-train-samples)."""
    if fraction >= 1.0 and max_samples is None:
        return loader
    if not 0.0 < fraction <= 1.0:
        raise ValueError("--train-fraction must be in (0, 1]")
    ds = loader.dataset
    n_keep = int(round(len(ds) * fraction))
    if max_samples is not None:
        n_keep = min(n_keep, max_samples)
    n_keep = max(1, min(n_keep, len(ds)))
    idx = np.random.RandomState(seed).permutation(len(ds))[:n_keep].tolist()
    print(f"  → Limiting training data: {n_keep}/{len(ds)} sequences")
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, idx), batch_size=loader.batch_size, shuffle=True,
        num_workers=loader.num_workers, drop_last=loader.drop_last, pin_memory=loader.pin_memory)


# ── motion model (same as dpf.motion_update, without noise) ────────────────

def cartpole_step_raw(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """
    Euler step of the CartPole dynamics, BEFORE clamping / wrapping.
    state (..., 4) = [x, v, theta, w];  action broadcastable to state[..., 0]
    (1 -> +FORCE_MAG, anything else -> -FORCE_MAG, as in dpf.py).
    """
    x, v, theta, w = state.unbind(-1)
    force = torch.where(action == 1, FORCE_MAG, -FORCE_MAG).to(state)
    sin_t, cos_t = torch.sin(theta), torch.cos(theta)
    temp = (force + MASS_POLE * HALF_LENGTH * w ** 2 * sin_t) / TOTAL_MASS
    thetaacc = (GRAVITY * sin_t - cos_t * temp) / (
        HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * cos_t ** 2 / TOTAL_MASS))
    xacc = temp - MASS_POLE * HALF_LENGTH * thetaacc * cos_t / TOTAL_MASS
    return torch.stack([x + TAU * v, v + TAU * xacc, theta + TAU * w, w + TAU * thetaacc], -1)


def clamp_state(state: torch.Tensor) -> torch.Tensor:
    """x, v, w clamped to dpf.BOUNDS, theta wrapped to [-pi, pi]."""
    x, v, theta, w = state.unbind(-1)
    return torch.stack([x.clamp(X_MIN, X_MAX), v.clamp(V_MIN, V_MAX),
                        wrap_angle(theta), w.clamp(W_MIN, W_MAX)], -1)


def cartpole_step(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Noise-free one-step prediction (physical units)."""
    return clamp_state(cartpole_step_raw(state, action))


# ── point-estimate perception model ────────────────────────────────────────

class PerceptionNet(nn.Module):
    """
    ObservationEncoder (the DPF encoder architecture) + point head.

    forward(x (B, 1, H, W))  -> raw head output (B, 3): [x / X_HALF, s, c]
    observation(x)           -> (B, 3) [x / X_HALF, sin th, cos th] with (s, c) projected
                                onto the unit circle (the latent pseudo-observation of
                                Latent-KalmanNet)
    pose(x)                  -> (B, 2) [x_hat (m), theta_hat (rad)]
    """

    def __init__(self, encoding_dim: int = 128, dropout: float = 0.1, head_hidden: int = 64):
        super().__init__()
        self.encoder = ObservationEncoder(encoding_dim=encoding_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(encoding_dim, head_hidden), nn.ReLU(inplace=True),
            nn.Linear(head_hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))

    @staticmethod
    def raw_to_observation(raw: torch.Tensor) -> torch.Tensor:
        sc = raw[..., 1:3]
        sc = sc / sc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.cat([raw[..., 0:1], sc], -1)

    @staticmethod
    def observation_to_pose(obs: torch.Tensor) -> torch.Tensor:
        return torch.stack([obs[..., 0] * X_HALF, torch.atan2(obs[..., 1], obs[..., 2])], -1)

    def observation(self, x: torch.Tensor) -> torch.Tensor:
        return self.raw_to_observation(self.forward(x))

    def pose(self, x: torch.Tensor) -> torch.Tensor:
        return self.observation_to_pose(self.observation(x))

    def observation_sequence(self, obs_seq: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """(B, T, 1, H, W) -> (B, T, 3), encoded in chunks of frames."""
        B, T = obs_seq.shape[:2]
        flat = obs_seq.reshape(B * T, *obs_seq.shape[2:])
        out = torch.cat([self.observation(flat[i:i + chunk]) for i in range(0, B * T, chunk)])
        return out.reshape(B, T, 3)

    def pose_sequence(self, obs_seq: torch.Tensor) -> torch.Tensor:
        """(B, T, 1, H, W) -> (B, T, 2) [x_hat, theta_hat]."""
        return self.observation_to_pose(self.observation_sequence(obs_seq))


def pose_targets(states: torch.Tensor) -> torch.Tensor:
    """states (..., 4) -> regression target (..., 3) [x / X_HALF, sin th, cos th]."""
    th = states[..., 2]
    return torch.stack([states[..., 0] / X_HALF, torch.sin(th), torch.cos(th)], -1)


def build_perception(model_cfg: dict) -> PerceptionNet:
    return PerceptionNet(encoding_dim=int(model_cfg.get("encoding_dim", 128)),
                         dropout=float(model_cfg.get("dropout", 0.1)),
                         head_hidden=int(model_cfg.get("head_hidden", 64)))


def load_perception(path: str, device) -> PerceptionNet:
    ck = torch.load(resolve(path), map_location=device, weights_only=False)
    m = build_perception(ck["config"]["model"]).to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


# ── whole-trajectory data (evaluation / tuning) ────────────────────────────

def load_traj(path: str):
    with np.load(path) as d:
        images = np.asarray(d["images"], dtype=np.float32)
        states = np.asarray(d["states"], dtype=np.float32)
        actions = np.asarray(d["actions"], dtype=np.float32).reshape(-1)
    if images.ndim == 3:
        images = images[:, None]
    T = min(len(images), len(states), len(actions))
    return images[:T], states[:T], actions[:T]


def length_batches(files, batch_size: int):
    """Group trajectories of equal length (filters need a common T)."""
    by_len = {}
    for f in files:
        with np.load(f) as d:
            by_len.setdefault(int(d["states"].shape[0]), []).append(f)
    for T, fs in sorted(by_len.items()):
        for i in range(0, len(fs), batch_size):
            yield fs[i:i + batch_size]


def manifest_files(split_manifest: str, which=("test_files",), max_files=None, seed: int = 0):
    from coverage import manifest_files as _mf               # project root
    return _mf(resolve(split_manifest), which, max_files, seed)


@torch.no_grad()
def collect_observations(perception: PerceptionNet, files, device, batch_size: int = 16):
    """
    Perception outputs on whole trajectories, computed ONCE.
    Returns a list of (y_pose (B, T, 2), actions (B, T), states (B, T, 4)) on `device`,
    one entry per equal-length batch.
    """
    perception.eval()
    out = []
    for fs in length_batches(files, batch_size):
        data = [load_traj(f) for f in fs]
        images = torch.from_numpy(np.stack([d[0] for d in data])).to(device)
        y = perception.pose_sequence(images)
        out.append((y, torch.from_numpy(np.stack([d[2] for d in data])).to(device),
                    torch.from_numpy(np.stack([d[1] for d in data])).to(device)))
        del images
    return out


def pose_sq_errors(est_x: torch.Tensor, est_theta: torch.Tensor, states: torch.Tensor):
    """Per-frame squared errors (dx^2, dtheta^2 wrapped), as in evaluate.py."""
    dx = est_x - states[..., 0]
    dt = wrap_angle(est_theta - states[..., 2])
    return dx ** 2, dt ** 2


def weighted_pose(part: torch.Tensor, wts: torch.Tensor):
    """Weighted particle mean pose: x (linear mean), theta (circular mean).  (B,T,N,4),(B,T,N)."""
    w = wts.unsqueeze(-1)
    est_x = (w * part[..., 0:1]).sum(-2)[..., 0]
    est_t = torch.atan2((w * torch.sin(part[..., 2:3])).sum(-2),
                        (w * torch.cos(part[..., 2:3])).sum(-2))[..., 0]
    return est_x, est_t
