"""
dynamics.py  (Latent-KalmanNet, CartPole)
=========================================
Known state-evolution function f(.) and observation function h(.) of Latent-KalmanNet,
plus the state normalisation used inside the filter.

f is the SAME deterministic motion model as DifferentiableParticleFilter.motion_update
(dpf.py) *without* the process-noise term (baselines/common.cartpole_step): KalmanNet does
not sample noise, it learns the Kalman gain that implicitly accounts for it.

Observation function (known, as h(x) = position in the MountainCar version):
    h(s_n) = [x_n, sin(pi theta_n), cos(pi theta_n)]          (n = 3)
the pose an image shows, with the angle as (sin, cos) so the innovation y - h(s) is
continuous across theta = +-pi.  Velocities are not observable from one image.

Normalised coordinates
----------------------
The filter state s = [x, v, theta, w] is kept in normalised coordinates
    s_n = [x / 2.4, v / 4, theta / pi, w / 10]          (dpf.BOUNDS half-widths)
so all components are O(1) and the learned gain rows have comparable scales.
theta_n lives on the circle [-1, 1): differences of theta_n are wrapped (state_diff).
"""

from __future__ import annotations

import math

import torch

from baselines.common import W_MAX, V_MAX, X_HALF, cartpole_step

STATE_DIM, OBS_DIM = 4, 3
_HALF = (X_HALF, V_MAX, math.pi, W_MAX)


def _half(x: torch.Tensor) -> torch.Tensor:
    return x.new_tensor(_HALF)


def wrap_unit(a: torch.Tensor) -> torch.Tensor:
    """Wrap a normalised angle (theta / pi) to [-1, 1]."""
    return torch.atan2(torch.sin(math.pi * a), torch.cos(math.pi * a)) / math.pi


def normalize(s: torch.Tensor) -> torch.Tensor:
    """physical (..., 4) -> normalised (..., 4)."""
    return s / _half(s)


def denormalize(s_n: torch.Tensor) -> torch.Tensor:
    """normalised (..., 4) -> physical (..., 4)."""
    return s_n * _half(s_n)


def state_diff(a_n: torch.Tensor, b_n: torch.Tensor) -> torch.Tensor:
    """a_n - b_n in normalised coordinates with the angle component wrapped."""
    d = a_n - b_n
    return torch.cat([d[..., 0:2], wrap_unit(d[..., 2:3]), d[..., 3:4]], -1)


def wrap_state(s_n: torch.Tensor) -> torch.Tensor:
    return torch.cat([s_n[..., 0:2], wrap_unit(s_n[..., 2:3]), s_n[..., 3:4]], -1)


def project_state(s_n: torch.Tensor) -> torch.Tensor:
    """Project a normalised state onto the state space: x, v, w clamped to dpf.BOUNDS
    (|.| <= 1 normalised), theta wrapped.  The true state always lies in this set, so the
    projection never moves an estimate away from it (constrained Kalman filtering)."""
    return torch.cat([s_n[..., 0:2].clamp(-1.0, 1.0), wrap_unit(s_n[..., 2:3]),
                      s_n[..., 3:4].clamp(-1.0, 1.0)], -1)


def f_normalized(s_n: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """State-evolution function on normalised states.  s_n (B, 4), action (B,)."""
    return normalize(cartpole_step(denormalize(s_n), action))


def h_normalized(s_n: torch.Tensor) -> torch.Tensor:
    """Observation function h(.): (..., 4) normalised state -> (..., 3) [x_n, sin theta, cos theta]."""
    th = math.pi * s_n[..., 2]
    return torch.stack([s_n[..., 0], torch.sin(th), torch.cos(th)], -1)


class _SafeAtan2(torch.autograd.Function):
    """atan2(s, c) whose gradient (c, -s) / r^2 uses max(r^2, eps): the plain atan2 gradient
    is unbounded when the (untrained) encoder outputs (sin, cos) near the origin."""
    EPS = 1e-2

    @staticmethod
    def forward(ctx, s, c):
        ctx.save_for_backward(s, c)
        return torch.atan2(s, c)

    @staticmethod
    def backward(ctx, g):
        s, c = ctx.saved_tensors
        r2 = (s * s + c * c).clamp_min(_SafeAtan2.EPS)
        return g * c / r2, -g * s / r2


def safe_atan2(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return _SafeAtan2.apply(s, c)


def initial_state(y0: torch.Tensor) -> torch.Tensor:
    """x_{0|0} from the first latent observation: pose from y0, velocities 0.  (B, 3) -> (B, 4)."""
    z = torch.zeros_like(y0[..., 0])
    return torch.stack([y0[..., 0], z, safe_atan2(y0[..., 1], y0[..., 2]) / math.pi, z], -1)
