"""
ParticleFilter  (CartPole, conventional baseline)
================================================
Plain bootstrap particle filter on CartPole with a Gaussian measurement model on the
point estimate (x_hat, theta_hat) of the perception model (baselines/common.py):

    p(y_t | s_t) = N(x_hat_t ; x_t, sigma_x^2) * N(wrap(theta_hat_t - theta_t) ; 0, sigma_theta^2)

(velocities v, w are not observed).  No proposer, no learned likelihood, no OOD
handling -- the only learned component is the perception model; (sigma_x, sigma_theta)
are tuned afterwards (tune_noise.py).

Loop (same conventions as dpf.py: a_{t-1} moves the state from t-1 to t)
  t = 0 : particles from the initial distribution (init_mode)
  every t : weights <- normalise(weights * p(y_t | s_i))       (log domain)
            record (particles, weights)
  t < T-1 : systematic resampling -> motion update with action[t] (+ process noise)

init_mode
  "observation" (default) pose ~ N((x_hat_0, theta_hat_0), (sigma_x, sigma_theta)),
                v ~ U(BOUNDS v), w ~ U(BOUNDS w); the t = 0 weights are uniform
                (the particles are already drawn from the measurement model)
  "uniform"     every component ~ U(BOUNDS)
  "reset"       DifferentiableParticleFilter.init_particles_reset (the env's reset
                distribution: hanging pole at rest) -- only valid for windows starting at t = 0

Motion model: identical to DifferentiableParticleFilter.motion_update (deterministic
Euler step, Gaussian process noise on all four components, clamp / wrap).

run(y, actions, N) -> particle_list (B,T,N,4), weight_list (B,T,N) -- the DPF layout,
so losses.mle_loss and the evaluation scripts apply unchanged.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from baselines.common import (V_MAX, V_MIN, W_MAX, W_MIN, X_MAX, X_MIN, clamp_state,
                              cartpole_step_raw, wrap_angle)

INIT_MODES = ("observation", "uniform", "reset")


class ParticleFilter:

    def __init__(self, meas_std_x: float, meas_std_theta: float,
                 process_noise_x: float = 0.05, process_noise_v: float = 0.05,
                 process_noise_theta: float = 0.05, process_noise_w: float = 0.05,
                 init_mode: str = "observation") -> None:
        if meas_std_x <= 0 or meas_std_theta <= 0:
            raise ValueError("measurement stds must be positive")
        if init_mode not in INIT_MODES:
            raise ValueError(f"init_mode must be one of {INIT_MODES}")
        self.meas_std_x = float(meas_std_x)
        self.meas_std_theta = float(meas_std_theta)
        self.noise = torch.tensor([process_noise_x, process_noise_v,
                                   process_noise_theta, process_noise_w])
        self.init_mode = init_mode

    # ── model ──────────────────────────────────────────────────────────────
    def init_particles(self, y0: torch.Tensor, N: int) -> torch.Tensor:
        """y0: (B, 2) first point estimate -> (B, N, 4)."""
        B, device = y0.shape[0], y0.device
        u = lambda lo, hi: torch.rand(B, N, device=device) * (hi - lo) + lo   # noqa: E731
        if self.init_mode == "reset":
            from dpf import DifferentiableParticleFilter
            return DifferentiableParticleFilter.init_particles_reset(B, N, device)
        if self.init_mode == "uniform":
            return torch.stack([u(X_MIN, X_MAX), u(V_MIN, V_MAX),
                                u(-math.pi, math.pi), u(W_MIN, W_MAX)], -1)
        x = (y0[:, None, 0] + self.meas_std_x * torch.randn(B, N, device=device)).clamp(X_MIN, X_MAX)
        th = wrap_angle(y0[:, None, 1] + self.meas_std_theta * torch.randn(B, N, device=device))
        return torch.stack([x, u(V_MIN, V_MAX), th, u(W_MIN, W_MAX)], -1)

    def motion_update(self, particles: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """particles (B, N, 4), action (B,).  Same as dpf.motion_update."""
        new = cartpole_step_raw(particles, action[:, None])
        new = new + torch.randn_like(new) * self.noise.to(new)
        return clamp_state(new)

    def log_likelihood(self, y: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        """y (B, 2) [x_hat, theta_hat], particles (B, N, 4) -> (B, N)."""
        sx, st = self.meas_std_x, self.meas_std_theta
        dx = (y[:, None, 0] - particles[..., 0]) / sx
        dt = wrap_angle(y[:, None, 1] - particles[..., 2]) / st
        return -0.5 * (dx ** 2 + dt ** 2) - math.log(sx * st) - math.log(2 * math.pi)

    @staticmethod
    def resample(particles: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Systematic resampling.  particles (B,N,D), weights (B,N) normalised."""
        B, N, D = particles.shape
        step = 1.0 / N
        markers = torch.rand(B, 1, device=particles.device) * step \
            + step * torch.arange(N, device=particles.device).unsqueeze(0)
        idx = torch.searchsorted(torch.cumsum(weights, 1).contiguous(),
                                 markers.contiguous()).clamp(0, N - 1)
        return torch.gather(particles, 1, idx.unsqueeze(-1).expand(-1, -1, D))

    # ── filter ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def run(self, y_seq: torch.Tensor, action_seq: torch.Tensor, num_particles: int,
            init_particles: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        y_seq      : (B, T, 2)  point estimates [x_hat, theta_hat]
        action_seq : (B, T)
        returns particle_list (B, T, N, 4), weight_list (B, T, N)
        """
        B, T, _ = y_seq.shape
        if init_particles is not None:
            particles, skip_first = init_particles, False
        else:
            particles = self.init_particles(y_seq[:, 0], num_particles)
            skip_first = self.init_mode == "observation"
        parts, wts = [], []
        for t in range(T):
            if t == 0 and skip_first:
                w = torch.full(particles.shape[:2], 1.0 / num_particles, device=particles.device)
            else:
                w = torch.softmax(self.log_likelihood(y_seq[:, t], particles), dim=1)
            parts.append(particles); wts.append(w)
            if t == T - 1:
                break
            particles = self.motion_update(self.resample(particles, w), action_seq[:, t])
        return torch.stack(parts, dim=1), torch.stack(wts, dim=1)


def build_pf(pf_cfg: dict, dpf_cfg: dict, meas_std_x: float, meas_std_theta: float,
             init_mode: Optional[str] = None) -> ParticleFilter:
    """Process noise from the DPF config (config/config.yaml) unless pf_cfg overrides it."""
    f = dict(dpf_cfg["filter"])
    f.update({k: v for k, v in (pf_cfg.get("filter") or {}).items()
              if k.startswith("process_noise") and v is not None})
    return ParticleFilter(meas_std_x, meas_std_theta,
                          float(f["process_noise_x"]), float(f["process_noise_v"]),
                          float(f["process_noise_theta"]), float(f["process_noise_w"]),
                          init_mode or (pf_cfg.get("filter") or {}).get("init_mode", "observation"))
