"""
DifferentiableParticleFilter
=============================
Wraps the encoder, likelihood estimator, and optional proposer into a full
sequential particle filter.

Filter loop (per timestep t)
-----------------------------
  t == 0
      particles ← proposer(enc[0])   if use_proposer
              or  uniform sample      otherwise
      weights   ← uniform

  t > 0
      particles_r ← systematic_resample(particles, weights)   [gradient stopped]
      standard    ← motion_update(particles_r[:n_std], action[t-1])
      proposed    ← proposer(enc[t], n_prop)                  if use_proposer
      particles    cat([standard, proposed])
      weights     ← uniform

  (all t)
      likelihoods  ← likelihood(enc[t], particles[:,:,0])     [pos only]
      weights      ← normalise(weights * likelihoods)
      record (particles, weights)

Gradient flow
-------------
  • Encoder  : gradients arrive from likelihood computation at every step.
  • Likelihood estimator : same.
  • Proposer : gradients arrive from both likelihood weights (indirect) and
               squared distances in the MLE loss (direct, via particle positions).
  • Resampled/motion-updated particles : gradient is STOPPED (non-differentiable
               resampling step); their positions do not back-prop.

"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

import numpy as np
import math

from models.encoder import ObservationEncoder
from models.likelihood import LikelihoodEstimator
from models.proposer import ParticleProposer

# ── MountainCarContinuous-v0 physical constants ────────────────────────────
GRAVITY     = 9.8
MASS_CART   = 1.0
MASS_POLE   = 0.1
TOTAL_MASS  = MASS_CART + MASS_POLE 
HALF_LENGTH = 0.5
FORCE_MAG   = 10.0
TAU         = 0.02

BOUNDS = {
    "x" : [-2.4, 2.4],
    "theta": [-torch.pi, torch.pi],
    "v" : [-4, 4],
    "w": [-10, 10] # check against dataset since there's no theoretical limit
}


class DifferentiableParticleFilter(nn.Module):
    def __init__(
        self,
        encoder:           ObservationEncoder,
        decoder:           ObservationDecoder,
        likelihood:        LikelihoodEstimator,
        proposer:          Optional[ParticleProposer],
        use_proposer:      bool,
        propose_ratio:     float,
        process_noise_x:   float,
        process_noise_v:   float,
        process_noise_theta: float,
        process_noise_w:   float,
    ) -> None:
        super().__init__()

        self.encoder   = encoder
        self.likelihood = likelihood
        self.proposer  = proposer
        self.decoder   = decoder

        self.use_proposer      = use_proposer and (proposer is not None)
        self.propose_ratio     = float(propose_ratio)
        self.process_noise_x = float(process_noise_x)
        self.process_noise_v = float(process_noise_v)
        self.process_noise_theta = float(process_noise_theta)
        self.process_noise_w   = float(process_noise_w)




    # ── public helpers ─────────────────────────────────────────────────────

    @staticmethod
    def init_particles_reset(
        B: int, N: int, device: torch.device
    ) -> torch.Tensor:
        """Return (B, N, 4) particles sampled uniformly from the Cartpole state space."""

        x = torch.rand(B, N, 1, device=device).to(dtype=torch.float32) * 0.05
        theta_raw = torch.rand(B, N, 1, device=device).to(dtype=torch.float32) * 0.05 + torch.pi
        sintheta = torch.sin(theta_raw)
        costheta = torch.cos(theta_raw)
        theta = torch.atan2(sintheta, costheta)
        v = torch.zeros(B, N, 1, device=device).to(dtype=torch.float32)
        w = torch.zeros(B, N, 1, device=device).to(dtype=torch.float32)
        particles = torch.cat([x, v, theta, w], dim=-1)
        return particles

    # ── motion model (known physics) ───────────────────────────────────────

    def motion_update(
        self,
        particles: torch.Tensor,  # (B, N, 2)
        action:    torch.Tensor,  # (B,)
    ) -> torch.Tensor:            # (B, N, 2)
        """
        Propagate each particle forward one timestep using exact CartPole dynamics,
        then add independent Gaussian process noise.
        """
        x = particles[..., 0]   # (B, N)
        v = particles[..., 1]   # (B, N)
        theta = particles[..., 2] # (B, N)
        w = particles[..., 3] # (B, N)


        # helper values
        force = torch.where(action == 1, FORCE_MAG, -FORCE_MAG).unsqueeze(1) # (B, 1) tensor
        sintheta = torch.sin(theta)
        costheta = torch.cos(theta)
        temp = (force + MASS_POLE * HALF_LENGTH * torch.square(w) * sintheta) / TOTAL_MASS
        thetaacc = (GRAVITY * sintheta - costheta * temp) / (
            HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * torch.square(costheta) / TOTAL_MASS)
        )
        xacc = temp - MASS_POLE * HALF_LENGTH * thetaacc * costheta / TOTAL_MASS

        x_new = x + TAU * v
        v_new = v + TAU * xacc
        theta_new = theta + TAU * w
        w_new = w + TAU * thetaacc

        x_new = x_new + torch.randn_like(x_new) * self.process_noise_x
        v_new = v_new + torch.randn_like(v_new) * self.process_noise_v
        theta_new = theta_new + torch.randn_like(theta_new) * self.process_noise_theta
        w_new = w_new + torch.randn_like(w_new) * self.process_noise_w

        x_new     = torch.clamp(x_new,     *BOUNDS['x'])
        v_new     = torch.clamp(v_new,     *BOUNDS['v'])
        theta_new = torch.atan2(torch.sin(theta_new), torch.cos(theta_new))
        w_new     = torch.clamp(w_new,     *BOUNDS['w'])
            
        return torch.stack([x_new, v_new, theta_new, w_new], dim=-1)  # (B, N, 4)

    # ── measurement model ──────────────────────────────────────────────────

    def compute_likelihoods(
        self,
        encoding:  torch.Tensor,   # (B, E)
        particles: torch.Tensor,   # (B, N, 4)
    ) -> torch.Tensor:             # (B, N)
        """
        Evaluate p(obs | particle_pos) for every particle in the batch.

        Internally maps to the per-particle LikelihoodEstimator interface by
        flattening the N dimension, calling the network, then reshaping back.
        Velocity is dropped — likelihood is position-only.
        """
        B, N, _ = particles.shape
        E       = encoding.shape[-1]

        obs = particles[:, :, (0,2)].reshape(B * N, 2)
        sintheta = torch.sin(obs[:,1])
        costheta = torch.cos(obs[:,1])
        obs_cartesian = torch.stack([obs[:,0], sintheta, costheta], dim=-1)
        enc_flat = encoding.unsqueeze(1).expand(-1, N, -1).reshape(B * N, E)

        liks = self.likelihood(enc_flat, obs_cartesian)   # (B*N, 1)
        #liks = self.likelihood(enc_flat, obs)
        return liks.reshape(B, N)

    # ── particle proposer ─────────────────────────────────────────────────

    def propose_particles(
        self,
        encoding:      torch.Tensor,   # (B, E)
        num_particles: int,
    ) -> torch.Tensor:                 # (B, num_particles, 4)
        """
        Draw `num_particles` particles from the observation-conditioned proposal.

        Maps to the per-particle ParticleProposer interface by tiling the
        encoding and then reshaping back.
        """
        B, E   = encoding.shape
        n      = num_particles
        enc_t  = encoding.unsqueeze(1).expand(-1, n, -1).reshape(B * n, E)
        p      = self.proposer(enc_t)               # (B*n, 4)
        return p.reshape(B, n, 4)

    # ── systematic resampling ─────────────────────────────────────────────

    @staticmethod
    def resample(
        particles: torch.Tensor,   # (B, N, 4)
        weights:   torch.Tensor,   # (B, N)   — must be normalised and non-negative
    ) -> torch.Tensor:             # (B, N, 4)
        """
        Low-variance (systematic) resampling.  Always called inside a
        `torch.no_grad()` block; the caller is responsible for detaching inputs.
        """
        B, N, D = particles.shape
        device  = particles.device

        step    = 1.0 / N
        u       = torch.rand(B, 1, device=device) * step
        markers = u + step * torch.arange(N, device=device).unsqueeze(0)  # (B, N)

        cum_w   = torch.cumsum(weights, dim=1)                             # (B, N)
        indices = torch.searchsorted(cum_w, markers).clamp(0, N - 1)      # (B, N)

        idx_exp = indices.unsqueeze(-1).expand(-1, -1, D)
        return torch.gather(particles, 1, idx_exp)

    def forward(
        self,
        obs_seq:        torch.Tensor,                    # (B, T, 1, H, W)
        action_seq:     torch.Tensor,                    # (B, T)
        num_particles:  int,
        init_particles: Optional[torch.Tensor] = None,   # (B, N, 2) or None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run the differentiable particle filter over a full trajectory.

        Returns
        -------
        particle_list  (B, T, N, 4)  — particle states at each timestep
                                        (AFTER measurement update, BEFORE next predict)
        weight_list    (B, T, N)     — normalised particle weights
        encodings      (B, T, E)     — image encodings (useful for diagnostics)
        """
        B, T, C, H, W = obs_seq.shape
        device = obs_seq.device

        # encode all observations in one batched pass
        enc_flat  = self.encoder(obs_seq.reshape(B * T, C, H, W))  # (B*T, E)
        encodings = enc_flat.reshape(B, T, -1)                      # (B, T, E)
        reconstructed_imgs = self.decoder(encodings)

        # split count for proposer 
        if self.use_proposer:
            n_prop = max(0, min(num_particles, int(round(self.propose_ratio * num_particles))))
            n_std  = num_particles - n_prop
        else:
            n_prop = 0
            n_std  = num_particles

        # initialise particles
        if init_particles is not None:
            particles = init_particles
        elif self.use_proposer:
            particles = self.propose_particles(encodings[:, 0], num_particles)
        else:
            particles = self.init_particles_reset(B, num_particles, device)

        weights = torch.full((B, num_particles), 1.0 / num_particles, device=device)

        particle_list: list[torch.Tensor] = []
        weight_list:   list[torch.Tensor] = []

        for t in range(T):
            # measurement update
            liks    = self.compute_likelihoods(encodings[:, t], particles)  # (B, N)
            weights = weights * liks
            weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

            particle_list.append(particles)
            weight_list.append(weights)

            if t == T - 1:
                break

            # resample  [gradient stopped] 
            with torch.no_grad():
                particles_r = self.resample(particles.detach(), weights.detach())

            # predict: motion update + (optional) proposer
            if self.use_proposer and n_prop > 0:
                if n_std > 0:
                    standard = self.motion_update(
                        particles_r[:, :n_std], action_seq[:, t]
                    )
                    proposed = self.propose_particles(encodings[:, t], n_prop)
                    particles = torch.cat([standard, proposed], dim=1)
                else:
                    # propose_ratio == 1: all particles from proposer
                    particles = self.propose_particles(encodings[:, t], num_particles)
            else:
                particles = self.motion_update(particles_r, action_seq[:, t])

            weights = torch.full((B, num_particles), 1.0 / num_particles, device=device)

        particle_list_t = torch.stack(particle_list, dim=1)  # (B, T, N, 4)
        weight_list_t   = torch.stack(weight_list,   dim=1)  # (B, T, N)
        return particle_list_t, weight_list_t, encodings, reconstructed_imgs