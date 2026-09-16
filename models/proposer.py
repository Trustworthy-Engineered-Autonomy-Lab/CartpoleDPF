"""
ParticleProposer
================
Proposes ONE particle (pos, vel) from an observation encoding using the
reparameterization trick — outputs a distribution (mean, std) and samples
from it, so each call produces a *different* particle even for the same
encoding.

Why stochasticity matters
--------------------------
A deterministic proposer is trained to maximise the density of the mixture
    log Σ_i (1/N) · N(pos_true ; pos_i , σ)
The global maximum of this loss is achieved when ALL N particles collapse
to pos_true (all identical), giving loss = −log(1/√(2πσ²)).  The network
learns to memorise this single-point answer and the particle cloud contains
zero diversity — defeating the purpose of the proposer entirely.

With the reparameterization trick the proposer outputs (μ, σ) and returns
    particle = μ + σ ⊙ ε,  ε ~ N(0, I)
Different draws of ε produce different particles, so the cloud is diverse
while gradients still flow through μ and σ.  The same NLL pretraining loss
now rewards placing the *distribution* near the true state rather than a
single point.

Interface contract
------------------
  forward(encoding: Tensor[B, encoding_dim]) -> Tensor[B, 2]

Variable particle counts are handled externally:
  encoding (B, E)  →  tile to (B*N, E)  →  call forward  →  reshape to (B, N, 2).
"""

import torch
import torch.nn as nn

# CartPole state bounds
BOUNDS = {
    "x" : [-2.4, 2.4],
    "theta": [-torch.pi, torch.pi],
    "v" : [-4, 4],
    "w": [-10, 10] # check against dataset since there's no theoretical limit
}


class ParticleProposer(nn.Module):
    """
    Shared-trunk MLP with separate mean and log-std heads.

    Mean  : tanh → scaled to MCC state bounds.
    Std   : sigmoid → scaled so that at init the spread covers the full
            state range (position: ≈0.9 m, velocity: ≈0.07 m/s), and the
            network can learn to concentrate as needed.

    At both train *and* eval time the output is a *sample* (reparameterized),
    so calling forward(enc) N times gives N diverse particles.
    """

    def __init__(self, encoding_dim: int = 128, dropout: float = 0.3):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(encoding_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
        )
        # mean head: tanh keeps raw output in (-1, 1); scaled to state space below
        self.mean_head    = nn.Sequential(nn.Linear(128, 4), nn.Tanh())
        # log-std head: clamped so std stays in a sensible range
        self.log_std_head = nn.Linear(128, 4)

        # Scaling buffers (move to device with .to())
        self.register_buffer(
            "state_mid",
            torch.tensor([(BOUNDS["x"][0] + BOUNDS["x"][1]) / 2.0,
                          (BOUNDS["v"][0] + BOUNDS["v"][1]) / 2.0,
                          (BOUNDS["theta"][0] + BOUNDS["theta"][1]) / 2.0,
                          (BOUNDS["w"][0] + BOUNDS["w"][1])/2.0]),
        )
        self.register_buffer(
            "state_half",
            torch.tensor([(BOUNDS["x"][0] + BOUNDS["x"][1]) / 2.0,
                          (BOUNDS["v"][0] + BOUNDS["v"][1]) / 2.0,
                          (BOUNDS["theta"][0] + BOUNDS["theta"][1]) / 2.0,
                          (BOUNDS["w"][0] + BOUNDS["w"][1])/2.0]),
        )

    def forward(self, encoding: torch.Tensor) -> torch.Tensor:
        """
        encoding : (B, encoding_dim)
        returns  : (B, 2) — reparameterized sample [pos, vel] in state-space bounds

        std is initialised to state_half (full spread) and shrinks as the
        network learns.  Particles are clamped to valid bounds after sampling.
        """
        h = self.trunk(encoding)

        # mean in state-space coordinates
        mean = self.mean_head(h) * self.state_half + self.state_mid   # (B, 2)

        # std in state-space units:
        #   sigmoid output ∈ (0,1), scaled by state_half → std ∈ (0, state_half)
        #   clamp log_std to [-6, 0] → std ∈ [exp(-6), 1] × state_half
        log_std_norm = self.log_std_head(h).clamp(-6.0, 0.0)
        std = log_std_norm.exp() * self.state_half                     # (B, 2)

        # reparameterized sample — gradient flows through mean AND std
        eps      = torch.randn_like(mean)
        particle = mean + std * eps                                     # (B, 2)

        # clamp to valid state space (may be violated when std is large)
        x = particle[:, 0:1].clamp(BOUNDS['x'][0], BOUNDS['x'][1])
        v = particle[:, 1:2].clamp(BOUNDS['v'][0], BOUNDS['v'][1])
        theta = particle[:, 2:3].clamp(BOUNDS['theta'][0], BOUNDS['theta'][1])
        w = particle[:, 3:4].clamp(BOUNDS['w'][0], BOUNDS['w'][1])
        return torch.cat([x, v, theta, w], dim=-1)