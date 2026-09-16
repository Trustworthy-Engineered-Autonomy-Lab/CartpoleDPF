"""
LikelihoodEstimator
===================
Estimates p(observation | particle_position) for a single particle.

Interface contract
------------------
  forward(
      encoding:     Tensor[B, encoding_dim],
      particle_pos: Tensor[B, 1],             # position only — velocity is NOT used
  ) -> Tensor[B, 1]  in [min_obs_likelihood, 1]

Variable particle counts are handled externally by the DPF:
  particles (B, N, 2)  →  reshape to (B*N, 2)  →  call forward  →  reshape back.
"""

import torch
import torch.nn as nn


class LikelihoodEstimator(nn.Module):
    """
    Three-layer MLP.  Input is the concatenation of the image encoding and the
    particle's POSITION (velocity is excluded because a single image does not
    contain velocity information).

    Output is clamped to [min_obs_likelihood, 1] so that no particle is ever
    completely discarded.
    """

    def __init__(self, encoding_dim: int = 128, min_obs_likelihood: float = 0.004):
        super().__init__()
        self.min_obs_likelihood = min_obs_likelihood

        # input: encoding (encoding_dim) + position + sintheta + costheta = encoding_dim + 3
        self.net = nn.Sequential(
            nn.Linear(encoding_dim + 3, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        encoding: torch.Tensor,      # (B, encoding_dim)
        particle_pos: torch.Tensor,  # (B, 3)
    ) -> torch.Tensor:               # (B, 1) in [min_obs_likelihood, 1]
        x = torch.cat([encoding, particle_pos], dim=-1)
        raw = self.net(x)
        return raw * (1.0 - self.min_obs_likelihood) + self.min_obs_likelihood
