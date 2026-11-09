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

        # image branch: predict (x̂, sinθ̂, cosθ̂) from the encoding
        self.encoding_head = nn.Sequential(
            nn.Linear(encoding_dim, 64), 
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
        )

        self.pos_head = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(inplace=True),
        )
        
        self.angle_head = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(inplace=True),
        )

        self.compare = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 8),
            nn.ReLU(inplace=True),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, encoding, particle_pos):    
        enc_proc = self.encoding_head(encoding)
        pos_proc = self.pos_head(particle_pos[:,0:1])
        angle_proc = self.angle_head(particle_pos[:,1:])
        raw = self.compare(torch.cat([enc_proc, pos_proc, angle_proc], dim=-1))
        return raw * (1 - self.min_obs_likelihood) + self.min_obs_likelihood