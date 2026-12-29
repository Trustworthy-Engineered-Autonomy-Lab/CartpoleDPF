"""
LatentEncoder  (CartPole port of the MountainCar Latent-KalmanNet encoder)
=========================================================================
The CNN front-end of Latent-KalmanNet (Buchnik, Revach, Shlezinger,
"Latent-KalmanNet: Learned Kalman Filtering for Tracking from High-Dimensional Signals").

It maps ONE (1, 84, 84) grayscale image to a LOW-dimensional latent pseudo-observation
y_t whose dimension equals the dimension of the observation function h(.) used by
KalmanNet.  Here h(s) = [x / 2.4, sin theta, cos theta], so y_t is in R^3.

Architecture = the DPF observation encoder (models/encoder.py: strided ConvNet,
Flatten, Dropout, Linear(7744, encoding_dim), ReLU) + one linear layer
encoding_dim -> obs_dim (linear: y is an unbounded latent).  This is exactly the
MountainCar LatentEncoder (conv -> 7744 -> encoder_hidden=128 -> ReLU -> obs_dim).

There is no separate likelihood / proposer: the encoder output is consumed directly by
KalmanNet as if it were the measurement, and the encoder is trained end-to-end through
the filter (train.py).

Interface:   forward(x: Tensor[B, 1, H, W]) -> Tensor[B, obs_dim]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.encoder import ObservationEncoder


class LatentEncoder(nn.Module):

    def __init__(self, obs_dim: int = 3, encoding_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.encoder = ObservationEncoder(encoding_dim=encoding_dim, dropout=dropout)
        self.out = nn.Linear(encoding_dim, obs_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.encoder(x))
