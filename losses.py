"""
losses.py
=========
Three training objectives used across the three training stages.

mle_loss
--------
End-to-end MLE loss.  At every timestep the particle set is treated as a
non-parametric approximation to the posterior; the loss is the negative
log-likelihood of the true POSITION under that approximation:

    L = −E_{b,t} [ log Σ_i  w_{b,t,i} · N(pos_true; pos_{b,t,i}, σ) ]

where N(·; μ, σ) = (1/√(2πσ²)) exp(−(x−μ)²/(2σ²)).

"""

from __future__ import annotations

import math
import torch
from torch.nn import BCELoss


# ── end-to-end MLE loss ────────────────────────────────────────────────────

def mle_loss(
    particle_list: torch.Tensor,   # (B, T, N, 4)
    weight_list:   torch.Tensor,   # (B, T, N)
    true_states:   torch.Tensor,   # (B, T, 4)
    sigma_x:  float,
    sigma_theta:  float

) -> torch.Tensor:
    """
    Position-only MLE loss averaged over batch and time.

    The loss is the negative log of the weighted Gaussian mixture density
    evaluated at the true position.  Because weights already encode the
    measurement likelihood, no additional importance correction is needed.
    """
    true_pos  = true_states[:, :, 0:1]         # (B, T, 1)  — cart position
    part_pos  = particle_list[:, :, :, 0]      # (B, T, N)
    true_theta = true_states[:, :, 2:3]        # (B, T, 1) - pole angle
    part_theta = particle_list[:, :, :, 2]     # (B, T, N)

    # def _wrap_angle(theta: torch.Tensor) -> torch.Tensor:
    #     return torch.atan2(torch.sin(theta), torch.cos(theta))

    # theta_diff = _wrap_angle(part_theta - true_theta) # (B, T, N)
    # pos_diff = part_pos - true_pos # (B, T, N)

    # sq_dist = theta_diff ** 2 + pos_diff ** 2

    dx  = part_pos - true_pos                                          # (B, T, N)
    dth = torch.atan2(torch.sin(part_theta - true_theta),
                  torch.cos(part_theta - true_theta))                  # wrapped

    sq   = (dx / sigma_x) ** 2 + (dth / sigma_theta) ** 2              # the exponent's argument (×2)
    norm = 1.0 / (2.0 * math.pi * sigma_x * sigma_theta)

    activations = weight_list * norm * torch.exp(-0.5 * sq)           # (B, T, N)

    log_liks = torch.log(activations.sum(dim=-1) + 1e-16)   # (B, T)
    return -log_liks.mean()

def nll_loss(
    pred: torch.Tensor, device
):
    N = pred.shape[0]
    target = torch.eye(N).to(device)
    loss_fn = BCELoss()
    loss = loss_fn(pred, target).to(device)
    return loss 