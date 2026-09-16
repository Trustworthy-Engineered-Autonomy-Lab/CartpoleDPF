"""
utils.py
========
Small helper functions shared by train.py and visualize.py.
"""

from __future__ import annotations

import torch


def rmse(
    particle_list: torch.Tensor,   # (B, T, N, 4)
    weight_list:   torch.Tensor,   # (B, T, N)
    true_states:   torch.Tensor,   # (B, T, 4)
) -> float:
    """
    Root-mean-square error of the weighted-mean position estimate vs truth.
    """
    est_pos = (weight_list.unsqueeze(-1) * particle_list[..., 0:1]).sum(dim=-2) # (B, T, 1)
    est_sintheta = (weight_list.unsqueeze(-1) * torch.sin(particle_list[..., 2:3])).sum(dim=-2) # (B, T, 1)
    est_costheta = (weight_list.unsqueeze(-1) * torch.cos(particle_list[..., 2:3])).sum(dim=-2) # (B, T, 1)
    est_angle = torch.atan2(est_sintheta, est_costheta) # (B, T, 1)
    est = torch.cat([est_pos, est_angle], dim=-1)

    sq_err = (est[:, :, 0] - true_states[:, :, 0]) ** 2 + (torch.atan2(torch.sin(est[:, :, 1] - 
                true_states[:, :, 2]), torch.cos(est[:, :, 1] - true_states[:, :, 2]))) ** 2
    return float(sq_err.mean().sqrt().item())
