"""
LatentKalmanNet  (CartPole port of the MountainCar version)
==========================================================
Latent-KalmanNet = CNN encoder (image -> latent pseudo-observation y_t)  +  KalmanNet
(known state evolution f, known observation function h, learned Kalman gain).

The encoder (latent_encoder.py) is the DPF observation encoder architecture followed
by a linear layer 128 -> 3; it is trained end-to-end with the gain network, through
the filter (train.py), exactly as in the MountainCar version.

Per-window filter loop (state s = [x, v, theta, w], normalised, see dynamics.py)
--------------------------------------------------------------------------------
  encode all images:      y_t = Encoder(image_t)             in R^3, ~ [x_n, sin th, cos th]
  t = 0:                  s_{0|0} = [y_0 pose, 0, 0]          (velocities unobserved -> 0)
  t >= 1  (a_{t-1} is the action applied between t-1 and t, same convention as dpf.py):
      s_{t|t-1} = f(s_{t-1|t-1}, a_{t-1})
      y_hat     = h(s_{t|t-1})                    = [x_n, sin th, cos th] of the prediction
      K_t       = KalmanNetGain(F1..F4)           (4 x 3)
      s_{t|t}   = P( s_{t|t-1} + K_t (y_t - y_hat) )
  P = projection onto the state space (x, v, w clamped to dpf.BOUNDS, theta wrapped;
      project=True), or theta wrapping only (project=False).  Without it a large learned
      gain throws the estimate far outside the bounds (x of ~7 m was observed in training),
      which feeds the gain network out-of-distribution features and diverges.

Truncated back-propagation through time (tbptt = k > 0, training only): every k steps the
state s_{t|t} (and s_{t-1|t-2} feeding F4) and the GRU hidden states are detached, so gradients flow back at most k
steps.  The forward computation is unchanged.  Needed because the learned gain can make the
error dynamics (I - K dh/ds) df/ds locally expansive (spectral radius ~2.5-5 per step was
measured, mostly from the theta row: dh/dtheta_n = pi), which the bounded forward pass hides
(theta wraps, v / w clamp) but which multiplies gradients by ~2.5^T over a window and
overflows to inf / NaN for T = 50.

Nothing else is used: no particles, no likelihood estimator, no proposer, no OOD labels,
no coverage correction.

forward(obs_seq (B,T,1,H,W), action_seq (B,T))
    -> s_hat (B,T,4) in PHYSICAL units, y_latent (B,T,3)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from baselines.kalmannet.dynamics import (denormalize, f_normalized, h_normalized,
                                          initial_state, project_state, state_diff,
                                          wrap_state)
from baselines.kalmannet.kalmannet_nn import KalmanNetGain
from baselines.kalmannet.latent_encoder import LatentEncoder


class LatentKalmanNet(nn.Module):

    def __init__(self, encoder: LatentEncoder, knet: KalmanNetGain, tbptt: int = 0,
                 project: bool = True):
        super().__init__()
        self.encoder = encoder
        self.knet = knet
        self.tbptt = int(tbptt)
        self.post = project_state if project else wrap_state

    def encode(self, obs_seq: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = obs_seq.shape
        return self.encoder(obs_seq.reshape(B * T, C, H, W)).reshape(B, T, -1)

    def forward(self, obs_seq: torch.Tensor, action_seq: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = obs_seq.shape[:2]
        y = self.encode(obs_seq)                                    # (B, T, 3)

        s_post = self.post(initial_state(y[:, 0]))                             # s_{0|0}
        s_prior_prev = s_post                                       # s_{0|-1} := s_{0|0}
        self.knet.init_hidden(B)

        est = [s_post]
        for t in range(1, T):
            if self.training and self.tbptt > 0 and t > 1 and (t - 1) % self.tbptt == 0:
                s_post, s_prior_prev = s_post.detach(), s_prior_prev.detach()
                self.knet.detach_hidden()
            s_prior = f_normalized(s_post, action_seq[:, t - 1])
            innov = y[:, t] - h_normalized(s_prior)                 # (B, 3)
            K = self.knet(
                y[:, t] - y[:, t - 1],                  # F1  observation difference
                innov,                                  # F2  innovation difference
                state_diff(s_prior, s_post),            # F3  forward evolution difference
                state_diff(s_post, s_prior_prev),       # F4  forward update difference
            )                                                       # (B, 4, 3)
            s_new = self.post(s_prior + (K @ innov.unsqueeze(-1)).squeeze(-1))
            s_prior_prev, s_post = s_prior, s_new
            est.append(s_post)

        return denormalize(torch.stack(est, dim=1)), y
