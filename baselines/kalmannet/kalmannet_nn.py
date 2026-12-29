"""
KalmanNetGain
=============
The KalmanNet gain network (Revach, Shlezinger et al., "KalmanNet: Neural Network Aided
Kalman Filtering for Partially Known Dynamics", IEEE TSP 2022), architecture #2.
Unchanged from the MountainCar port; only the dimensions differ (CartPole: m = 4, n = 3).

It replaces the Kalman-gain computation  K_t = Sigma_{t|t-1} H^T S_t^{-1}  by an RNN that
tracks the quantities the KF would track, without knowing the noise statistics:

    GRU_Q      : tracks the process-noise covariance Q          (hidden ~ m^2)
    GRU_Sigma  : tracks the prior state covariance Sigma_{t|t-1} (hidden ~ m^2)
    GRU_S      : tracks the innovation covariance S_t            (hidden ~ n^2)
    FC layers  : input embeddings (FC5, FC6, FC7), Sigma -> S link (FC1),
                 gain read-out (FC2), and the Sigma update path (FC3, FC4)

with m = state dim, n = observation dim.

Input features at step t (the four KalmanNet features):
    F1  Delta y_t         = y_t - y_{t-1}                       observation difference
    F2  Delta y~_t        = y_t - h(x_{t|t-1})                  innovation difference
    F3  Delta x_t         = x_{t|t-1} - x_{t-1|t-1}             forward evolution difference
    F4  Delta x~_{t-1}    = x_{t-1|t-1} - x_{t-1|t-2}           forward update difference

Data flow (as in the paper's block diagram):
    F4 -> FC5 -> GRU_Q ;   [GRU_Q out, FC6(F3)] -> GRU_Sigma
    GRU_Sigma -> FC1 ;     [FC1 out, FC7(F1,F2)] -> GRU_S
    [h_S, h_Sigma] -> FC2 -> K (m x n)
    [h_S, FC2 out] -> FC3 ;  [h_Sigma, FC3 out] -> FC4 -> new h_Sigma

Only the gain is learned; the caller applies  x_{t|t} = x_{t|t-1} + K (y_t - h(x_{t|t-1})).

Hidden sizes follow the paper (m^2, m^2, n^2, scaled by `hidden_mult`) unless given
explicitly (`d_S`: GRU_S hidden size, `obs_embed`: width of the FC7 embedding of
[F1, F2]; both default to the paper's sizes and are not used by the CartPole config).  `feature_norm`:
    "l2"   : per-sample L2 normalisation of every feature vector (as in the official
             KalmanNet code).  `norm_eps` floors ||v|| (official code: 1e-12).  The
             gradient of v/||v|| is ~1/||v||, and F4 is exactly 0 at t=1 (and F1 is 0
             for identical consecutive frames), so 1e-12 gives ~1e12 gradients for
             n, m > 1 and makes training diverge to NaN; 1e-3 caps it at ~1e3.
    "none" : features used as they are (they are O(1) already, states are normalised).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _eye_init(dim: int, side: int) -> torch.Tensor:
    """Flattened identity (side x side) tiled/zero-padded to length `dim`."""
    v = torch.zeros(dim)
    eye = torch.eye(side).flatten()
    k = min(dim, eye.numel())
    v[:k] = eye[:k]
    return v


class KalmanNetGain(nn.Module):

    def __init__(
        self,
        state_dim:   int = 4,     # m
        obs_dim:     int = 3,     # n
        in_mult:     int = 5,     # width multiplier of the input embeddings FC5/6/7
        out_mult:    int = 10,    # width multiplier of the hidden layer of FC2
        hidden_mult: int = 1,     # GRU hidden = hidden_mult * (m^2, m^2, n^2); 1 = paper
        feature_norm: str = "l2",
        norm_eps: float = 1e-3,        # floor of ||v|| in the L2 feature normalisation
        d_S: int | None = None,        # GRU_S hidden size (default n^2 * hidden_mult)
        obs_embed: int | None = None,  # FC7 output width (default 2 n in_mult)
    ):
        super().__init__()
        if feature_norm not in ("l2", "none"):
            raise ValueError("feature_norm must be 'l2' or 'none'")
        m, n, hm = state_dim, obs_dim, hidden_mult
        self.m, self.n, self.feature_norm = m, n, feature_norm
        self.norm_eps = float(norm_eps)

        self.d_Q, self.d_Sigma = m * m * hm, m * m * hm
        self.d_S = int(d_S) if d_S else n * n * hm
        e7 = int(obs_embed) if obs_embed else 2 * n * in_mult

        # input embeddings
        self.FC5 = nn.Sequential(nn.Linear(m,     m * in_mult),         nn.ReLU())   # F4
        self.FC6 = nn.Sequential(nn.Linear(m,     m * in_mult),         nn.ReLU())   # F3
        self.FC7 = nn.Sequential(nn.Linear(2 * n, e7),                  nn.ReLU())   # F1, F2

        # recurrent trackers
        self.GRU_Q     = nn.GRUCell(m * in_mult,                    self.d_Q)
        self.GRU_Sigma = nn.GRUCell(self.d_Q + m * in_mult,         self.d_Sigma)
        self.GRU_S     = nn.GRUCell(self.d_S + e7,                  self.d_S)

        # Sigma -> S link
        self.FC1 = nn.Sequential(nn.Linear(self.d_Sigma, self.d_S), nn.ReLU())
        # gain read-out
        d2_in, d2_hid = self.d_S + self.d_Sigma, (self.d_S + self.d_Sigma + n * m) * out_mult
        self.FC2 = nn.Sequential(nn.Linear(d2_in, d2_hid), nn.ReLU(), nn.Linear(d2_hid, n * m))
        # Sigma update path
        self.FC3 = nn.Sequential(nn.Linear(self.d_S + n * m, m * m * hm), nn.ReLU())
        self.FC4 = nn.Sequential(nn.Linear(self.d_Sigma + m * m * hm, self.d_Sigma), nn.ReLU())

        # learnable initial hidden states (identity-like, as the prior covariances in the paper)
        self.h0_Q     = nn.Parameter(_eye_init(self.d_Q,     m))
        self.h0_Sigma = nn.Parameter(_eye_init(self.d_Sigma, m))
        self.h0_S     = nn.Parameter(_eye_init(self.d_S,     min(n, int(self.d_S ** 0.5))))

        self.h_Q = self.h_Sigma = self.h_S = None

    # ── recurrent state ────────────────────────────────────────────────────
    def init_hidden(self, batch_size: int) -> None:
        self.h_Q     = self.h0_Q.unsqueeze(0).expand(batch_size, -1).contiguous()
        self.h_Sigma = self.h0_Sigma.unsqueeze(0).expand(batch_size, -1).contiguous()
        self.h_S     = self.h0_S.unsqueeze(0).expand(batch_size, -1).contiguous()

    def detach_hidden(self) -> None:
        """Cut the recurrent state from the graph (truncated BPTT)."""
        self.h_Q, self.h_Sigma, self.h_S = self.h_Q.detach(), self.h_Sigma.detach(), self.h_S.detach()

    def _norm(self, v: torch.Tensor) -> torch.Tensor:
        return F.normalize(v, p=2, dim=-1, eps=self.norm_eps) if self.feature_norm == "l2" else v

    # ── one step ───────────────────────────────────────────────────────────
    def forward(
        self,
        f1_obs_diff:    torch.Tensor,   # (B, n)
        f2_innov_diff:  torch.Tensor,   # (B, n)
        f3_evol_diff:   torch.Tensor,   # (B, m)
        f4_update_diff: torch.Tensor,   # (B, m)
    ) -> torch.Tensor:                  # K : (B, m, n)
        if self.h_Q is None:
            raise RuntimeError("call init_hidden(batch_size) before the first step")
        f1, f2, f3, f4 = (self._norm(f) for f in (f1_obs_diff, f2_innov_diff,
                                                  f3_evol_diff, f4_update_diff))
        B = f1.shape[0]

        o5 = self.FC5(f4)
        self.h_Q = self.GRU_Q(o5, self.h_Q)

        o6 = self.FC6(f3)
        self.h_Sigma = self.GRU_Sigma(torch.cat([self.h_Q, o6], dim=-1), self.h_Sigma)

        o1 = self.FC1(self.h_Sigma)
        o7 = self.FC7(torch.cat([f1, f2], dim=-1))
        self.h_S = self.GRU_S(torch.cat([o1, o7], dim=-1), self.h_S)

        o2 = self.FC2(torch.cat([self.h_S, self.h_Sigma], dim=-1))     # (B, n*m)
        o3 = self.FC3(torch.cat([self.h_S, o2], dim=-1))
        self.h_Sigma = self.FC4(torch.cat([self.h_Sigma, o3], dim=-1))

        return o2.reshape(B, self.m, self.n)
