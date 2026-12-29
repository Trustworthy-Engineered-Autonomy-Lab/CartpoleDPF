"""
wolf_kalmannet.py  (CartPole port of the MountainCar version)
=============================================================
WoLF-KalmanNet: a trained Latent-KalmanNet whose measurement update is replaced by the
Weighted Observation Likelihood Filter (WoLF) update of

    Duran-Martin et al., "Outlier-robust Kalman filtering through generalised Bayes", ICML 2024.

Nothing is retrained.  The wrapper takes a trained `LatentKalmanNet` (encoder + gain network)
and only changes how the learned gain is applied, exactly like the coverage correction of the
DPF is applied at inference time to a trained model.

WoLF in one paragraph
---------------------
Standard Bayes uses the likelihood q(y_t | s_t).  WoLF uses the generalised posterior with the
loss  -W^2(y_t, y_hat_t) log q(y_t | s_t),  i.e. the likelihood raised to the power W^2 in [0, 1],
where  y_hat_t = h(s_{t|t-1})  is the prior predictive measurement.  For a Kalman filter this is
the usual update with the measurement covariance R replaced by  R / W^2:

        Sigma_t^-1 = Sigma_{t|t-1}^-1 + W^2 H^T R^-1 H
        K_t        = W^2 Sigma_t H^T R^-1  =  Sigma_{t|t-1} H^T (H Sigma_{t|t-1} H^T + R / W^2)^-1
        s_{t|t}    = s_{t|t-1} + K_t (y_t - y_hat_t)

W = 1 gives the ordinary Kalman filter, W -> 0 ignores the measurement.

What KalmanNet changes, and how it is handled
---------------------------------------------
KalmanNet never forms Sigma or R: its network outputs the gain K (m x n = 4 x 3) directly.  Treat
the learned K as the Kalman gain of SOME (Sigma, R):  K = Sigma H^T S^-1,  S = H Sigma H^T + R,
and write G = H K = (H Sigma H^T) S^-1  (n x n).  Then  R = (I - G) S  and  H Sigma H^T = G S, so

    K_w = Sigma H^T (H Sigma H^T + R / W^2)^-1 = K [ G + (I - G) / W^2 ]^-1
        = W^2 K [ I - (1 - W^2) G ]^-1

which needs only the learned gain K, H and the weight W.  CartPole differences from the
MountainCar (scalar, H = [1, 0]) version:

  * the measurement is y = h(s) = [x_n, sin(pi theta_n), cos(pi theta_n)] (n = 3, dynamics.py), so
    H is the Jacobian of h at the prior s_{t|t-1} (EKF linearisation, as KalmanNet's update uses
    the innovation y - h(s_{t|t-1})):
        H = [[1, 0, 0, 0], [0, 0, pi cos(pi theta_n), 0], [0, 0, -pi sin(pi theta_n), 0]];
  * G is a 3 x 3 matrix, and K_w is computed with a linear solve (`gain_mode="exact"`).

Safeguard.  For a true Kalman gain the eigenvalues of G lie in [0, 1).  A learned gain need not
give that.  If the spectral radius rho(G) exceeds G_MAX = 1 - 1e-3, G is scaled by G_MAX / rho(G)
inside the solve only (the scalar version clamps g to [0, G_MAX]).  Then every eigenvalue
phi = W^2 / (1 - (1 - W^2) lambda) of the reweighting factor has |phi| <= 1, and the solve is
well conditioned.  W = 1 returns K bit-for-bit (where W^2 == 1 the solve is skipped), W = 0 gives 0.
Unlike the scalar case, ||K_w|| <= ||K|| is not guaranteed for a non-normal G.
`gain_mode="simple"` uses K_w = W^2 K, the small-gain / small-W limit, as an ablation.

Sigma update.  In WoLF the posterior covariance also feels the weight.  KalmanNet's analogue of the
Sigma update is the FC3 -> FC4 path, which reads the gain.  With `sigma_path="weighted"` (default)
that path is fed K_w instead of K, through a forward-pre-hook on `knet.FC3` that exists only for
the duration of one step (the base model is unaffected afterwards).  `"raw"` leaves it untouched.

Weights
-------
    d = ||y_t - y_hat_t||_2   over the 3-vector innovation [dx_n, d sin, d cos]
        (x in units of 2.4 m; an angle error delta contributes the chord 2 |sin(delta / 2)|)
    imq        W^2 = 1 / (1 + d^2 / c^2)       WoLF-IMQ, soft down-weighting (prefer this)
    threshold  W^2 = 1[ d <= c ]               WoLF-TMD, detect-and-reject (can lock out: once
                                               the prior drifts by more than c, every later
                                               measurement is rejected)

Deviations from the paper (be explicit about these when reporting)
------------------------------------------------------------------
1. No explicit Sigma / R: the gain is reweighted through the identity above (exact only if the
   learned K is a Kalman gain for the linearised h), and the Sigma update is approximated by
   feeding K_w to FC3.
2. Inference only: the gain network and encoder were trained with W = 1.
3. c is calibrated, not tuned by Bayesian optimisation: `calibrate_c` sets it to a quantile of the
   innovations of the UNWEIGHTED filter on held-out trajectories of the TRAINING policy, so no
   evaluation data is used.  plot_error_vs_state.py sweeps several quantiles.
4. The network features F1 / F2 are left as they are.
5. After the update the base model's post-processing is applied (theta wrapped; x, v, w clamped
   if the model was trained with project_state).

forward(obs_seq (B,T,1,H,W), action_seq (B,T)) -> s_hat (B,T,4) physical, y_latent (B,T,3)
has the same signature as LatentKalmanNet, so it plugs into baselines.filters.KalmanNetBaseline.
After a call: `last_w2` (B,T) holds W^2 per step (1 at t = 0, where no update happens),
`last_innov` (B,T) holds ||y_t - y_hat_t|| (0 at t = 0), and `last_gain_raw` / `last_gain` (B,T)
hold the Frobenius norms of the gain the network proposed and of the WoLF gain applied.
With `record = True` also `last_K_raw` (B,T,4,3), `last_H` (B,T,3,4) and `last_innov_vec` (B,T,3)
(zeros at t = 0), for diagnostics (plot_error_vs_state.py's WoLF figures).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from baselines.common import X_HALF
from baselines.kalmannet.dynamics import (denormalize, f_normalized, h_normalized,
                                          initial_state, state_diff)
from baselines.kalmannet.latent_kalmannet import LatentKalmanNet

WEIGHTS = ("imq", "threshold")
GAIN_MODES = ("exact", "simple")
SIGMA_PATHS = ("weighted", "raw")

G_MAX = 1.0 - 1e-3          # cap of the spectral radius of G = H K inside the exact reweighting


# ── WoLF pieces ────────────────────────────────────────────────────────────

def wolf_weight_sq(innov: torch.Tensor, c: float, kind: str = "imq") -> torch.Tensor:
    """
    W^2 (the exponent on the likelihood) from the innovation.   innov: (B, n) -> (B,)
        imq        1 / (1 + ||innov||^2 / c^2)
        threshold  1[ ||innov|| <= c ]
    c = inf gives W^2 = 1 (the unweighted filter).
    """
    d2 = (innov ** 2).sum(dim=-1)
    if kind == "imq":
        return 1.0 / (1.0 + d2 / (c * c))
    if kind == "threshold":
        return (d2 <= c * c).to(innov.dtype)
    raise ValueError(f"weight must be one of {WEIGHTS}, got {kind!r}")


def h_jacobian(s_n: torch.Tensor) -> torch.Tensor:
    """Jacobian of h_normalized at normalised states s_n (B, 4) -> (B, 3, 4)."""
    th = math.pi * s_n[:, 2]
    H = s_n.new_zeros(s_n.shape[0], 3, 4)
    H[:, 0, 0] = 1.0
    H[:, 1, 2] = math.pi * torch.cos(th)
    H[:, 2, 2] = -math.pi * torch.sin(th)
    return H


def wolf_gain(K: torch.Tensor, w2: torch.Tensor, H: Optional[torch.Tensor] = None,
              mode: str = "exact") -> torch.Tensor:
    """
    The WoLF gain from the learned gain.   K: (B, m, n),  w2: (B,),  H: (B, n, m) (exact only).

        exact   K_w = W^2 K [I - (1 - W^2) G]^-1,   G = H K  (spectral radius capped at G_MAX)
        simple  K_w = W^2 K
    Where W^2 == 1 the result is K itself (bit-for-bit).
    """
    w2 = w2.to(K.dtype)
    if mode == "simple":
        return w2[:, None, None] * K
    if mode != "exact":
        raise ValueError(f"gain_mode must be one of {GAIN_MODES}, got {mode!r}")
    if H is None:
        raise ValueError("gain_mode='exact' needs the observation Jacobian H")
    n = K.shape[-1]
    G = H.to(K.dtype) @ K                                                   # (B, n, n)
    rho = torch.linalg.eigvals(G).abs().amax(dim=-1)                        # spectral radius
    G = G * (G_MAX / rho.clamp_min(G_MAX))[:, None, None]
    eye = torch.eye(n, dtype=K.dtype, device=K.device).expand_as(G)
    M = eye - (1.0 - w2)[:, None, None] * G
    # K M^-1 = (M^-T K^T)^T
    Kw = w2[:, None, None] * torch.linalg.solve(M.transpose(-1, -2), K.transpose(-1, -2)).transpose(-1, -2)
    return torch.where((w2 == 1.0)[:, None, None], K, Kw)


@contextmanager
def _weighted_sigma_path(knet, w2: torch.Tensor, H: torch.Tensor, gain_mode: str):
    """
    For the duration of one KalmanNetGain call, feed K_w instead of K to FC3 (the Sigma-update
    path).  FC3's input is cat([h_S, K.flatten]) (kalmannet_nn.py: K = o2.reshape(B, m, n)); the
    hook rewrites its last n*m columns.  The hook is removed on exit.
    """
    d_S, m, n = knet.d_S, knet.m, knet.n

    def hook(_module, args):
        x = args[0]
        if x.shape[-1] != d_S + n * m:
            raise RuntimeError("unexpected FC3 input layout; kalmannet_nn.py changed?")
        K_w = wolf_gain(x[:, d_S:].reshape(-1, m, n), w2, H, gain_mode)
        return (torch.cat([x[:, :d_S], K_w.reshape(-1, n * m)], dim=-1),)

    handle = knet.FC3.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# ── the filter ─────────────────────────────────────────────────────────────

class WoLFLatentKalmanNet(nn.Module):
    """A trained LatentKalmanNet filtered with the WoLF update (see the module docstring)."""

    def __init__(self, base: LatentKalmanNet, c: float, weight: str = "imq",
                 gain_mode: str = "exact", sigma_path: str = "weighted"):
        super().__init__()
        if weight not in WEIGHTS:
            raise ValueError(f"weight must be one of {WEIGHTS}")
        if gain_mode not in GAIN_MODES:
            raise ValueError(f"gain_mode must be one of {GAIN_MODES}")
        if sigma_path not in SIGMA_PATHS:
            raise ValueError(f"sigma_path must be one of {SIGMA_PATHS}")
        if not c > 0:
            raise ValueError("c must be > 0 (use math.inf for the unweighted filter)")
        self.base = base
        self.c, self.weight, self.gain_mode, self.sigma_path = float(c), weight, gain_mode, sigma_path
        self.last_w2: Optional[torch.Tensor] = None
        self.last_innov: Optional[torch.Tensor] = None
        self.last_gain_raw: Optional[torch.Tensor] = None
        self.last_gain: Optional[torch.Tensor] = None
        self.record = False
        self.last_K_raw = self.last_H = self.last_innov_vec = None

    @property
    def encoder(self):
        return self.base.encoder

    def set_c(self, c: float) -> None:
        if not c > 0:
            raise ValueError("c must be > 0")
        self.c = float(c)

    def encode(self, obs_seq: torch.Tensor) -> torch.Tensor:
        return self.base.encode(obs_seq)

    def forward(self, obs_seq: torch.Tensor, action_seq: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.encode(obs_seq)                                    # (B, T, 3)
        return self.filter_latent(y, action_seq), y

    def filter_latent(self, y: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """WoLF-KalmanNet on latent measurements y (B, T, 3) -> s_hat (B, T, 4), physical units."""
        base, knet = self.base, self.base.knet
        B, T = y.shape[:2]

        s_post = base.post(initial_state(y[:, 0]))                  # s_{0|0}
        s_prior_prev = s_post
        knet.init_hidden(B)

        zeros = torch.zeros(B, dtype=y.dtype, device=y.device)
        est, w2s, dev, g_raw, g_wolf = [s_post], [torch.ones_like(zeros)], [zeros], [zeros], [zeros]
        rec_K, rec_H, rec_v = [y.new_zeros(B, 4, 3)], [y.new_zeros(B, 3, 4)], [y.new_zeros(B, 3)]
        for t in range(1, T):
            s_prior = f_normalized(s_post, action_seq[:, t - 1])
            innov = y[:, t] - h_normalized(s_prior)                 # (B, 3)
            w2 = wolf_weight_sq(innov, self.c, self.weight)         # (B,)
            H = h_jacobian(s_prior) if self.gain_mode == "exact" else None
            feats = (y[:, t] - y[:, t - 1], innov,
                     state_diff(s_prior, s_post), state_diff(s_post, s_prior_prev))
            if self.sigma_path == "weighted":
                with _weighted_sigma_path(knet, w2, H, self.gain_mode):
                    K_raw = knet(*feats)
            else:
                K_raw = knet(*feats)
            K = wolf_gain(K_raw, w2, H, self.gain_mode)            # (B, 4, 3)

            s_new = base.post(s_prior + (K @ innov.unsqueeze(-1)).squeeze(-1))
            s_prior_prev, s_post = s_prior, s_new
            est.append(s_post)
            w2s.append(w2.detach())
            dev.append(innov.norm(dim=-1).detach())
            g_raw.append(K_raw.flatten(1).norm(dim=-1).detach())
            g_wolf.append(K.flatten(1).norm(dim=-1).detach())
            if self.record:
                rec_K.append(K_raw.detach())
                rec_H.append(h_jacobian(s_prior) if H is None else H)
                rec_v.append(innov.detach())

        self.last_w2 = torch.stack(w2s, dim=1)
        self.last_innov = torch.stack(dev, dim=1)
        self.last_gain_raw = torch.stack(g_raw, dim=1)
        self.last_gain = torch.stack(g_wolf, dim=1)
        if self.record:
            self.last_K_raw = torch.stack(rec_K, dim=1)
            self.last_H = torch.stack(rec_H, dim=1)
            self.last_innov_vec = torch.stack(rec_v, dim=1)
        return denormalize(torch.stack(est, dim=1))


# ── calibration of c ───────────────────────────────────────────────────────

@torch.no_grad()
def collect_innovations(base: LatentKalmanNet, trajs: Sequence, device, window: int = 0) -> np.ndarray:
    """
    ||y_t - h(s_{t|t-1})|| of the UNWEIGHTED filter (c = inf) over trajectories
    (images (T,1,H,W), states, actions) as returned by baselines.common.load_traj.
    window = 0: whole trajectory in one pass; window = W: non-overlapping windows of W steps.
    """
    probe = WoLFLatentKalmanNet(base, c=math.inf)
    was_training = base.training
    base.eval()
    out = []
    for images, _states, actions in trajs:
        T = len(images)
        w = T if window <= 0 else window
        for s in range(0, T, w):
            im = torch.from_numpy(np.asarray(images[s:s + w]))[None].to(device)
            ac = torch.from_numpy(np.asarray(actions[s:s + w]))[None].to(device)
            if im.shape[1] < 2:
                continue
            probe(im, ac)
            out.append(probe.last_innov[0, 1:].double().cpu().numpy())
    base.train(was_training)
    if not out:
        raise RuntimeError("no trajectory with at least 2 steps to calibrate c on")
    return np.concatenate(out)


def calibrate_c(base: LatentKalmanNet, trajs: Sequence, device, quantile: float = 0.95,
                window: int = 0) -> float:
    """
    c = `quantile` of the innovations of the unweighted filter on held-out trajectories of the
    training policy.  For imq, c is the innovation norm at which an observation counts half
    (W^2 = 1/2); for threshold, innovations above c are rejected.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie in (0, 1)")
    return float(np.quantile(collect_innovations(base, trajs, device, window), quantile))


def innovation_quantiles(innov: np.ndarray, quantiles: Sequence[float]) -> list:
    """c for each quantile, from innovations already collected (one filter pass for a sweep)."""
    for q in quantiles:
        if not 0.0 < q < 1.0:
            raise ValueError("quantiles must lie in (0, 1)")
    return [float(np.quantile(innov, q)) for q in quantiles]


def metres(c: float) -> float:
    """A pure-x innovation of size c (normalised units) in metres."""
    return c * X_HALF
