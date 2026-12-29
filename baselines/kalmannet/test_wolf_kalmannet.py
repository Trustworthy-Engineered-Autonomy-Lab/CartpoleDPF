"""
Tests for wolf_kalmannet.py (CartPole).  Run from the project root:

    python baselines/kalmannet/test_wolf_kalmannet.py        (or: pytest baselines/kalmannet/test_wolf_kalmannet.py)

Uses randomly initialised networks and synthetic latents: the checks are about the algebra and the
plumbing (identity with the base model at W = 1, the WoLF gain formula against an explicit Kalman
filter with the linearised h, bounded influence, the hook leaving no trace), not about accuracy on
the real data.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # project root

from baselines.common import X_HALF                                               # noqa: E402
from baselines.kalmannet.dynamics import h_normalized                             # noqa: E402
from baselines.kalmannet.kalmannet_nn import KalmanNetGain                        # noqa: E402
from baselines.kalmannet.latent_encoder import LatentEncoder                      # noqa: E402
from baselines.kalmannet.latent_kalmannet import LatentKalmanNet                  # noqa: E402
from baselines.kalmannet.wolf_kalmannet import (WoLFLatentKalmanNet, calibrate_c,  # noqa: E402
                                                collect_innovations, h_jacobian,
                                                innovation_quantiles, wolf_gain,
                                                wolf_weight_sq)

IMG = 84


def _model(feature_norm="l2", project=False, seed=0):
    torch.manual_seed(seed)
    return LatentKalmanNet(LatentEncoder(), KalmanNetGain(feature_norm=feature_norm),
                           project=project).eval()


def _latents(B=2, T=14, seed=1):
    """Latents of a slowly moving pose: y = [x_n, sin(pi th_n), cos(pi th_n)] + small noise."""
    g = torch.Generator().manual_seed(seed)
    xn = (0.02 * torch.cumsum(torch.randn(B, T, generator=g), dim=1)).clamp(-0.5, 0.5)
    thn = (0.01 * torch.cumsum(torch.randn(B, T, generator=g), dim=1)).clamp(-0.2, 0.2)
    s = torch.stack([xn, torch.zeros_like(xn), thn, torch.zeros_like(xn)], -1)
    y = h_normalized(s) + 0.005 * torch.randn(B, T, 3, generator=g)
    a = torch.randint(0, 2, (B, T), generator=g).float()
    return y, a


# ── weights ────────────────────────────────────────────────────────────────

def test_weights():
    d = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 1.8, 2.4]])     # norms 0, 0.3, 3
    w2 = wolf_weight_sq(d, c=0.3, kind="imq")
    assert torch.allclose(w2, torch.tensor([1.0, 0.5, 1.0 / (1.0 + 100.0)]))
    assert torch.equal(wolf_weight_sq(d, 0.3, "threshold"), torch.tensor([1.0, 1.0, 0.0]))
    assert torch.equal(wolf_weight_sq(d, math.inf, "imq"), torch.ones(3))
    assert torch.equal(wolf_weight_sq(d, math.inf, "threshold"), torch.ones(3))


def test_jacobian():
    torch.manual_seed(0)
    s = torch.randn(5, 4, dtype=torch.float64)
    J = torch.autograd.functional.jacobian(lambda z: h_normalized(z).sum(0), s).permute(1, 0, 2)
    assert torch.allclose(h_jacobian(s), J)


# ── the gain identity ──────────────────────────────────────────────────────

def test_gain_matches_explicit_wolf_kalman_filter():
    """K_w from (K, H, W) alone == WoLF's own Kalman update with an explicit (Sigma, R), n = 3."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(300):
        A = rng.normal(size=(4, 4))
        Sigma = A @ A.T + 0.05 * np.eye(4)                    # prior covariance
        B_ = rng.normal(size=(3, 3))
        R = B_ @ B_.T + float(rng.uniform(0.02, 1.0)) * np.eye(3)     # measurement covariance
        w = float(rng.uniform(0.02, 1.0))
        s = torch.tensor(rng.normal(size=(1, 4)))
        H = h_jacobian(s)[0].numpy()                          # linearised h (rank 2)
        S = H @ Sigma @ H.T + R
        K = Sigma @ H.T @ np.linalg.inv(S)                    # the quantity KalmanNet learns
        if np.abs(np.linalg.eigvals(H @ K)).max() >= 1 - 1e-3:
            continue                                          # outside the safeguard's exact range
        K_cov = Sigma @ H.T @ np.linalg.inv(H @ Sigma @ H.T + R / w ** 2)           # R -> R / w^2
        Sig_t = np.linalg.inv(np.linalg.inv(Sigma) + w ** 2 * H.T @ np.linalg.inv(R) @ H)
        K_inf = w ** 2 * Sig_t @ H.T @ np.linalg.inv(R)       # information form (paper, Alg. 1)
        assert np.allclose(K_cov, K_inf)

        Kw = wolf_gain(torch.tensor(K)[None], torch.tensor([w ** 2], dtype=torch.float64),
                       torch.tensor(H)[None], "exact")[0].numpy()
        assert np.allclose(Kw, K_cov, atol=1e-9), (Kw, K_cov)
        checked += 1
    assert checked > 200


def test_gain_properties():
    torch.manual_seed(0)
    K = torch.randn(500, 4, 3) * 3.0                          # includes rho(HK) far above 1
    H = h_jacobian(torch.randn(500, 4))
    w2 = torch.rand(500)
    for mode in ("exact", "simple"):
        Kw = wolf_gain(K, w2, H, mode)
        assert torch.isfinite(Kw).all(), mode
        assert torch.equal(wolf_gain(K, torch.ones(500), H, mode), K)                  # W = 1 -> K
        assert torch.equal(wolf_gain(K, torch.zeros(500), H, mode), torch.zeros_like(K))   # W = 0 -> 0
    # with the cap, every eigenvalue of the reweighting factor W^2 [I - (1 - W^2) G']^-1 is in the unit disk
    G = H @ K
    rho = torch.linalg.eigvals(G).abs().amax(-1)
    Gc = G * ((1 - 1e-3) / rho.clamp_min(1 - 1e-3))[:, None, None]
    phi = w2[:, None, None] * torch.linalg.inv(torch.eye(3) - (1 - w2)[:, None, None] * Gc)
    assert (torch.linalg.eigvals(phi).abs() <= 1 + 1e-5).all()


# ── the filter ─────────────────────────────────────────────────────────────

def test_identity_with_base_model_when_unweighted():
    for project in (False, True):
        base = _model(project=project)
        obs = torch.rand(3, 7, 1, IMG, IMG)
        act = torch.randint(0, 2, (3, 7)).float()
        with torch.no_grad():
            x0, y0 = base(obs, act)
            for sp in ("weighted", "raw"):
                for gm in ("exact", "simple"):
                    for kind in ("imq", "threshold"):
                        x1, y1 = WoLFLatentKalmanNet(base, c=math.inf, weight=kind, gain_mode=gm,
                                                     sigma_path=sp)(obs, act)
                        assert torch.equal(x0, x1) and torch.equal(y0, y1), (project, sp, gm, kind)


def test_no_trace_left_on_base_model():
    base = _model()
    y, a = _latents()
    obs = torch.rand(2, 6, 1, IMG, IMG)
    act = torch.randint(0, 2, (2, 6)).float()
    with torch.no_grad():
        before = base(obs, act)[0]
        WoLFLatentKalmanNet(base, c=0.05).filter_latent(y, a)
        assert len(base.knet.FC3._forward_pre_hooks) == 0
        assert torch.equal(base(obs, act)[0], before)


def test_bounded_influence_of_one_outlier():
    """One outlier of size A in the x latent at t = 5: KalmanNet moves linearly in A, WoLF stays bounded."""
    base = _model(feature_norm="l2", project=False)       # no clamp, so the plain filter's growth is visible
    y, a = _latents(B=1, T=12)
    t0, c = 5, 0.1
    sizes = [0.1, 1.0, 10.0, 100.0, 1000.0]

    def jump(model, A):
        y_out = y.clone()
        y_out[:, t0, 0] += A
        with torch.no_grad():
            return float((model.filter_latent(y_out, a) - model.filter_latent(y, a))[0, t0, 0].abs()) / X_HALF

    plain = WoLFLatentKalmanNet(base, c=math.inf)          # c = inf -> ordinary KalmanNet
    imq = WoLFLatentKalmanNet(base, c=c, weight="imq")
    thr = WoLFLatentKalmanNet(base, c=c, weight="threshold")
    j_plain = [jump(plain, A) for A in sizes]
    j_imq = [jump(imq, A) for A in sizes]
    j_thr = [jump(thr, A) for A in sizes]

    # Measured against the same filter on clean data, so a fully rejected outlier still shows a
    # small "floor": the legitimate update that was skipped at that step.
    assert j_plain[-1] > 50 * j_plain[1], j_plain                   # unbounded (linear) growth
    assert max(j_imq) < 1e-2 * j_plain[-1], (j_imq, j_plain)        # bounded influence
    assert max(j_thr) < 1e-2 * j_plain[-1], (j_thr, j_plain)
    floor = j_thr[-1]
    assert max(abs(j - floor) for j in j_thr[1:]) < 1e-6            # constant once rejected
    # IMQ: the influence redescends (W^2 A ~ c^2 / A) towards IMQ's own floor (its clean update at
    # t0 is already slightly down-weighted, so that floor differs from the threshold filter's)
    assert j_imq[-1] <= j_imq[2] <= j_imq[1], j_imq
    print("  jump of the x estimate at the outlier step (normalised units):")
    for A, p, i, t in zip(sizes, j_plain, j_imq, j_thr):
        print(f"    A={A:>7}: KalmanNet {p:10.4f}   WoLF-IMQ {i:8.4f}   WoLF-threshold {t:8.4f}")


def test_sigma_path_changes_only_what_follows():
    base = _model(feature_norm="none")
    y, a = _latents(B=1, T=12)
    t0 = 5
    with torch.no_grad():
        probe = WoLFLatentKalmanNet(base, c=math.inf)
        probe.filter_latent(y, a)
        c = 1.5 * float(probe.last_innov[0, :t0 + 1].max()) + 1e-3   # above every clean innovation up to t0
    assert c < 2.0, c
    y = y.clone()
    y[:, t0, 0] += 50.0
    with torch.no_grad():
        xw = WoLFLatentKalmanNet(base, c=c, weight="threshold", sigma_path="weighted").filter_latent(y, a)
        xr = WoLFLatentKalmanNet(base, c=c, weight="threshold", sigma_path="raw").filter_latent(y, a)
    assert torch.equal(xw[:, :t0 + 1], xr[:, :t0 + 1])    # identical up to and including the outlier step
    assert not torch.equal(xw[:, t0 + 1:], xr[:, t0 + 1:])   # the covariance tracker differs afterwards


def test_diagnostics_and_calibration():
    base = _model()
    rng = np.random.default_rng(0)
    trajs = [(rng.random((9, 1, IMG, IMG), dtype=np.float32), None,
              rng.integers(0, 2, size=9).astype(np.float32)) for _ in range(4)]
    d = collect_innovations(base, trajs, "cpu")
    assert d.shape == (4 * 8,) and (d >= 0).all()
    c = calibrate_c(base, trajs, "cpu", quantile=0.9)
    assert abs(float(np.mean(d <= c)) - 0.9) < 0.05
    assert innovation_quantiles(d, [0.9])[0] == c
    dw = collect_innovations(base, trajs, "cpu", window=4)          # 3 + 3 + 0 innovations per traj
    assert dw.shape == (4 * (3 + 3),)
    wolf = WoLFLatentKalmanNet(base, c=c)
    with torch.no_grad():
        wolf(torch.from_numpy(trajs[0][0])[None], torch.from_numpy(trajs[0][2])[None])
    assert wolf.last_w2.shape == (1, 9) and wolf.last_w2[0, 0] == 1.0
    assert ((wolf.last_w2 > 0) & (wolf.last_w2 <= 1)).all()
    assert wolf.last_gain.shape == wolf.last_gain_raw.shape == (1, 9)
    assert torch.isfinite(wolf.last_gain).all()
    unweighted = WoLFLatentKalmanNet(base, c=math.inf)
    with torch.no_grad():
        unweighted(torch.from_numpy(trajs[0][0])[None], torch.from_numpy(trajs[0][2])[None])
    assert torch.equal(unweighted.last_gain, unweighted.last_gain_raw)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
