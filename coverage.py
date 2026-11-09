"""
coverage.py
===========
Corrected likelihood for the CartPole particle filter (paper Sec. 4).

A state x is the pose (cart position x, pole angle theta) -- the part of the
state the learned likelihood l_theta reads.  States and images are labelled
out of distribution (OOD) relative to highest-density regions (HDRs) of the
training data, through a sigmoid of the log-density margin:

    z_x(x) = sigmoid( k_x [log tau_x - log p_train(x)] )     in [0, 1]
    z_y(y) = sigmoid( k_y [log tau_y - log q_train(y)] )
    tau_x, tau_y : delta_x / delta_y quantiles of log p_train / log q_train over
                   held-out data (z = 0.5 on the HDR boundary)
    k_x, k_y     : kappa_x / kappa_y divided by the std of the held-out log
                   densities, so kappa is in units of that spread (scale free)

With kappa = None the sigmoid becomes the paper's hard indicator
z = 1[p < tau].  The learned likelihood is replaced by paper eq. (11), the
label-weighted mix of the four cells of eq. (10):

    l_corr = (1-z_x)(1-z_y) l_theta(y|x)                + (1-z_x) z_y lbar(y)
           + z_x (1-z_y) (1-beta)/(1-alpha) l_theta(y|xbar(x)) + z_x z_y (beta/alpha) lbar(y)

    alpha    : rate of OOD images among held-out pairs with ID states
               (soft counts: sum (1-z_x) z_y / sum (1-z_x))
    beta     : hyper-parameter (rate of OOD images at OOD states; swept)
    lbar(y)  : mean of l_theta(y | x_n) over ID fit states, weighted by 1 - z_x
    xbar(x)  : x itself inside the HDR, else the nearest fit state inside the
               HDR in standardized coordinates

With hard labels and every state and image ID, the corrected likelihood equals
l_theta exactly, so the corrected filter reproduces the nominal one (same
random numbers) until the first OOD image or particle.  With soft labels every
particle carries a little of every cell, so this holds only approximately.

Estimators (paper "Approximations"):
    p_train : KDE on fit poses -- Gaussian kernel in x, von Mises kernel in
              theta (theta is periodic on [-pi, pi])
    q_train : KDE on the encoder features of fit images, after PCA whitening
              (isotropic Gaussian kernel in the whitened space)
    The training trajectories are split BY TRAJECTORY into a fit part (density
    estimates, lbar, xbar) and a held-out part H (thresholds, alpha).
    Each KDE bandwidth is a fixed number, "scott" (Scott's rule), or "cv":
    the rule-of-thumb value times the factor that maximises the log-likelihood
    of fit samples from trajectories that supply no KDE support points
    (consecutive frames of one trajectory are near-duplicates, so validating
    on the support trajectories would always pick the smallest bandwidth).
    For a deterministic training policy the poses lie close to a single curve,
    so "cv" drives the state bandwidth to the bottom of its range; "scott" is
    the default there.
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, Optional, Union

import numpy as np
import torch

from dpf import BOUNDS

_LOG_2PI = math.log(2.0 * math.pi)
X_MIN, X_MAX = (float(b) for b in BOUNDS["x"])
TH_MIN, TH_MAX = -math.pi, math.pi
BANDWIDTH_FACTORS = (0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0)   # x rule-of-thumb, for selection


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """Wrap angle(s) to [-pi, pi]."""
    return torch.atan2(torch.sin(a), torch.cos(a))


def _circ_std(theta: torch.Tensor) -> float:
    """Circular standard deviation sqrt(-2 ln R)."""
    R = float(torch.sqrt(torch.cos(theta).mean() ** 2 + torch.sin(theta).mean() ** 2))
    return math.sqrt(-2.0 * math.log(min(max(R, 1e-12), 1.0 - 1e-12)))


# ── kernel density estimates ───────────────────────────────────────────────

def _pose_kde_logp(q: torch.Tensor, support: torch.Tensor, hx: float, htheta: float,
                   chunk: int = 2048) -> torch.Tensor:
    """
    log of the 2-D product KDE at poses q (P, 2) = [x, theta]: Gaussian kernel
    (bandwidth hx) in x, von Mises kernel (concentration 1/htheta^2) in theta.
    """
    M = support.shape[0]
    kappa = 1.0 / htheta ** 2
    log_vm_norm = _LOG_2PI + math.log(float(torch.special.i0e(torch.tensor(kappa, dtype=torch.double)))) + kappa
    out = []
    for i in range(0, q.shape[0], chunk):
        qi = q[i:i + chunk]
        zx = -0.5 * ((qi[:, None, 0] - support[None, :, 0]) / hx) ** 2
        zt = kappa * torch.cos(qi[:, None, 1] - support[None, :, 1])
        out.append(torch.logsumexp(zx + zt, dim=1))
    lse = torch.cat(out) if out else q.new_zeros(0)
    return lse - math.log(M) - math.log(hx) - 0.5 * _LOG_2PI - log_vm_norm


def _iso_kde_logp(q: torch.Tensor, support: torch.Tensor, h: float,
                  chunk: int = 2048) -> torch.Tensor:
    """log of an isotropic d-dim Gaussian KDE (bandwidth h) at points q (P, d)."""
    M, d = support.shape
    out = []
    for i in range(0, q.shape[0], chunk):
        d2 = torch.cdist(q[i:i + chunk], support) ** 2
        out.append(torch.logsumexp(-0.5 * d2 / h ** 2, dim=1))
    lse = torch.cat(out) if out else q.new_zeros(0)
    return lse - math.log(M) - d * math.log(h) - 0.5 * d * _LOG_2PI


def _select_factor(logp_fn, val, label: str, verbose: bool) -> float:
    """Pick the bandwidth factor that maximises the mean log-likelihood of val."""
    scores = {f: float(logp_fn(val, f).mean()) for f in BANDWIDTH_FACTORS}
    best = max(scores, key=scores.get)
    if verbose:
        print(f"[coverage]   {label} bandwidth factor (validation-trajectory log-lik): "
              + "  ".join(f"{f:g}:{s:.2f}" for f, s in scores.items()) + f"  -> {best:g}")
    if best in (BANDWIDTH_FACTORS[0], BANDWIDTH_FACTORS[-1]):
        print(f"[coverage]   WARNING: {label} bandwidth factor at the edge of the search range")
    return best


# ── data ───────────────────────────────────────────────────────────────────

def manifest_files(split_manifest: str, which=("train_files",),
                   max_files: Optional[int] = None, seed: int = 0) -> list:
    """
    Existing absolute paths listed under `which` in a split manifest,
    optionally a random subset of at most max_files.
    """
    from dataset import _abs
    with open(split_manifest) as fh:
        m = json.load(fh)
    files = [_abs(p) for k in which for p in m.get(k, [])]
    files = [f for f in files if os.path.exists(f)]
    if max_files is not None and len(files) > max_files:
        files = sorted(random.Random(seed).sample(files, max_files))
    return files


@torch.no_grad()
def encode_files(dpf, files, device, batch: int = 512, verbose: bool = True):
    """
    Encode every frame of every trajectory file, one file at a time (images are
    never all in memory).  Returns poses (N, 2) [x, wrapped theta], encoder
    features (N, E), both float64 on the CPU, and the trajectory index of every
    frame (N,).
    """
    was_training = dpf.training
    dpf.eval()
    poses, encs, traj = [], [], []
    for i, f in enumerate(files):
        with np.load(f) as d:
            images = np.asarray(d["images"], dtype=np.float32)
            states = np.asarray(d["states"], dtype=np.float32)
        if images.ndim == 3:
            images = images[:, None]
        T = min(len(images), len(states))
        for j in range(0, T, batch):
            x = torch.from_numpy(images[j:min(j + batch, T)]).to(device)
            encs.append(dpf.encoder(x).double().cpu())
        p = torch.from_numpy(states[:T][:, (0, 2)]).double()
        p[:, 1] = wrap_angle(p[:, 1])
        poses.append(p)
        traj.append(torch.full((T,), i, dtype=torch.long))
        if verbose and (i + 1) % 200 == 0:
            print(f"[coverage]   encoded {i + 1}/{len(files)} trajectories")
    dpf.train(was_training)
    return torch.cat(poses), torch.cat(encs), torch.cat(traj)


# ── the model ──────────────────────────────────────────────────────────────

class CoverageModel:
    """Holds the fitted ID/OOD labellers and rates, and applies the correction."""

    def __init__(self, state: Dict) -> None:
        # files from the hard-label version lack these: treat them as hard labels
        state.setdefault("scale_x", None)
        state.setdefault("scale_y", None)
        state.setdefault("kappa_x", None)
        state.setdefault("kappa_y", None)
        if "ref_w" not in state:
            state["ref_w"] = torch.ones(state["ref_pose"].shape[0])
        self.state = state
        self._apply_state()
        # ablation switches (paper Sec. 5.2); not saved
        self.use_zx = True        # False: every state treated as ID
        self.use_zy = True        # False: every image treated as ID
        self.use_rates = True     # False: (1-beta)/(1-alpha) and beta/alpha replaced by 1

    # ── construction ───────────────────────────────────────────────────────

    def _apply_state(self) -> None:
        for k, v in self.state.items():
            setattr(self, k, v)

    def to(self, device) -> "CoverageModel":
        self.state = {k: (v.to(device) if torch.is_tensor(v) else v)
                      for k, v in self.state.items()}
        self._apply_state()
        return self

    def save(self, path: str) -> None:
        torch.save({k: (v.cpu() if torch.is_tensor(v) else v)
                    for k, v in self.state.items()}, path)

    @classmethod
    def load(cls, path: str, device) -> "CoverageModel":
        return cls(torch.load(path, map_location="cpu")).to(device)

    def set_beta(self, beta: float) -> None:
        """Replace the beta hyper-parameter (no refit needed)."""
        self.beta = float(beta)
        self.state["beta"] = self.beta

    @classmethod
    def fit_from_split(cls, dpf, split_manifest: str, cfg: dict, device,
                       seed: int = 0, verbose: bool = True) -> "CoverageModel":
        """
        Encode the training trajectories of a split, split them BY TRAJECTORY
        into fit / held-out parts and fit with hyper-parameters from
        cfg['coverage'].
        """
        cc = cfg.get("coverage", {}) or {}
        def bw(k, default):
            v = cc.get(k, default)
            v = default if v is None else v
            return v if isinstance(v, str) else float(v)
        max_files = cc.get("max_files")
        files = manifest_files(split_manifest, ("train_files",),
                               None if max_files is None else int(max_files), seed)
        files = sorted(files)
        random.Random(seed).shuffle(files)
        n_ho = max(1, int(round(float(cc.get("held_out_frac", 0.1)) * len(files))))
        if len(files) - n_ho < 1:
            raise RuntimeError(f"Need at least 2 training trajectories, found {len(files)}.")
        ho_files, fit_files = files[:n_ho], files[n_ho:]
        if verbose:
            print(f"[coverage] {len(fit_files)} fit + {len(ho_files)} held-out trajectories")
        fit_pose, fit_enc, fit_traj = encode_files(dpf, fit_files, device, verbose=verbose)
        ho_pose, ho_enc, _ = encode_files(dpf, ho_files, device, verbose=verbose)
        return cls.fit(
            fit_pose, fit_enc, ho_pose, ho_enc, device, fit_traj=fit_traj,
            delta_x=float(cc.get("delta_x", 0.05)),
            delta_y=float(cc.get("delta_y", 0.05)),
            beta=float(cc.get("beta", 0.5)),
            kappa_x=(None if cc.get("kappa_x") is None else float(cc["kappa_x"])),
            kappa_y=(None if cc.get("kappa_y") is None else float(cc["kappa_y"])),
            max_kde=int(cc.get("max_kde", 4000)),
            max_kde_image=int(cc.get("max_kde_image", cc.get("max_kde", 4000))),
            image_pca_dim=(None if cc.get("image_pca_dim") is None else int(cc["image_pca_dim"])),
            bandwidth_x=bw("bandwidth_x", "scott"),
            bandwidth_theta=bw("bandwidth_theta", "scott"),
            bandwidth_image=bw("bandwidth_image", "cv"),
            num_ref=int(cc.get("num_ref", 512)),
            max_nn=int(cc.get("max_nn", 20000)),
            seed=seed, verbose=verbose,
        )

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        fit_pose:  torch.Tensor,     # (N_fit, 2)  [x, theta]
        fit_enc:   torch.Tensor,     # (N_fit, E)  encoder features
        ho_pose:   torch.Tensor,     # (N_ho, 2)   held-out
        ho_enc:    torch.Tensor,     # (N_ho, E)
        device,
        *,
        fit_traj:        Optional[torch.Tensor] = None,   # (N_fit,) trajectory index
        delta_x:         float = 0.05,
        delta_y:         float = 0.05,
        beta:            float = 0.5,
        kappa_x:         Optional[float] = 3.0,   # None: hard labels
        kappa_y:         Optional[float] = 3.0,
        max_kde:         int   = 4000,
        max_kde_image:   int   = 4000,
        image_pca_dim:   Optional[int]   = 16,
        bandwidth_x:     Union[float, str] = "scott",   # number, "scott" or "cv"
        bandwidth_theta: Union[float, str] = "scott",
        bandwidth_image: Union[float, str] = "cv",
        num_ref:         int   = 512,
        max_nn:          int   = 20000,
        n_val:           int   = 5000,
        val_traj_frac:   float = 0.2,
        seed:            int   = 0,
        verbose:         bool  = True,
    ) -> "CoverageModel":
        g = torch.Generator().manual_seed(seed)
        dev = torch.device(device)
        f32 = torch.float32
        N_fit, E = fit_enc.shape

        # KDE support comes from one set of fit trajectories and bandwidth
        # validation samples from the others
        if fit_traj is None:
            fit_traj = torch.zeros(N_fit, dtype=torch.long)
        trajs = fit_traj.unique()
        n_vt = int(round(val_traj_frac * len(trajs))) if len(trajs) > 1 else 0
        val_trajs = trajs[torch.randperm(len(trajs), generator=g)[:n_vt]]
        is_val = torch.isin(fit_traj, val_trajs)
        sup_pool = torch.nonzero(~is_val).squeeze(1)
        val_pool = torch.nonzero(is_val).squeeze(1)
        pick = lambda pool, n: pool[torch.randperm(len(pool), generator=g)[:n]]

        # ── p_train: pose KDE ──────────────────────────────────────────────
        sup_idx, val_idx = pick(sup_pool, max_kde), pick(val_pool, n_val)
        sup = fit_pose[sup_idx].to(dev, f32)
        M = sup.shape[0]
        scott = M ** (-1.0 / 6.0)                     # Scott's factor, d = 2
        hx0 = max(1.06 * float(sup[:, 0].std()) * scott, 1e-3)
        ht0 = max(1.06 * _circ_std(sup[:, 1]) * scott, 1e-2)
        resolve = lambda bw, h0, f: (float(bw) if not isinstance(bw, str)
                                     else h0 * (f if bw == "cv" else 1.0))
        fac = 1.0
        if "cv" in (bandwidth_x, bandwidth_theta) and len(val_idx):
            val = fit_pose[val_idx].to(dev, f32)
            fac = _select_factor(
                lambda q, f: _pose_kde_logp(q, sup, resolve(bandwidth_x, hx0, f),
                                            resolve(bandwidth_theta, ht0, f)),
                val, "state", verbose)
        hx = resolve(bandwidth_x, hx0, fac)
        ht = resolve(bandwidth_theta, ht0, fac)
        state_logp = lambda q: _pose_kde_logp(q.to(dev, f32), sup, hx, ht).cpu()

        # ── q_train: image-feature KDE (PCA-whitened) ──────────────────────
        enc_mean = fit_enc.mean(0)
        d = fit_enc - enc_mean
        C = d.T @ d / max(N_fit - 1, 1)
        evals, evecs = torch.linalg.eigh(C)                  # ascending
        evals, evecs = evals.flip(0), evecs.flip(1)
        keep = int((evals > 1e-8 * float(evals[0])).sum())
        if image_pca_dim is not None:
            keep = min(keep, image_pca_dim)
        W = evecs[:, :keep] / evals[:keep].sqrt()            # (E, k) whitening map
        explained = float(evals[:keep].sum() / evals.clamp_min(0).sum())
        whiten = lambda e: ((e.to(dev, f32) - enc_mean.to(dev, f32)) @ W.to(dev, f32))

        sup_y = whiten(fit_enc[pick(sup_pool, max_kde_image)])
        val_y = whiten(fit_enc[pick(val_pool, n_val)])
        hy0 = sup_y.shape[0] ** (-1.0 / (keep + 4))           # Scott, unit-variance data
        fac_y = 1.0
        if bandwidth_image == "cv" and len(val_y):
            fac_y = _select_factor(lambda q, f: _iso_kde_logp(q, sup_y, f * hy0),
                                   val_y, "image", verbose)
        hy = resolve(bandwidth_image, hy0, fac_y)
        image_logq = lambda e: _iso_kde_logp(whiten(e), sup_y, hy).cpu()

        # ── HDR thresholds on the held-out part ────────────────────────────
        logp_ho = state_logp(ho_pose)
        logq_ho = image_logq(ho_enc)
        log_tau_x = float(torch.quantile(logp_ho.double()[:1_000_000], delta_x))
        log_tau_y = float(torch.quantile(logq_ho.double()[:1_000_000], delta_y))

        # ── sigmoid sharpness, in units of the held-out log-density spread ──
        std_logp = max(float(logp_ho.double().std()), 1e-6)
        std_logq = max(float(logq_ho.double().std()), 1e-6)
        scale_x = None if kappa_x is None else kappa_x / std_logp
        scale_y = None if kappa_y is None else kappa_y / std_logq

        # ── alpha on the held-out part (soft counts) ───────────────────────
        zx_ho = _ood_label(logp_ho, log_tau_x, scale_x).double()
        zy_ho = _ood_label(logq_ho, log_tau_y, scale_y).double()
        alpha_hat = float(((1 - zx_ho) * zy_ho).sum() / (1 - zx_ho).sum().clamp_min(1e-12))
        alpha = min(max(alpha_hat, 1e-4), 1 - 1e-4)

        # ── states inside the HDR: lbar reference and xbar bank ────────────
        logp_fit = state_logp(fit_pose)
        id_mask = logp_fit >= log_tau_x
        id_pose = fit_pose[id_mask]
        if len(id_pose) == 0:
            raise RuntimeError("No ID fit states; check delta_x.")
        id_perm = torch.randperm(len(id_pose), generator=g)
        ref_pose = id_pose[id_perm[:num_ref]]
        ref_w = 1 - _ood_label(logp_fit[id_mask][id_perm[:num_ref]], log_tau_x, scale_x)
        nn_bank = id_pose[id_perm[:max_nn]]
        std_x = float(fit_pose[:, 0].std())
        std_theta = _circ_std(fit_pose[:, 1])

        state = dict(
            # p_train
            kde_support=sup.cpu(), kde_hx=hx, kde_htheta=ht, log_tau_x=log_tau_x,
            scale_x=scale_x, kappa_x=kappa_x,
            # q_train
            enc_mean=enc_mean.to(f32), enc_whiten=W.to(f32), img_support=sup_y.cpu(),
            kde_hy=hy, log_tau_y=log_tau_y, image_pca_dim=keep,
            scale_y=scale_y, kappa_y=kappa_y,
            # rates
            alpha=alpha, alpha_hat=alpha_hat, beta=float(beta),
            # lbar and xbar
            ref_pose=ref_pose.to(f32), ref_w=ref_w.to(f32), nn_bank=nn_bank.to(f32),
            std_x=std_x, std_theta=std_theta,
            delta_x=delta_x, delta_y=delta_y,
        )
        model = cls(state).to(dev)
        tables = {"fit": model.label_table(fit_pose, fit_enc),
                  "held out": model.label_table(ho_pose, ho_enc)}
        model.state["label_tables"] = tables
        model.label_tables = tables

        if verbose:
            print(f"[coverage] {N_fit} fit + {len(ho_pose)} held-out time steps")
            print(f"[coverage]   state KDE: {M} support poses, h_x={hx:.4f} m  h_theta={ht:.4f} rad  "
                  f"log tau_x={log_tau_x:.3f} (delta_x={delta_x})")
            print(f"[coverage]   image KDE: {sup_y.shape[0]} support images, PCA {keep}/{E} dims "
                  f"({explained:.1%} variance), h_y={hy:.4f}  log tau_y={log_tau_y:.2f} (delta_y={delta_y})")
            print(f"[coverage]   labels: " + ("hard (kappa = None)" if scale_x is None else f"sigmoid kappa_x={kappa_x}")
                  + ", " + ("hard (kappa = None)" if scale_y is None else f"sigmoid kappa_y={kappa_y}")
                  + "   (counts below are soft sums when sigmoid)")
            print(f"[coverage]   alpha_hat={alpha_hat:.4f}  beta (hyper-parameter)={beta:.4f}  "
                  f"ID fit states={len(id_pose)}  xbar bank={len(nn_bank)}  lbar refs={len(ref_pose)}")
            print_label_tables(tables)
        return model

    # ── labels ─────────────────────────────────────────────────────────────

    def state_logdensity(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """log p_train at poses of any (matching) shape."""
        q = torch.stack([x.reshape(-1), wrap_angle(theta.reshape(-1))], -1).to(self.kde_support)
        return _pose_kde_logp(q, self.kde_support, self.kde_hx, self.kde_htheta).reshape(x.shape)

    def state_ood(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """z_x in [0, 1] (0 / 1 with hard labels): how far the pose is outside the HDR."""
        return _ood_label(self.state_logdensity(x, theta), self.log_tau_x, self.scale_x)

    def state_out_of_hdr(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Hard label: True where the pose is outside the (1 - delta_x) HDR."""
        return self.state_logdensity(x, theta) < self.log_tau_x

    def image_out_of_hdr(self, encoding: torch.Tensor) -> torch.Tensor:
        """Hard label: True where the image is outside the (1 - delta_y) HDR, (B,)."""
        return self.image_logdensity(encoding) < self.log_tau_y

    def image_logdensity(self, encoding: torch.Tensor) -> torch.Tensor:
        """log q_train (up to the whitening Jacobian) for encodings (B, E) -> (B,)."""
        f = (encoding.to(self.enc_mean) - self.enc_mean) @ self.enc_whiten
        return _iso_kde_logp(f, self.img_support, self.kde_hy)

    def image_ood(self, encoding: torch.Tensor) -> torch.Tensor:
        """z_y in [0, 1] (0 / 1 with hard labels) for encodings (B, E) -> (B,)."""
        return _ood_label(self.image_logdensity(encoding), self.log_tau_y, self.scale_y)

    def label_table(self, pose: torch.Tensor, enc: torch.Tensor, chunk: int = 65536) -> dict:
        """
        Counts and empirical alpha / beta of a labelled set (paper Table 1).
        With sigmoid labels the counts are sums of the soft labels.
        """
        zx, zy = [], []
        for i in range(0, len(pose), chunk):
            p = pose[i:i + chunk].to(self.kde_support)
            zx.append(self.state_ood(p[:, 0], p[:, 1]).cpu())
            zy.append(self.image_ood(enc[i:i + chunk].to(self.enc_mean)).cpu())
        zx, zy = torch.cat(zx).double(), torch.cat(zy).double()
        n_id, n_ood = float((1 - zx).sum()), float(zx.sum())
        return dict(n=len(zx), n_zx1=n_ood, n_zy1=float(zy.sum()),
                    n_zx1_zy1=float((zx * zy).sum()), n_zx0_zy1=float(((1 - zx) * zy).sum()),
                    alpha=float(((1 - zx) * zy).sum()) / max(n_id, 1e-12),
                    beta=(float((zx * zy).sum()) / n_ood) if n_ood > 0 else float("nan"))

    # ── pieces of the correction ───────────────────────────────────────────

    def nearest_id_state(self, x: torch.Tensor, theta: torch.Tensor, chunk: int = 1024):
        """xbar: nearest ID fit pose in standardized coordinates (theta wrapped)."""
        q = torch.stack([x.reshape(-1), theta.reshape(-1)], -1).to(self.nn_bank)
        bank = self.nn_bank
        idx = []
        for i in range(0, q.shape[0], chunk):
            qi = q[i:i + chunk]
            dx = (qi[:, None, 0] - bank[None, :, 0]) / self.std_x
            dt = wrap_angle(qi[:, None, 1] - bank[None, :, 1]) / self.std_theta
            idx.append((dx ** 2 + dt ** 2).argmin(1))
        nn = bank[torch.cat(idx)] if idx else bank[:0]
        return nn[:, 0].reshape(x.shape), nn[:, 1].reshape(x.shape)

    def xbar(self, x: torch.Tensor, theta: torch.Tensor):
        """xbar(x): x itself inside the HDR, else the nearest ID fit pose."""
        bx, bt = x.clone(), theta.clone()
        out = self.state_logdensity(x, theta) < self.log_tau_x
        if bool(out.any()):
            bx[out], bt[out] = self.nearest_id_state(x[out], theta[out])
        return bx, bt

    def reference_likelihood(self, encoding: torch.Tensor, likelihood_fn) -> torch.Tensor:
        """lbar(y): (1 - z_x)-weighted mean of l_theta(y | x_n) over ID reference poses -> (B, 1)."""
        B, E = encoding.shape
        M = self.ref_pose.shape[0]
        enc_flat = encoding.unsqueeze(1).expand(B, M, E).reshape(B * M, E)
        x_flat = self.ref_pose[:, 0].unsqueeze(0).expand(B, M).reshape(B * M)
        t_flat = self.ref_pose[:, 1].unsqueeze(0).expand(B, M).reshape(B * M)
        l = likelihood_fn(enc_flat, x_flat, t_flat).reshape(B, M)
        return (l * self.ref_w).sum(1, keepdim=True) / self.ref_w.sum().clamp_min(1e-12)

    # ── the corrected likelihood ───────────────────────────────────────────

    @torch.no_grad()
    def correct(
        self,
        encoding:      torch.Tensor,   # (B, E)
        x:             torch.Tensor,   # (B, N) particle cart positions
        theta:         torch.Tensor,   # (B, N) particle pole angles
        liks:          torch.Tensor,   # (B, N) learned likelihood l_theta(y|x)
        likelihood_fn,                 # (enc_flat, x_flat, theta_flat) -> (K, 1),
                                       # e.g. DifferentiableParticleFilter.likelihood_xtheta
        zx:   Optional[torch.Tensor] = None,   # (B, N) precomputed state labels
        xbar: Optional[tuple] = None,          # precomputed self.xbar(x, theta), each (B, N)
    ) -> torch.Tensor:                 # (B, N) corrected likelihood (paper eq. 11)
        B, N = liks.shape
        if zx is None:
            logd = self.state_logdensity(x, theta)
            zx = _ood_label(logd, self.log_tau_x, self.scale_x)
            outside = logd < self.log_tau_x                  # xbar(x) != x here
        else:
            outside = (xbar[0] != x) | (xbar[1] != theta) if xbar is not None else zx > 0
        zx = zx.to(liks)
        zy = self.image_ood(encoding).to(liks).unsqueeze(1).expand(B, N)
        if not self.use_zx:
            zx = torch.zeros_like(zx)
        if not self.use_zy:
            zy = torch.zeros_like(zy)
        if self.use_rates:
            a = (1.0 - self.beta) / (1.0 - self.alpha)
            r = self.beta / self.alpha
        else:
            a = r = 1.0

        # l_theta at xbar(x): equal to liks inside the HDR, recomputed outside it
        l_xbar = liks.clone()
        m = outside & (zx * (1 - zy) > 0)
        if bool(m.any()):
            if xbar is None:
                bx, bt = self.nearest_id_state(x[m], theta[m])
            else:
                bx, bt = xbar[0][m], xbar[1][m]
            b_idx = torch.arange(B, device=liks.device).unsqueeze(1).expand(B, N)[m]
            l_xbar[m] = likelihood_fn(encoding[b_idx], bx, bt).reshape(-1).to(liks)

        out = (1 - zx) * (1 - zy) * liks + a * zx * (1 - zy) * l_xbar
        if bool((zy > 0).any()):
            lbar = self.reference_likelihood(encoding, likelihood_fn).to(liks)   # (B, 1)
            out = out + ((1 - zx) + r * zx) * zy * lbar
        return out


def _ood_label(logd: torch.Tensor, log_tau: float, scale: Optional[float]) -> torch.Tensor:
    """OOD label from a log density: hard 1[logd < log_tau] if scale is None, else a sigmoid."""
    if scale is None:
        return (logd < log_tau).to(logd.dtype if logd.is_floating_point() else torch.float32)
    return torch.sigmoid(scale * (log_tau - logd))


def print_label_tables(tables: Dict[str, dict]) -> None:
    """Print label counts and empirical alpha / beta (paper Table 1 layout)."""
    print(f"  {'data':<20}{'n':>9}{'n(Zx=1)':>10}{'n(Zy=1)':>10}{'n(Zx=1,Zy=1)':>14}"
          f"{'n(Zx=0,Zy=1)':>14}{'alpha':>9}{'beta':>9}")
    for name, t in tables.items():
        print(f"  {name:<20}{t['n']:>9}{t['n_zx1']:>10.0f}{t['n_zy1']:>10.0f}{t['n_zx1_zy1']:>14.0f}"
              f"{t['n_zx0_zy1']:>14.0f}{t['alpha']:>9.4f}{t['beta']:>9.4f}")
