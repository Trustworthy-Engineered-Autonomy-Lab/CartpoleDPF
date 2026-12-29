"""
coverage.py
===========
Corrected likelihood for the CartPole particle filter (paper Sec. 4).

A state x is the pose (cart position x, pole angle theta) -- the part of the
state the learned likelihood l_theta reads.  States and images are labelled
out of distribution (OOD) relative to highest-density regions (HDRs) of the
training data (1 = OOD, 0 = ID):

    z_x(x) = 1[ p_train(x) < tau_x ]        z_y(y) = 1[ q_train(y) < tau_y ]
    tau_x, tau_y : delta_x / delta_y quantiles of log p_train / log q_train over
                   held-out data

Soft labels (kappa_x / kappa_y)
    kappa = None      hard:     z = 1[p < tau]
    kappa = <number>  sigmoid:  z = sigmoid(-kappa/std(log p) * (log p - log tau))
                      (kappa in units of the spread of the held-out log densities)
    kappa = "ratio"   ratio:    z = 1 - min(1, p / tau)
                      (0 inside the HDR, continuous at tau, no sharpness parameter)
With soft labels z_x and z_y are weights in [0, 1] that blend the four cells.

Corrected likelihood (four-case table, paper eqs. 10-11)

                   |  ID image                 |  OOD image
    ---------------+---------------------------+-------------------
    ID state       |  l_theta(y | x)           |  lbar(y)
    OOD state      |  (1-beta)/(1-alpha) lbar(y) |  beta/alpha lbar(y)

    l_corr(y|x) = (1-z_x)(1-z_y) l_theta(y|x) + (1-z_x) z_y lbar(y)
                + z_x (1-z_y) (1-beta)/(1-alpha) lbar(y) + z_x z_y beta/alpha lbar(y)

    alpha    : rate of OOD images among held-out pairs with ID states
               (soft counts: sum (1-z_x) z_y / sum (1-z_x))
    beta     : hyper-parameter (rate of OOD images at OOD states; swept)
    lbar(y)  : mean of l_theta(y | x_n) over ID fit states, weighted by 1 - z_x

With hard labels and every state and image ID, the corrected likelihood equals
l_theta exactly, so the corrected filter reproduces the nominal one (same
random numbers) until the first OOD image or particle.  With soft labels every
particle carries a little of every cell, so this holds only approximately.

Estimators (paper "Approximations"):
    p_train : KDE on fit poses -- Gaussian kernel in x, von Mises kernel in
              theta (theta is periodic on [-pi, pi])
    q_train : KDE on the encoder features of fit images, after PCA whitening
              (isotropic Gaussian kernel in the whitened space)
    Fit part (density estimates, lbar): the train_files of the training split.
    Held-out part H (thresholds, alpha): the test_files of the training split
    (coverage.held_out_source = "test", default; "train" = the old split of the
    train_files BY TRAJECTORY with held_out_frac).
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
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from dpf import BOUNDS

_LOG_2PI = math.log(2.0 * math.pi)
X_MIN, X_MAX = (float(b) for b in BOUNDS["x"])
TH_MIN, TH_MAX = -math.pi, math.pi
BANDWIDTH_FACTORS = (0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0)   # x rule-of-thumb, for selection

Kappa = Optional[Union[float, str]]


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


def config_beta(cfg: dict, cov: Optional["CoverageModel"] = None) -> float:
    """
    beta to filter with: cfg['coverage']['beta'] (a hyperparameter; changing it needs no refit),
    else the value stored in the coverage model, else 0.5.
    """
    b = (cfg.get("coverage", {}) or {}).get("beta")
    if b is not None:
        return float(b)
    return float(cov.beta) if cov is not None else 0.5


def beta_note(beta: float, cov: "CoverageModel", stored: Optional[float] = None) -> str:
    """One-line description of the beta in use (vs the value `stored` in the coverage file, alpha,
    beta <= alpha warning)."""
    stored = float(cov.beta if stored is None else stored)
    msg = f"beta = {beta:g}"
    if abs(stored - beta) > 1e-12:
        msg += f" (coverage file was fitted with beta = {stored:g}; beta needs no refit)"
    if beta <= cov.alpha:
        msg += f"  WARNING: beta <= alpha = {cov.alpha:.4f}, novelty uninformative"
    return msg


HELD_OUT_SOURCES = ("test", "train")


def held_out_source(cfg: dict) -> str:
    src = str((cfg.get("coverage", {}) or {}).get("held_out_source", "test")).lower()
    if src not in HELD_OUT_SOURCES:
        raise ValueError(f"coverage.held_out_source must be one of {HELD_OUT_SOURCES}, got {src!r}")
    return src


def encode_split(dpf, split_manifest: str, cfg: dict, device, seed: int = 0,
                 verbose: bool = True) -> dict:
    """
    The coverage-fitting data of a split, each part encoded once.
    Returns {"fit": (pose, enc, traj), "held_out": (pose, enc, traj), "info": dict}.

    cfg['coverage']['held_out_source'] (default "test"):
      "test"   fit part = the split's train_files (all, or a random cfg max_files subset);
               held-out part = the split's test_files (all, or a random cfg max_held_out subset).
               The test trajectories of the training policy were not trained on, so they are
               held out from the DPF as well as from the KDEs.
      "train"  (old behaviour) the train_files, shuffled with `seed`, split BY TRAJECTORY into
               a fit part and a held-out part of cfg held_out_frac.
    """
    cc = cfg.get("coverage", {}) or {}
    src = held_out_source(cfg)
    max_files = cc.get("max_files")
    files = sorted(manifest_files(split_manifest, ("train_files",),
                                  None if max_files is None else int(max_files), seed))
    if src == "test":
        max_ho = cc.get("max_held_out")
        ho_files = sorted(manifest_files(split_manifest, ("test_files",),
                                         None if max_ho is None else int(max_ho), seed))
        fit_files = files
        overlap = set(ho_files) & set(fit_files)
        if overlap:
            raise RuntimeError(f"{split_manifest}: {len(overlap)} files are in both train_files and test_files")
        if not ho_files:
            raise RuntimeError(f"{split_manifest}: no readable test_files for the held-out part")
        if not fit_files:
            raise RuntimeError(f"{split_manifest}: no readable train_files for the fit part")
    else:
        random.Random(seed).shuffle(files)
        n_ho = max(1, int(round(float(cc.get("held_out_frac", 0.1)) * len(files))))
        if len(files) - n_ho < 1:
            raise RuntimeError(f"Need at least 2 training trajectories, found {len(files)}.")
        ho_files, fit_files = files[:n_ho], files[n_ho:]
    if verbose:
        print(f"[coverage] fit: {len(fit_files)} train_files | held-out: {len(ho_files)} "
              f"{'test_files' if src == 'test' else 'train_files (held_out_frac)'}")
    info = dict(held_out_source=src, n_fit_traj=len(fit_files), n_held_out_traj=len(ho_files))
    return {"fit": encode_files(dpf, fit_files, device, verbose=verbose),
            "held_out": encode_files(dpf, ho_files, device, verbose=verbose),
            "info": info}


def fit_kwargs(cfg: dict) -> dict:
    """Keyword arguments of CoverageModel.fit from cfg['coverage'] (everything but the data and seed)."""
    cc = cfg.get("coverage", {}) or {}
    def bw(k, default):
        v = cc.get(k, default)
        v = default if v is None else v
        return v if isinstance(v, str) else float(v)
    return dict(
        delta_x=float(cc.get("delta_x", 0.05)),
        delta_y=float(cc.get("delta_y", 0.05)),
        beta=float(cc.get("beta", 0.5)),
        kappa_x=cc.get("kappa_x"),
        kappa_y=cc.get("kappa_y"),
        max_kde=int(cc.get("max_kde", 4000)),
        max_kde_image=int(cc.get("max_kde_image", cc.get("max_kde", 4000))),
        image_pca_dim=(None if cc.get("image_pca_dim") is None else int(cc["image_pca_dim"])),
        bandwidth_x=bw("bandwidth_x", "scott"),
        bandwidth_theta=bw("bandwidth_theta", "scott"),
        bandwidth_image=bw("bandwidth_image", "cv"),
        num_ref=int(cc.get("num_ref", 512)),
    )


# ── the model ──────────────────────────────────────────────────────────────

class CoverageModel:
    """Holds the fitted ID/OOD labellers and rates, and applies the correction."""

    def __init__(self, state: Dict) -> None:
        # files from the hard-label version lack these: treat them as hard labels
        state.setdefault("scale_x", None)
        state.setdefault("scale_y", None)
        state.setdefault("kappa_x", None)
        state.setdefault("kappa_y", None)
        # files saved before the 'ratio' mode existed: infer the mode from the scale
        state.setdefault("mode_x", "hard" if state["scale_x"] is None else "sigmoid")
        state.setdefault("mode_y", "hard" if state["scale_y"] is None else "sigmoid")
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
        Encode a split's fit trajectories (train_files) and held-out trajectories
        (test_files by default; see encode_split) and fit with hyper-parameters from
        cfg['coverage'].
        """
        data = encode_split(dpf, split_manifest, cfg, device, seed, verbose)
        fit_pose, fit_enc, fit_traj = data["fit"]
        ho_pose, ho_enc, _ = data["held_out"]
        cov = cls.fit(fit_pose, fit_enc, ho_pose, ho_enc, device, fit_traj=fit_traj,
                      **fit_kwargs(cfg), seed=seed, verbose=verbose)
        cov.state.update(data["info"])          # recorded so stale files can be detected
        return cov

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
        kappa_x:         Kappa = None,   # None: hard | number: sigmoid | "ratio": 1 - min(1, p/tau)
        kappa_y:         Kappa = None,
        max_kde:         int   = 4000,
        max_kde_image:   int   = 4000,
        image_pca_dim:   Optional[int]   = 16,
        bandwidth_x:     Union[float, str] = "scott",   # number, "scott" or "cv"
        bandwidth_theta: Union[float, str] = "scott",
        bandwidth_image: Union[float, str] = "cv",
        num_ref:         int   = 512,
        n_val:           int   = 5000,
        val_traj_frac:   float = 0.2,
        seed:            int   = 0,
        verbose:         bool  = True,
    ) -> "CoverageModel":
        mode_x, kx = _parse_kappa(kappa_x)
        mode_y, ky = _parse_kappa(kappa_y)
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
        scale_x = None if kx is None else kx / std_logp
        scale_y = None if ky is None else ky / std_logq

        # ── alpha on the held-out part (soft counts) ───────────────────────
        zx_ho = _ood_label(logp_ho, log_tau_x, scale_x, mode_x).double()
        zy_ho = _ood_label(logq_ho, log_tau_y, scale_y, mode_y).double()
        alpha_hat = float(((1 - zx_ho) * zy_ho).sum() / (1 - zx_ho).sum().clamp_min(1e-12))
        alpha = min(max(alpha_hat, 1e-4), 1 - 1e-4)

        # ── states inside the HDR: reference states of lbar ─────────────────
        logp_fit = state_logp(fit_pose)
        id_mask = logp_fit >= log_tau_x
        id_pose = fit_pose[id_mask]
        if len(id_pose) == 0:
            raise RuntimeError("No ID fit states; check delta_x.")
        id_perm = torch.randperm(len(id_pose), generator=g)
        ref_pose = id_pose[id_perm[:num_ref]]
        ref_w = 1 - _ood_label(logp_fit[id_mask][id_perm[:num_ref]], log_tau_x, scale_x, mode_x)

        state = dict(
            # p_train
            kde_support=sup.cpu(), kde_hx=hx, kde_htheta=ht, log_tau_x=log_tau_x,
            scale_x=scale_x, kappa_x=kappa_x, mode_x=mode_x,
            # q_train
            enc_mean=enc_mean.to(f32), enc_whiten=W.to(f32), img_support=sup_y.cpu(),
            kde_hy=hy, log_tau_y=log_tau_y, image_pca_dim=keep,
            scale_y=scale_y, kappa_y=kappa_y, mode_y=mode_y,
            # rates
            alpha=alpha, alpha_hat=alpha_hat, beta=float(beta),
            # lbar
            ref_pose=ref_pose.to(f32), ref_w=ref_w.to(f32),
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
            print(f"[coverage]   labels: z_x {_mode_str(mode_x, kappa_x)}, z_y {_mode_str(mode_y, kappa_y)}"
                  + ("   (counts below are soft sums)" if (mode_x, mode_y) != ("hard", "hard") else ""))
            if mode_y == "ratio":
                below = logq_ho < log_tau_y
                if bool(below.any()):
                    med = float(torch.median(zy_ho[below]))
                    print(f"[coverage]   ratio mode: median z_y over held-out images below tau_y = "
                          f"{med:.4f} (~1 => effectively hard in the image-feature space)")
            print(f"[coverage]   alpha_hat={alpha_hat:.4f}  beta (hyper-parameter)={beta:.4f}"
                  + ("  (WARNING: beta <= alpha, novelty uninformative)" if beta <= alpha else "")
                  + f"  ID fit states={len(id_pose)}  lbar refs={len(ref_pose)}")
            print_label_tables(tables)
        return model

    # ── labels ─────────────────────────────────────────────────────────────

    def state_logdensity(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """log p_train at poses of any (matching) shape."""
        q = torch.stack([x.reshape(-1), wrap_angle(theta.reshape(-1))], -1).to(self.kde_support)
        return _pose_kde_logp(q, self.kde_support, self.kde_hx, self.kde_htheta).reshape(x.shape)

    def state_ood(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """z_x in [0, 1] (0 / 1 with hard labels) for poses of any (matching) shape."""
        return _ood_label(self.state_logdensity(x, theta), self.log_tau_x, self.scale_x, self.mode_x)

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
        return _ood_label(self.image_logdensity(encoding), self.log_tau_y, self.scale_y, self.mode_y)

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
    ) -> torch.Tensor:                 # (B, N) corrected likelihood (paper eq. 11)
        B, N = liks.shape
        zx = (self.state_ood(x, theta) if zx is None else zx).to(liks)
        zy = self.image_ood(encoding).to(liks).unsqueeze(1)             # (B, 1)
        if not self.use_zx:
            zx = torch.zeros_like(zx)
        if not self.use_zy:
            zy = torch.zeros_like(zy)
        # ID state and ID image everywhere: l_corr = l_theta (skip the lbar evaluations)
        if not (bool((zx > 0).any()) or bool((zy > 0).any())):
            return liks
        if self.use_rates:
            a = (1.0 - self.beta) / (1.0 - self.alpha)
            r = self.beta / self.alpha
        else:
            a = r = 1.0
        lbar = self.reference_likelihood(encoding, likelihood_fn).to(liks)   # (B, 1)
        return combine_likelihoods(zx, zy, liks, lbar, a, r)


def combine_likelihoods(
    z_x:  torch.Tensor,    # (B, N)  OOD label of each particle
    z_y:  torch.Tensor,    # (B, 1)  OOD label of the image
    liks: torch.Tensor,    # (B, N)  l_theta(y | x)
    lbar: torch.Tensor,    # (B, 1)  lbar(y)
    a:    float,           # (1 - beta) / (1 - alpha)   OOD state, ID image
    r:    float,           # beta / alpha               OOD state, OOD image
) -> torch.Tensor:         # (B, N)
    """The four-case table of the corrected likelihood (labels may be soft)."""
    return ((1.0 - z_x) * (1.0 - z_y) * liks
            + ((1.0 - z_x) * z_y + z_x * (1.0 - z_y) * a + z_x * z_y * r) * lbar)


def _parse_kappa(kappa: Kappa) -> Tuple[str, Optional[float]]:
    """kappa -> (mode, sharpness).  mode in {'hard', 'sigmoid', 'ratio'}."""
    if kappa is None:
        return "hard", None
    if isinstance(kappa, str):
        k = kappa.strip().lower()
        if k == "ratio":
            return "ratio", None
        if k in ("none", "null", "hard"):
            return "hard", None
        try:
            return "sigmoid", float(k)
        except ValueError:
            raise ValueError(f"kappa must be null, a number or 'ratio', got {kappa!r}") from None
    return "sigmoid", float(kappa)


def _mode_str(mode: str, kappa) -> str:
    return {"hard": "hard", "ratio": "ratio 1 - min(1, p/tau)"}.get(mode, f"sigmoid kappa={kappa}")


def _ood_label(logd: torch.Tensor, log_tau: float, scale: Optional[float],
               mode: str = "hard") -> torch.Tensor:
    """
    OOD label z (1 = OOD) from a log density and the log threshold.
        hard    : 1[logd < log_tau]
        sigmoid : sigmoid(scale * (log_tau - logd))
        ratio   : 1 - min(1, exp(logd - log_tau)) = 1 - min(1, density / tau)
    """
    if mode == "ratio":
        return 1.0 - (logd - log_tau).clamp(max=0.0).exp()
    if mode == "sigmoid" and scale is not None:
        return torch.sigmoid(scale * (log_tau - logd))
    return (logd < log_tau).to(logd.dtype if logd.is_floating_point() else torch.float32)


def print_label_tables(tables: Dict[str, dict]) -> None:
    """Print label counts and empirical alpha / beta (paper Table 1 layout)."""
    print(f"  {'data':<20}{'n':>9}{'n(Zx=1)':>10}{'n(Zy=1)':>10}{'n(Zx=1,Zy=1)':>14}"
          f"{'n(Zx=0,Zy=1)':>14}{'alpha':>9}{'beta':>9}")
    for name, t in tables.items():
        print(f"  {name:<20}{t['n']:>9}{t['n_zx1']:>10.0f}{t['n_zy1']:>10.0f}{t['n_zx1_zy1']:>14.0f}"
              f"{t['n_zx0_zy1']:>14.0f}{t['alpha']:>9.4f}{t['beta']:>9.4f}")
