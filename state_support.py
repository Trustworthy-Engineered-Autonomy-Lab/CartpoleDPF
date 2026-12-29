"""
state_support.py
================
Ground-truth in-distribution (ID) / out-of-distribution (OOD) labels of time steps,
used to break evaluation errors down (evaluate.py, plot_error_vs_state.py,
sweep_coverage_params.py).

ID / OOD are properties of individual time steps, not of datasets: a time step of the
shifted policy is ID if its state was visited in the TRAINING set of the evaluated model,
OOD otherwise.  The shifted-policy data is the only data the filters are assessed on, so
it contains both kinds of time steps wherever the two policies overlap.

    support = cells of an (x, theta) grid (x in dpf.BOUNDS, theta in [-pi, pi]) holding at
              least `min_share` of the poses of the model's training trajectories
              (train_files of its split)
    ID      = the ground-truth pose (x, theta) lies in a support cell
    OOD     = it does not

The pose is the part of the state an image shows (and the learned likelihood reads).
Images are labelled through their state: both policies' images are rendered with the same
contrast and the same grid of (blur_x, blur_theta) conditions (generate_trajectories*.py),
every condition at every visited pose, so an image is novel exactly when the pose it shows
is.  This is the ground truth; it is not the detector labels z_x / z_y of coverage.py.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

from coverage import X_MAX, X_MIN, manifest_files

DEFAULT_BINS = (24, 24)
DEFAULT_MIN_SHARE = 1e-4


def wrap_np(a):
    return np.arctan2(np.sin(a), np.cos(a))


@lru_cache(maxsize=8)
def _training_poses(split: str) -> np.ndarray:
    files = manifest_files(split, ("train_files",))
    if not files:
        raise RuntimeError(f"{split}: no readable train_files")
    pose = np.concatenate([np.load(f)["states"][:, (0, 2)] for f in files]).astype(np.float64)
    pose[:, 1] = wrap_np(pose[:, 1])
    return pose


def training_poses(split: str) -> np.ndarray:
    """(N, 2) [x, wrapped theta] of every time step of the split's train_files."""
    return _training_poses(str(split))


class PoseSupport:
    """Cells of an (x, theta) grid holding at least min_share of the training poses."""

    def __init__(self, train_pose: np.ndarray, bins: Tuple[int, int] = DEFAULT_BINS,
                 min_share: float = DEFAULT_MIN_SHARE):
        self.ex = np.linspace(X_MIN, X_MAX, bins[0] + 1)
        self.et = np.linspace(-np.pi, np.pi, bins[1] + 1)
        H, _, _ = np.histogram2d(train_pose[:, 0], wrap_np(train_pose[:, 1]), bins=[self.ex, self.et])
        self.counts = H
        self.cells = H / max(H.sum(), 1.0) >= min_share
        self.min_share = float(min_share)
        self.n_train = int(len(train_pose))

    def contains(self, x, theta) -> np.ndarray:
        """True where the pose (x, theta) lies in a support cell (ID)."""
        x, theta = np.asarray(x), np.asarray(theta)
        i = np.clip(np.digitize(x, self.ex) - 1, 0, len(self.ex) - 2)
        j = np.clip(np.digitize(wrap_np(theta), self.et) - 1, 0, len(self.et) - 2)
        return self.cells[i, j]

    def describe(self) -> str:
        return (f"{int(self.cells.sum())}/{self.cells.size} (x, theta) cells hold >= {self.min_share:g} "
                f"of {self.n_train} training poses")

    def to_dict(self) -> dict:
        return dict(edges_x=self.ex.tolist(), edges_theta=self.et.tolist(),
                    cells=self.cells.tolist(), min_share=self.min_share, n_train=self.n_train)


def training_support(split: str, bins: Tuple[int, int] = DEFAULT_BINS,
                     min_share: float = DEFAULT_MIN_SHARE) -> PoseSupport:
    """The ID support of a model trained on `split`."""
    return PoseSupport(training_poses(split), bins, min_share)


def add_support_args(parser) -> None:
    """--support-bins-x / --support-bins-theta / --support-min-share."""
    parser.add_argument("--support-bins-x", type=int, default=DEFAULT_BINS[0],
                        help="x cells of the ID-support grid (state_support.py)")
    parser.add_argument("--support-bins-theta", type=int, default=DEFAULT_BINS[1],
                        help="theta cells of the ID-support grid")
    parser.add_argument("--support-min-share", type=float, default=DEFAULT_MIN_SHARE,
                        help="A support cell holds at least this share of the training poses")


def support_from_args(split: str, args) -> PoseSupport:
    return training_support(split, (args.support_bins_x, args.support_bins_theta), args.support_min_share)


class KDESupport:
    """
    In-support = the pose lies inside the (1 - delta_x) highest-density region of the coverage
    model's state KDE p_train (fitted on the training policy's train_files; threshold tau_x from its
    held-out test_files):  log p_train(x, theta) >= log tau_x.  This is the coverage model's own hard
    state label z_x = 0 (CoverageModel.state_out_of_hdr), applied to the GROUND-TRUTH pose.
    """

    def __init__(self, cov, chunk: int = 50_000):
        self.cov = cov
        self.chunk = int(chunk)

    def contains(self, x, theta) -> np.ndarray:
        import torch
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        theta = np.asarray(theta, dtype=np.float64).reshape(-1)
        dev = self.cov.kde_support.device
        out = np.empty(len(x), dtype=bool)
        with torch.no_grad():
            for i in range(0, len(x), self.chunk):
                xs = torch.from_numpy(x[i:i + self.chunk]).to(dev)
                ts = torch.from_numpy(theta[i:i + self.chunk]).to(dev)
                out[i:i + self.chunk] = (~self.cov.state_out_of_hdr(xs, ts)).cpu().numpy()
        return out

    def describe(self) -> str:
        return (f"state-KDE HDR of the coverage model: log p_train(x, theta) >= log tau_x = "
                f"{self.cov.log_tau_x:.3f} (the {1 - float(self.cov.delta_x):g} HDR; delta_x = "
                f"{float(self.cov.delta_x):g})")

    def to_dict(self) -> dict:
        return dict(kind="kde_hdr", log_tau_x=float(self.cov.log_tau_x), delta_x=float(self.cov.delta_x))
