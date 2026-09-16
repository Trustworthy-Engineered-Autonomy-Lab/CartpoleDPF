"""
dataset.py
==========
Loads trajectory .npz files produced by data_collection.py and exposes them
as a PyTorch Dataset of fixed-length sub-sequences.

Each .npz is expected to contain:
    images  : float32  (T, 1, 84, 84)   pixel values in [0, 1]
    actions : float32  (T,)             continuous action in [-1, 1]
    states  : float32  (T, 2)           [position, velocity]

Trajectories shorter than seq_len are silently skipped.
Train / test split is performed at the file level (no mixing across files).
"""

from __future__ import annotations

import glob
import json
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Project root = directory that contains this file.
_PROJECT_ROOT = Path(__file__).resolve().parent


def _abs(rel: str) -> str:
    """Resolve a project-relative POSIX path to an absolute path string."""
    return str(_PROJECT_ROOT / rel)


class TrajectoryDataset(Dataset):
    """
    Each call to __getitem__ returns a random contiguous sub-sequence of
    length seq_len from one trajectory file.  Multiple virtual samples are
    exposed per file so that a single epoch visits each trajectory several
    times with different starting offsets.
    """

    SAMPLES_PER_FILE = 5

    def __init__(self, files: List[str], seq_len: int) -> None:
        self.seq_len = seq_len
        self.data: List[dict] = []

        for path in files:
            try:
                d = np.load(path)
            except Exception as exc:
                print(f"[dataset] WARNING: could not load {path}: {exc}")
                continue

            T = int(d["states"].shape[0])
            if T < seq_len:
                continue  # trajectory too short — skip

            self.data.append(
                {
                    "images":  d["images"].astype(np.float32),    # (T, 1, 84, 84)
                    "actions": d["actions"].astype(np.float32),   # (T,)
                    "states":  d["states"].astype(np.float32),    # (T, 2)
                    "T":       T,
                }
            )

        if not self.data:
            raise RuntimeError(
                f"No valid trajectories (length ≥ {seq_len}) found among "
                f"{len(files)} file(s)."
            )

    def __len__(self) -> int:
        return len(self.data) * self.SAMPLES_PER_FILE

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        traj  = self.data[idx % len(self.data)]
        T     = traj["T"]
        start = random.randint(0, T - self.seq_len)
        end   = start + self.seq_len

        images  = torch.from_numpy(traj["images"] [start:end])   # (S, 1, 84, 84)
        actions = torch.from_numpy(traj["actions"][start:end])   # (S,)
        states  = torch.from_numpy(traj["states"] [start:end])   # (S, 4)

        return images, actions, states



# ── public factory ─────────────────────────────────────────────────────────

def load_data(
    split_manifest: str,
    seq_len:        int,
    batch_size:     int,
    num_workers:    int = 4,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Build train / test DataLoaders from a pre-computed split manifest produced
    by ``make_split.py``.

    Parameters
    ----------
    split_manifest : str
        Path to the JSON manifest written by make_split.py.
    seq_len : int
        Sub-sequence length passed to TrajectoryDataset.
    batch_size : int
    num_workers : int

    Returns
    -------
    train_loader, test_loader, test_files
        *test_files* is the list of absolute paths to test trajectories
        (used by the visualiser to pick a trajectory).
    """
    with open(split_manifest) as fh:
        manifest = json.load(fh)

    # Manifest stores project-relative POSIX paths; convert to absolute.
    train_files = [_abs(p) for p in manifest["train_files"]]
    test_files  = [_abs(p) for p in manifest["test_files"]]

    # Warn about any files that no longer exist on disk.
    for label, files in (("train", train_files), ("test", test_files)):
        missing = [p for p in files if not os.path.exists(p)]
        if missing:
            print(
                f"[dataset] WARNING: {len(missing)} {label} file(s) from the "
                f"manifest not found on disk — they will be silently skipped."
            )

    train_ds = TrajectoryDataset(train_files, seq_len)
    test_ds  = TrajectoryDataset(test_files,  seq_len)

    common_kw = dict(
        batch_size  = batch_size,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,
    )
    
    train_loader = DataLoader(train_ds, shuffle=True,  **common_kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **common_kw)

    return train_loader, test_loader, test_files