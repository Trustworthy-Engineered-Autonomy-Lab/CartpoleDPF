"""
evaluate.py  (Latent-KalmanNet baseline)
========================================
Pose risk of a trained Latent-KalmanNet (DPF latent space) on WHOLE trajectories from
t = 0 (the protocol of the project-level evaluate.py, which also runs this baseline next
to the DPF): the split's test files, or any .npz trajectories via --files.

Usage (from the project root)
-----------------------------
    python baselines/kalmannet/evaluate.py \
        --checkpoint output/baselines/kalmannet/checkpoints/kalmannet_right.pt \
        --split splits/split_cartpole_right_decoupled_blur.json
    python baselines/kalmannet/evaluate.py --checkpoint ... --files "trajectory_data_cartpole_left_decoupled_blur/*.npz"
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # project root

from baselines.common import length_batches, manifest_files, resolve  # noqa: E402
from baselines.filters import load_kalmannet_baseline, trajectory_risk              # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", help="split manifest: evaluates its test_files")
    g.add_argument("--files", nargs="+", help="glob(s) of .npz trajectories")
    p.add_argument("--max-files", type=int, default=None, help="default: all test trajectories")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    filt = load_kalmannet_baseline(args.checkpoint, device)
    if args.split:
        files = manifest_files(args.split, ("test_files",), args.max_files, args.seed)
    else:
        files = sorted(resolve(f) for pat in args.files for f in glob.glob(pat))[:args.max_files]
    batches = list(length_batches(files, args.batch_size))

    R, Rx, Rt = trajectory_risk(filt, batches, 1, device, 1, args.seed)      # deterministic
    print(f"trajectories: {len(files)}")
    print(f"{'':<24}{'R (pose)':>10}{'x (m^2)':>10}{'theta (rad^2)':>15}")
    print(f"{'Latent-KalmanNet':<24}{R:>10.4f}{Rx:>10.4f}{Rt:>15.4f}")


if __name__ == "__main__":
    main()
