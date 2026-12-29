"""
evaluate.py  (particle-filter baseline)
=======================================
Pose risk of perception model + particle filter on WHOLE trajectories from t = 0 (the
protocol of the project-level evaluate.py, which also runs this baseline next to the DPF):
the split's test files, or any .npz trajectories via --files.  The perception-only
point-estimate error is printed as reference.

(sigma_x, sigma_theta) come from --sigma-x/--sigma-theta, else from the JSON written by
tune_noise.py (default: meas_noise<suffix>.json beside the checkpoint).

Usage (from the project root)
-----------------------------
    python baselines/pf/evaluate.py --perception output/baselines/pf/checkpoints/perception_right.pt \
        --split splits/split_cartpole_right_decoupled_blur.json
    python baselines/pf/evaluate.py --perception ... --files "trajectory_data_cartpole_left_decoupled_blur/*.npz"
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # project root

from baselines.common import (collect_observations, length_batches, manifest_files,  # noqa: E402
                              resolve, wrap_angle)
from baselines.filters import load_pf_baseline, trajectory_risk                     # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--perception", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", help="split manifest: evaluates its test_files")
    g.add_argument("--files", nargs="+", help="glob(s) of .npz trajectories")
    p.add_argument("--noise-file", default=None)
    p.add_argument("--sigma-x", type=float, default=None)
    p.add_argument("--sigma-theta", type=float, default=None)
    p.add_argument("--init-mode", choices=["observation", "uniform", "reset"], default=None)
    p.add_argument("--num-particles", type=int, default=None)
    p.add_argument("--max-files", type=int, default=None, help="default: all test trajectories")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    filt = load_pf_baseline(args.perception, device, args.noise_file, args.num_particles, args.init_mode)
    if args.sigma_x is not None:
        filt.pf.meas_std_x = args.sigma_x
    if args.sigma_theta is not None:
        filt.pf.meas_std_theta = args.sigma_theta

    if args.split:
        files = manifest_files(args.split, ("test_files",), args.max_files, args.seed)
    else:
        files = sorted(resolve(f) for pat in args.files for f in glob.glob(pat))[:args.max_files]
    batches = list(length_batches(files, args.batch_size))

    sx = st = n = 0.0
    for y, _a, s in collect_observations(filt.perception, files, device, args.batch_size):
        sx += float(((y[..., 0] - s[..., 0]) ** 2).sum())
        st += float((wrap_angle(y[..., 1] - s[..., 2]) ** 2).sum()); n += s[..., 0].numel()
    R, Rx, Rt = trajectory_risk(filt, batches, filt.num_particles, device, args.repeats, args.seed)
    print(f"trajectories: {len(files)}   particles: {filt.num_particles}   init: {filt.pf.init_mode}   "
          f"sigma_x: {filt.pf.meas_std_x:.4f}   sigma_θ: {filt.pf.meas_std_theta:.4f}")
    print(f"{'':<24}{'R (pose)':>10}{'x (m^2)':>10}{'theta (rad^2)':>15}")
    print(f"{'perception only':<24}{(sx + st) / n:>10.4f}{sx / n:>10.4f}{st / n:>15.4f}")
    print(f"{'particle filter':<24}{R:>10.4f}{Rx:>10.4f}{Rt:>15.4f}")


if __name__ == "__main__":
    main()
