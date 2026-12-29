"""
tune_noise.py  (particle-filter baseline: measurement-noise tuning)
===================================================================
Tunes the measurement standard deviations (sigma_x, sigma_theta) of the Gaussian
likelihood on the perception point estimate (pf.py).

Data: whole held-out trajectories (the split's test_files, at most tuning.max_files),
filtered from t = 0 exactly as evaluate.py does -- never the perception model's training
trajectories (its residuals there are too small).  The perception outputs are computed
ONCE, so every candidate is scored on the same inputs, with common random numbers.

Procedure
---------
 1. sigma0 = (std of x residuals, std of wrapped theta residuals) over the held-out frames
    (the moment / "calibrated sensor" estimate).
 2. 1-D search over a common scale s, sigma = s * sigma0: coarse log grid over
    [grid_low, grid_high], then a fine grid around the best value.  Each candidate runs the
    full particle filter (`repeats` seeds, averaged) and is scored with
      criterion = mle  : losses.mle_loss with the DPF's sigma_x / sigma_theta (DPF training loss)
                  rmse : pose risk  mean(dx^2 + dtheta^2)  (evaluate.py's R)
 3. the result is saved to JSON (default: meas_noise.json beside the checkpoint, suffix kept:
    perception_right.pt -> meas_noise_right.json).

Usage (from the project root)
-----------------------------
    python baselines/pf/tune_noise.py --perception output/baselines/pf/checkpoints/perception_right.pt \
        --split splits/split_cartpole_right_decoupled_blur.json [--criterion mle|rmse] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # project root

from baselines.common import (collect_observations, load_perception, load_yaml,  # noqa: E402
                              manifest_files, pose_sq_errors, resolve, weighted_pose, wrap_angle)
from baselines.pf.pf import build_pf                                             # noqa: E402


def default_noise_path(perception_ckpt: str) -> str:
    base = os.path.basename(perception_ckpt)
    stem = os.path.splitext(base)[0]
    suffix = stem[len("perception"):] if stem.startswith("perception") else ""
    return os.path.join(os.path.dirname(resolve(perception_ckpt)), f"meas_noise{suffix}.json")


def residual_stds(groups):
    rx, rt = [], []
    for y, _a, s in groups:
        rx.append((y[..., 0] - s[..., 0]).flatten())
        rt.append(wrap_angle(y[..., 1] - s[..., 2]).flatten())
    rx, rt = torch.cat(rx), torch.cat(rt)
    return rx, rt


@torch.no_grad()
def score(pf, groups, N, criterion, repeats, seed, dpf_cfg):
    """Mean criterion (lower = better) over all frames of all groups."""
    from losses import mle_loss
    sx, st = float(dpf_cfg["filter"]["sigma_x"]), float(dpf_cfg["filter"]["sigma_theta"])
    vals = []
    for r in range(repeats):
        tot, n = 0.0, 0
        for gi, (y, a, s) in enumerate(groups):
            torch.manual_seed(seed + 1000 * r + gi)          # common random numbers across sigmas
            part, wts = pf.run(y, a, N)
            k = s.shape[0] * s.shape[1]
            if criterion == "mle":
                tot += float(mle_loss(part, wts, s, sx, st)) * k
            else:
                ex, et = pose_sq_errors(*weighted_pose(part, wts), s)
                tot += float((ex + et).sum())
            n += k
        vals.append(tot / n)
    return float(np.mean(vals))


def main() -> None:
    p = argparse.ArgumentParser(description="Tune the measurement noise of the PF baseline")
    p.add_argument("--perception", required=True, help="perception checkpoint (baselines/pf/train.py)")
    p.add_argument("--split", required=True, help="split manifest; its test_files are used")
    p.add_argument("--config", default=None, help="PF config (default: the one saved in the checkpoint)")
    p.add_argument("--criterion", choices=["mle", "rmse"], default=None)
    p.add_argument("--num-particles", type=int, default=None)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = load_yaml(args.config) if args.config else \
        torch.load(resolve(args.perception), map_location="cpu", weights_only=False)["config"]
    dpf_cfg = load_yaml(cfg.get("dpf_config", "config/config.yaml"))
    tc = cfg.get("tuning", {})
    criterion = args.criterion or tc.get("criterion", "mle")
    N = args.num_particles or int(cfg["filter"]["num_particles"])
    repeats = int(tc.get("repeats", 2))
    perception = load_perception(args.perception, device)

    files = manifest_files(args.split, ("test_files",), args.max_files or tc.get("max_files", 200), args.seed)
    groups = collect_observations(perception, files, device, args.batch_size)
    n_frames = sum(g[2].shape[0] * g[2].shape[1] for g in groups)
    print(f"held-out trajectories: {len(files)} ({n_frames} frames)   particles: {N}   "
          f"criterion: {criterion}")

    rx, rt = residual_stds(groups)
    s0 = np.array([float(rx.std()), float(rt.std())])
    print(f"perception residuals: x mean={float(rx.mean()):+.4f} std={s0[0]:.4f} m   "
          f"θ mean={float(rt.mean()):+.4f} std={s0[1]:.4f} rad   "
          f"(perception-only RMSE x {float(rx.pow(2).mean().sqrt()):.4f} m, "
          f"θ {float(rt.pow(2).mean().sqrt()):.4f} rad)")

    tried = {}

    def run(scales):
        for s in scales:
            s = float(s)
            pf = build_pf(cfg, dpf_cfg, s * s0[0], s * s0[1])
            tried[s] = score(pf, groups, N, criterion, repeats, args.seed, dpf_cfg)
            print(f"  scale={s:7.4f}  sigma_x={s * s0[0]:.4f}  sigma_θ={s * s0[1]:.4f}  "
                  f"{criterion}={tried[s]:.5f}")

    print("coarse grid:")
    run(np.geomspace(float(tc.get("grid_low", 0.25)), float(tc.get("grid_high", 8.0)),
                     int(tc.get("num_grid", 16))))
    keys = sorted(tried)
    i = keys.index(min(tried, key=tried.get))
    lo, hi = keys[max(i - 1, 0)], keys[min(i + 1, len(keys) - 1)]
    print("fine grid:")
    run(np.geomspace(lo, hi, int(tc.get("num_refine", 9))))
    best = min(tried, key=tried.get)
    if best in (min(tried), max(tried)):
        print("WARNING: best scale at the edge of the search range; widen tuning.grid_low/grid_high")
    print(f"\nbest scale = {best:.4f}:  sigma_x = {best * s0[0]:.4f} m,  sigma_θ = {best * s0[1]:.4f} rad"
          f"   ({criterion} = {tried[best]:.5f})")

    out = args.out or default_noise_path(args.perception)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"meas_std_x": best * s0[0], "meas_std_theta": best * s0[1], "scale": best,
                   "residual_std_x": s0[0], "residual_std_theta": s0[1], "criterion": criterion,
                   "num_particles": N, "split": args.split, "num_files": len(files),
                   "grid": {f"{k:.6f}": v for k, v in sorted(tried.items())}}, fh, indent=2)
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
