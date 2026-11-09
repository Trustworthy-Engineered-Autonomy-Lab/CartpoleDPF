"""
evaluate.py
===========
Risk of the nominal filter F_theta and the corrected filter F_corr (paper
Problem 1) on the training distribution (held-out test trajectories of the
split the model was trained on) and on a shifted policy, plus the empirical
label rates alpha / beta of each dataset (paper Table 1).

Every filter is run on WHOLE trajectories from t = 0, and the risk is the
paper's R_P (eq. 2): the mean over time steps of the squared pose error of the
weighted particle mean,
    ||F(h_t) - x_t||^2 = dx^2 + dtheta^2      (theta: circular mean, wrapped)
reported as  pose = R,  x = mean dx^2 (m^2),  theta = mean dtheta^2 (rad^2).

Usage
-----
    python evaluate.py --split splits/split_cartpole_right_decoupled_blur.json \\
        --checkpoint output/checkpoints/best_model_right.pt \\
        --coverage   output/checkpoints/coverage_right.pt \\
        [--ood-split splits/split_cartpole_left_decoupled_blur.json] \\
        [--betas 0.1 0.3 0.5 0.7 0.9] [--ablations no_zx no_zy no_rates] \\
        [--num-particles 200] [--repeats 3] [--refit-coverage]

--betas sweeps the beta hyper-parameter (default: the fitted value).
--gated adds the OOD-gated filter (same checkpoint; on OOD images the proposer
is off and OOD-state particles get the mean likelihood of the ID particles,
on ID images the learned likelihood is used for every particle; see
dpf.DifferentiableParticleFilter._gating_active).  It is evaluated on the
shifted policy only, not on the training distribution.
--ablations adds variants at the fitted beta with
    no_zx    every state treated as ID
    no_zy    every image treated as ID
    no_rates (1-beta)/(1-alpha) and beta/alpha replaced by 1
If --coverage is missing or --refit-coverage is given, the coverage model is
re-fitted from the training trajectories of the split.
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from coverage import CoverageModel, encode_files, manifest_files, print_label_tables
from train import build_dpf, load_config

ABLATIONS = {"no_zx": "use_zx", "no_zy": "use_zy", "no_rates": "use_rates"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Risk of the nominal vs corrected DPF")
    p.add_argument("--split", required=True,
                   help="Split the checkpoint was trained on (test trajectories = training distribution)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--coverage", default=None)
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--ood-split", default=None,
                   help="Manifest of trajectories from a shifted policy (train + test files)")
    p.add_argument("--ood-glob", default=None,
                   help="Glob of extra .npz trajectories from a shifted policy")
    p.add_argument("--betas", type=float, nargs="*", default=None,
                   help="beta values to sweep (default: the fitted beta)")
    p.add_argument("--ablations", nargs="*", default=[], choices=sorted(ABLATIONS),
                   help="Ablation variants, run at the fitted beta")
    p.add_argument("--gated", action="store_true",
                   help="Also evaluate the OOD-gated filter (shifted policy only)")
    p.add_argument("--num-particles", type=int, default=None)
    p.add_argument("--max-test-files", type=int, default=400,
                   help="Random subset of the split's test trajectories")
    p.add_argument("--max-ood-files", type=int, default=400,
                   help="Random subset of the shifted-policy trajectories")
    p.add_argument("--batch-size", type=int, default=16, help="Trajectories filtered at once")
    p.add_argument("--repeats", type=int, default=3,
                   help="Filter runs per trajectory (particle filters are stochastic)")
    p.add_argument("--refit-coverage", action="store_true")
    p.add_argument("--no-proposer", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_traj(path):
    with np.load(path) as d:
        images = np.asarray(d["images"], dtype=np.float32)
        states = np.asarray(d["states"], dtype=np.float32)
        actions = np.asarray(d["actions"], dtype=np.float32).reshape(-1)
    if images.ndim == 3:
        images = images[:, None]
    T = min(len(images), len(states), len(actions))
    return images[:T], states[:T], actions[:T]


def length_batches(files, batch_size):
    """Group trajectories of equal length (the filter needs a common T)."""
    by_len = {}
    for f in files:
        with np.load(f) as d:
            by_len.setdefault(int(d["states"].shape[0]), []).append(f)
    for T, fs in sorted(by_len.items()):
        for i in range(0, len(fs), batch_size):
            yield fs[i:i + batch_size]


@torch.no_grad()
def risk(dpf, batches, N, device, repeats, seed):
    """Mean over all time steps of (dx^2, dtheta^2), pooled over repeats."""
    sx = st = 0.0
    n = 0
    for bi, files in enumerate(batches):
        data = [load_traj(f) for f in files]
        images = torch.from_numpy(np.stack([d[0] for d in data])).to(device)
        states = torch.from_numpy(np.stack([d[1] for d in data])).to(device)
        actions = torch.from_numpy(np.stack([d[2] for d in data])).to(device)
        for r in range(repeats):
            torch.manual_seed(seed + 1000 * r + bi)      # same randomness for every variant
            part, wts, _, _ = dpf(images, actions, N)
            w = wts.unsqueeze(-1)
            est_x = (w * part[..., 0:1]).sum(-2)[..., 0]
            est_t = torch.atan2((w * torch.sin(part[..., 2:3])).sum(-2),
                                (w * torch.cos(part[..., 2:3])).sum(-2))[..., 0]
            dx = est_x - states[..., 0]
            dt = torch.atan2(torch.sin(est_t - states[..., 2]), torch.cos(est_t - states[..., 2]))
            sx += float((dx ** 2).sum()); st += float((dt ** 2).sum()); n += dx.numel()
        del images, states, actions
    return (sx + st) / n, sx / n, st / n


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    root = Path(__file__).resolve().parent      # this file sits at project root
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else root / args.config
    cfg = load_config(str(cfg_path))

    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    dpf = build_dpf(cfg, use_proposer, device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    dpf.load_state_dict(ckpt["state_dict"])
    dpf.eval()
    N = args.num_particles or cfg["filter"]["num_particles"]

    # ── coverage model ──
    if args.coverage and os.path.exists(args.coverage) and not args.refit_coverage:
        cov = CoverageModel.load(args.coverage, device)
        print(f"Loaded coverage model from {args.coverage}")
    else:
        cov = CoverageModel.fit_from_split(dpf, args.split, cfg, device, seed=args.seed)
        if args.coverage:
            cov.save(args.coverage)
    dpf.set_coverage(cov, enabled=False)
    fitted_beta = cov.beta

    # ── datasets (file lists only; images are loaded per batch) ──
    datasets = {"train dist. (test split)": manifest_files(args.split, ("test_files",),
                                                           args.max_test_files, args.seed)}
    ood_files = []
    if args.ood_split:
        ood_files += manifest_files(args.ood_split, ("train_files", "test_files"))
    if args.ood_glob:
        matched = sorted(glob.glob(args.ood_glob))
        if not matched:
            print(f"WARNING: no files match {args.ood_glob}")
        ood_files += matched
    ood_files = sorted(set(ood_files))
    if len(ood_files) > args.max_ood_files:
        ood_files = sorted(random.Random(args.seed).sample(ood_files, args.max_ood_files))
    if ood_files:
        datasets["shifted policy"] = ood_files

    # ── empirical label rates (paper Table 1) ──
    tables = dict(getattr(cov, "label_tables", {}) or {})
    for name, files in datasets.items():
        pose, enc, _ = encode_files(dpf, files, device, verbose=False)
        tables[name] = cov.label_table(pose, enc)
    print("\nLabel counts and empirical rates (fit / held out: from coverage_fit)")
    print_label_tables(tables)
    print(f"  filter uses alpha_hat = {cov.alpha:.4f}")

    # ── variants ──
    variants = [("nominal F_theta", None, {})]
    for b in (args.betas if args.betas else [fitted_beta]):
        variants.append((f"corrected beta={b:g}", b, {}))
    for a in args.ablations:
        variants.append((f"corrected, {a} (beta={fitted_beta:g})", fitted_beta, {ABLATIONS[a]: False}))
    if args.gated:
        variants.append(("gated (OOD off)", "gated", {}))

    print(f"\nRisk R (mean squared pose error, whole trajectories) | particles {N} | "
          f"repeats {args.repeats}")
    for name, files in datasets.items():
        print(f"\n== {name}: {len(files)} trajectories")
        print(f"  {'filter':<38}{'R (pose)':>10}{'x (m^2)':>10}{'theta (rad^2)':>15}{'R - R_nominal':>15}")
        batches = list(length_batches(files, args.batch_size))
        r_nom = None
        for label, beta, flags in variants:
            if beta == "gated" and name != "shifted policy":
                continue                     # gating is only evaluated on the shifted policy
            dpf.use_gating = beta == "gated"
            if beta is None or beta == "gated":
                dpf.use_correction = False
            else:
                dpf.use_correction = True
                cov.set_beta(beta)
                for k in ABLATIONS.values():
                    setattr(cov, k, flags.get(k, True))
            R, Rx, Rt = risk(dpf, batches, N, device, args.repeats, args.seed)
            r_nom = R if r_nom is None else r_nom
            print(f"  {label:<38}{R:>10.4f}{Rx:>10.4f}{Rt:>15.4f}{R - r_nom:>+15.4f}")
        dpf.use_gating = False
        cov.set_beta(fitted_beta)
        for k in ABLATIONS.values():
            setattr(cov, k, True)
    print("\nConstraint of Problem 1: R_train(F) <= R_train(F_theta) + eps -> "
          "read 'R - R_nominal' on the training-distribution rows.")


if __name__ == "__main__":
    main()
