"""
Fit coverage statistics from a trained CartPole DPF checkpoint without
running training.

Usage:
    python coverage_fit.py --split splits/split_cartpole_right_decoupled_blur.json --run-id right
    python coverage_fit.py --split splits/split_cartpole_right_decoupled_blur.json \
        --checkpoint output/checkpoints/best_model_right.pt \
        --output output/checkpoints/coverage_right.pt

The split must be the one the checkpoint was TRAINED on: the ID/OOD labels
describe which poses / images the model saw during training.  The fit part is its
train_files and the held-out part its test_files (coverage.held_out_source = test;
all of them unless coverage.max_files / max_held_out are set); see coverage.py for
what is fitted on each.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from coverage import CoverageModel
from train import build_dpf, ckpt_name, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit coverage statistics using an existing trained DPF."
    )
    parser.add_argument("--split", required=True,
                        help="Split manifest JSON used to select training trajectories")
    parser.add_argument("--config", default="config/config.yaml",
                        help="YAML config file (default: config/config.yaml)")
    parser.add_argument("--checkpoint", default=None,
                        help="Best-model checkpoint (default: configured checkpoint dir)")
    parser.add_argument("--output", default=None,
                        help="Coverage output path (default: beside the checkpoint)")
    parser.add_argument("--run-id", default=None,
                        help="Checkpoint suffix, e.g. 'right' for best_model_right.pt")
    parser.add_argument("--no-proposer", action="store_true",
                        help="Build the model without a proposer")
    parser.add_argument("--device", default=None,
                        help="Compute device: 'cuda', 'cpu', or 'cuda:N' (default: auto)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def project_path(path: str, root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device : {device}")

    root = Path(__file__).resolve().parent      # this file sits at project root
    config_path = project_path(args.config, root)
    cfg = load_config(str(config_path))
    cc = cfg.get("coverage", {}) or {}
    if not cc.get("enabled", True):
        print("Coverage fitting is disabled in the config.")
        return

    checkpoint_path = (
        project_path(args.checkpoint, root)
        if args.checkpoint
        else project_path(cfg["output"]["checkpoint_dir"], root)
        / ckpt_name("best_model.pt", args.run_id)
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Best-model checkpoint not found: {checkpoint_path}. "
            "Train the model first or pass --checkpoint."
        )

    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    dpf = build_dpf(cfg, use_proposer, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint has no 'state_dict': {checkpoint_path}")
    dpf.load_state_dict(checkpoint["state_dict"])
    dpf.eval()
    print(f"Loaded best DPF checkpoint: {checkpoint_path}")

    split_path = project_path(args.split, root)
    print(f"Training split: {split_path}")

    cov = CoverageModel.fit_from_split(dpf, str(split_path), cfg, device, seed=args.seed)

    output_path = (
        project_path(args.output, root)
        if args.output
        else checkpoint_path.with_name(ckpt_name("coverage.pt", args.run_id))
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cov.save(str(output_path))
    print(f"Coverage statistics → {output_path}")


if __name__ == "__main__":
    main()
