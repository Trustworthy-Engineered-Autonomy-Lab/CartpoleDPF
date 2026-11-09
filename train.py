"""
train.py
========
Training pipeline for the Differentiable Particle Filter on
CartPole-v0.

e2e training with MLE loss:
    All modules trained jointly.  The full differentiable filter is
    unrolled for seq_len steps; gradient flows through the likelihood
    weights and (for proposed particles) through the particle positions.
    Resampled / motion-updated particle positions are detached.

Usage
-----
    # First create a split manifest (once):
    python make_split.py --data-dir data/trajectory_data_095 \\
                         --output splits/split_095.json

    # Then train using that fixed split:
    python train.py --split splits/split_095.json \\
                    [--config PATH] [--output-dir PATH] \\
                    [--run-id STR] [--no-proposer] \\
                    [--device cuda|cpu] [--seed INT]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.optim as optim
import yaml

# make sure imports work whether run from project root or src/
sys.path.insert(0, os.path.dirname(__file__))

from models.encoder    import ObservationEncoder
from models.likelihood import LikelihoodEstimator
from models.proposer   import ParticleProposer
from models.decoder    import ObservationDecoder
from dpf               import DifferentiableParticleFilter
from dataset           import load_data
from losses            import mle_loss, nll_loss
from utils             import rmse



# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DPF for CartPole-v0")
    p.add_argument("--split",        required=True,
                   help="Path to a split manifest JSON produced by make_split.py")
    p.add_argument("--config",      default="config/config.yaml",
                   help="YAML config file (default: config/config.yaml)")
    p.add_argument("--output-dir",  default="output",
                   help="Root output directory for checkpoints and logs (default: output)")
    p.add_argument("--no-proposer", action="store_true",
                   help="Disable the particle proposer regardless of config setting")
    p.add_argument("--device",      default=None,
                   help="Compute device: 'cuda', 'cpu', or 'cuda:N' (default: auto)")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--run-id",      default=None,
                   help="Optional tag appended to checkpoint filenames, e.g. '099' "
                        "produces best_model_099.pt, final_model_099.pt, etc.")
    return p.parse_args()


# ── helpers ────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def ckpt_name(base: str, run_id: str | None) -> str:
    """Return e.g. 'best_model_099.pt' when run_id='099', else 'best_model.pt'."""
    if run_id is None:
        return base
    stem, ext = os.path.splitext(base)
    return f"{stem}_{run_id}{ext}"


def build_dpf(cfg: dict, use_proposer: bool, device: torch.device) -> DifferentiableParticleFilter:
    m = cfg["model"]
    f = cfg["filter"]
    encoder    = ObservationEncoder(encoding_dim=m["encoding_dim"], dropout=m["dropout"])
    likelihood = LikelihoodEstimator(encoding_dim=m["encoding_dim"],
                                     min_obs_likelihood=m["min_obs_likelihood"])
    proposer   = (
        ParticleProposer(encoding_dim=m["encoding_dim"], dropout=m["dropout"])
        if use_proposer else None
    )
    decoder = ObservationDecoder(encoding_dim=m["encoding_dim"])
    dpf = DifferentiableParticleFilter(
        encoder           = encoder,
        decoder           = decoder,
        likelihood        = likelihood,
        proposer          = proposer,
        use_proposer      = use_proposer,
        propose_ratio     = float(m.get("propose_ratio", 0.1)),
        process_noise_x = float(f["process_noise_x"]),
        process_noise_v = float(f["process_noise_v"]),
        process_noise_theta = float(f["process_noise_theta"]),
        process_noise_w = float(f["process_noise_w"])
    )
    return dpf.to(device)


def _lr(tc: dict) -> float:
    return float(tc.get("pretrain_lr", tc["learning_rate"]))


# ── Stage 3: end-to-end MLE training ──────────────────────────────────────

def train_e2e(
    dpf:          DifferentiableParticleFilter,
    train_loader: torch.utils.data.DataLoader,
    test_loader:  torch.utils.data.DataLoader,
    cfg:          dict,
    device:       torch.device,
    ckpt_dir:     str,
    log_dir:      str,
    run_id:       str | None = None,
) -> dict:
    tc  = cfg["training"]
    f   = cfg["filter"]
    N   = f["num_particles"]
    sigma_x = float(f["sigma_x"])
    sigma_theta = float(f["sigma_theta"])

    optimizer = optim.Adam(dpf.parameters(), lr=float(tc["learning_rate"]),
                           weight_decay=float(tc.get("weight_decay", 1e-5)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.75, min_lr=1e-6
    )

    best_val  = float("inf")
    no_improv = 0
    history   = {"train_loss": [], "val_loss": [],
                 "train_rmse": [], "val_rmse": [], 
                 "train_rec_loss": [], "val_rec_loss" : []}

    print("\n─── Stage 3: End-to-end MLE training ───────────────────────────────")
    t0_total = time.time()

    for epoch in range(tc["num_epochs"]):
        # ── train ──────────────────────────────────────────────────────────
        dpf.train()
        tr_losses, tr_rmses, tr_rec_losses = [], [], []

        for images, actions, states in train_loader:
            images  = images.to(device)
            actions = actions.to(device)
            states  = states.to(device)

            part, wts, _, images_rec = dpf(images, actions, N)
            loss = mle_loss(part, wts, states, sigma_x, sigma_theta)
            rec_loss_criterion = torch.nn.MSELoss()

            B, N, C, H, W = images.shape
            images_reshaped = images.view(B*N, C, H, W)
            rec_loss = rec_loss_criterion(images_rec, images_reshaped)

            REC_WEIGHT = 5.0
            total_loss = loss + REC_WEIGHT * rec_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(dpf.parameters(), 1.0)
            optimizer.step()

            tr_losses.append(loss.item())
            tr_rec_losses.append(rec_loss.item())
            with torch.no_grad():
                tr_rmses.append(rmse(part, wts, states))

        # ── validate ───────────────────────────────────────────────────────
        dpf.eval()
        val_losses, val_rmses, val_rec_losses = [], [], []

        with torch.no_grad():
            for images, actions, states in test_loader:
                images  = images.to(device)
                actions = actions.to(device)
                states  = states.to(device)

                part, wts, _, images_rec = dpf(images, actions, N)
                mse = torch.nn.MSELoss()

                images_reshaped = images
                if images.ndim == 5:
                    B, N, C, H, W = images.shape
                    images_reshaped = images.view(B*N, C, H, W)
                rec_loss = mse(images_rec, images_reshaped)
                val_losses.append(mle_loss(part, wts, states, sigma_x, sigma_theta).item())
                val_rec_losses.append(rec_loss.item())
                val_rmses.append(rmse(part, wts, states))

        mean_tr_loss  = float(np.mean(tr_losses))
        mean_val_loss = float(np.mean(val_losses))
        mean_tr_rmse  = float(np.mean(tr_rmses))
        mean_val_rmse = float(np.mean(val_rmses))
        mean_tr_rec_loss = float(np.mean(tr_rec_losses))
        mean_val_rec_loss = float(np.mean(val_rec_losses))
        scheduler.step(mean_val_loss)

        history["train_loss"].append(mean_tr_loss)
        history["val_loss"].append(mean_val_loss)
        history["train_rmse"].append(mean_tr_rmse)
        history["val_rmse"].append(mean_val_rmse)
        history["val_rec_loss"].append(mean_val_rec_loss)
        history["train_rec_loss"].append(mean_tr_rec_loss)
        history["val_rec_loss"].append(mean_val_rec_loss)

        if mean_val_loss < best_val - 1e-5:
            best_val  = mean_val_loss
            no_improv = 0
            save_checkpoint(
                {
                    "epoch":      epoch,
                    "state_dict": dpf.state_dict(),
                    "val_loss":   mean_val_loss,
                    "val_rmse":   mean_val_rmse,
                    "config":     cfg,
                },
                os.path.join(ckpt_dir, ckpt_name("best_model.pt", run_id)),
            )
            tag = "▼"
        else:
            no_improv += 1
            tag = " "

        elapsed = time.time() - t0_total
        print(
            f"  epoch {epoch:>3d} {tag}  "
            f"train={mean_tr_loss:.4f} ({mean_tr_rmse:.4f} m), rec_loss={mean_tr_rec_loss:.4f}  "
            f"val={mean_val_loss:.4f} ({mean_val_rmse:.4f} m), rec_loss={mean_val_rec_loss:.4f}  "
            f"[{elapsed:.0f}s]  "
            f"patience {no_improv}/{tc['patience']}"
        )

        # persist history every epoch
        np.save(os.path.join(log_dir, "history.npy"), history)

        if no_improv >= tc["patience"]:
            print("  → Early stopping.")
            break

    # save final model regardless of whether it was the best
    save_checkpoint(
        {"epoch": epoch, "state_dict": dpf.state_dict(), "config": cfg},
        os.path.join(ckpt_dir, ckpt_name("final_model.pt", run_id)),
    )

    return history


def pretrain_le(
    dpf:          DifferentiableParticleFilter,
    train_loader: torch.utils.data.DataLoader,
    cfg:          dict,
    device:       torch.device,
    ckpt_dir:     str,
) -> List[float]:
    tc = cfg["training"]

    params    = list(dpf.encoder.parameters()) + list(dpf.likelihood.parameters())
    optimizer = optim.Adam(params, lr=_lr(tc),
                           weight_decay=float(tc.get("weight_decay", 1e-5)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5,
                                                     min_lr=1e-6)

    best      = float("inf")
    no_improv = 0
    history   = []

    print("\n─── Stage 1: Measurement model pre-training ────────────────────────")
    for epoch in range(tc["pretrain_measurement_epochs"]):
        dpf.train()
        epoch_losses = []

        for images, _actions, states in train_loader:
            images = images.to(device)    # (B, T, 1, 84, 84)
            states = states.to(device)    # (B, T, 4)

            B, T, C, H, W = images.shape

            obs0 = images[:, 0]           # (B, 1, 84, 84)  — first frame only
            state0 = states[:, 0, (0,2)]        # (B, 2)
            x0 = states[:, 0, 0:1]
            sintheta0 = torch.sin(states[:, 0, 2:3])
            costheta0 = torch.cos(states[:, 0, 2:3])
            le_input_particle = torch.cat([x0, sintheta0, costheta0], dim=-1)
            obs0 = obs0.unsqueeze(0).expand(B, B, C, H, W).reshape(B*B, C, H, W)
            enc0 = dpf.encoder(obs0)
            le_input_particle = le_input_particle.unsqueeze(1).expand(B, B, 3).reshape(B*B, 3)

            pred = dpf.likelihood(enc0, le_input_particle).reshape(B, B)
            loss = nll_loss(pred, device)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        mean_loss = float(np.mean(epoch_losses))
        scheduler.step(mean_loss)
        history.append(mean_loss)

        if mean_loss < best - 1e-5:
            best      = mean_loss
            no_improv = 0
            save_checkpoint(
                {"epoch": epoch, "state_dict": dpf.state_dict(), "loss": best},
                os.path.join(ckpt_dir, "stage1_best.pt"),
            )
            tag = "▼"
        else:
            no_improv += 1
            tag = " "

        print(f"  epoch {epoch:>3d} {tag}  loss={mean_loss:.4f}  "
              f"(patience {no_improv}/{tc['pretrain_measurement_patience']})")

        if no_improv >= tc["pretrain_measurement_patience"]:
            print("  → Early stopping.")
            break

    return history



# ── checkpoint reload helper ────────────────────────────────────────────────

def _load_best(
    dpf:    DifferentiableParticleFilter,
    path:   str,
    device: torch.device,
    label:  str = "checkpoint",
) -> None:
    """Load a saved state_dict into dpf in-place, if the file exists."""
    if os.path.exists(path):
        ckpt = torch.load(path, map_location=device)
        dpf.load_state_dict(ckpt["state_dict"])
        print(f"Reloaded {label} from {path}")
    else:
        print(f"{path} not found — continuing with current weights")


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device : {device}")

    # resolve paths relative to where the script sits, not cwd
    script_dir = Path(__file__).parent
    config_path = (
        Path(args.config)
        if Path(args.config).is_absolute()
        else script_dir / args.config
    )
    cfg = load_config(str(config_path))

    output_dir = args.output_dir
    ckpt_dir   = os.path.join(output_dir, cfg["output"]["checkpoint_dir"].replace("output/", "").strip("/"))
    log_dir    = os.path.join(output_dir, cfg["output"]["log_dir"].replace("output/", "").strip("/"))

    ckpt_dir = cfg["output"]["checkpoint_dir"]
    log_dir  = cfg["output"]["log_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir,  exist_ok=True)

    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    print(f"Proposer: {'enabled' if use_proposer else 'disabled'}")

    # ── data ──
    dc = cfg["data"]
    train_loader, test_loader, test_files = load_data(
        split_manifest = args.split,
        seq_len        = dc["seq_len"],
        batch_size     = dc["batch_size"],
        num_workers    = dc.get("num_workers", 4),
    )
    print(f"Split         : {args.split}")
    print(f"Train batches : {len(train_loader)}   Test batches: {len(test_loader)}")
    print(f"Test files    : {len(test_files)} file(s) — e.g. {test_files[0]}")

    # ── model ──
    dpf = build_dpf(cfg, use_proposer, device)
    # pretrain_le(dpf, train_loader, cfg, device, ckpt_dir)
    # _load_best(dpf, "output/checkpoints/stage1_best.pt", device, "stage1")


    n_params = sum(p.numel() for p in dpf.parameters())
    print(f"Parameters    : {n_params:,}")

    # end to end training
    h = train_e2e(dpf, train_loader, test_loader, cfg, device, ckpt_dir, log_dir,
                   run_id=args.run_id)

    print(
        f"\nDone.  Best model → "
        f"{os.path.join(ckpt_dir, ckpt_name('best_model.pt', args.run_id))}"
    )


if __name__ == "__main__":
    main()