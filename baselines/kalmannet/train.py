"""
train.py  (Latent-KalmanNet baseline, CartPole port of the MountainCar version)
===============================================================================
End-to-end supervised training of Latent-KalmanNet on CartPole images.

The CNN encoder (DPF encoder architecture + Linear 128 -> 3) and the KalmanNet gain
network are trained jointly, by back-propagation through time over the sub-sequences,
with an MSE loss between the filtered state estimate s_{t|t} and the ground-truth state
(normalised units, angle wrapped) -- the supervised training of the KalmanNet paper.
The encoder is first warmed up on y -> [x / 2.4, sin theta, cos theta]
(encoder_warmup_epochs, default 3; without it training diverged on the right split).

Uses the same split manifests / dataset as the DPF (dataset.py), so results are
directly comparable.

Usage (from the project root)
-----------------------------
    python baselines/kalmannet/train.py --split splits/split_cartpole_right_decoupled_blur.json \
        --run-id right [--config baselines/kalmannet/config.yaml] [--device cuda] [--seed 42] \
        [--init-encoder output/checkpoints/best_model_right.pt] \
        [--train-fraction F] [--max-train-samples N]

The encoder is trained from scratch (as in MountainCar) unless --init-encoder copies the
conv / FC weights of a trained DPF checkpoint as the starting point (still trained).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # project root

from baselines.common import (ckpt_name, load_yaml, pose_targets, resolve,      # noqa: E402
                              subset_loader, wrap_angle)
from baselines.kalmannet.dynamics import OBS_DIM, STATE_DIM, normalize, state_diff  # noqa: E402
from baselines.kalmannet.kalmannet_nn import KalmanNetGain                     # noqa: E402
from baselines.kalmannet.latent_encoder import LatentEncoder                   # noqa: E402
from baselines.kalmannet.latent_kalmannet import LatentKalmanNet               # noqa: E402

_HERE = Path(__file__).resolve().parent


# ── helpers ────────────────────────────────────────────────────────────────

def build_model(cfg: dict, device) -> LatentKalmanNet:
    m, k = cfg["model"], cfg["kalmannet"]
    n = int(m.get("obs_dim", OBS_DIM))
    if n != OBS_DIM:
        raise ValueError(f"obs_dim must be {OBS_DIM} (dimension of h = [x, sin theta, cos theta])")
    encoder = LatentEncoder(obs_dim=n, encoding_dim=int(m.get("encoding_dim", 128)),
                            dropout=float(m.get("dropout", 0.0)))
    knet = KalmanNetGain(state_dim=STATE_DIM, obs_dim=n,
                         in_mult=int(k.get("in_mult", 5)), out_mult=int(k.get("out_mult", 10)),
                         hidden_mult=int(k.get("hidden_mult", 1)),
                         feature_norm=str(k.get("feature_norm", "l2")),
                         norm_eps=float(k.get("norm_eps", 1e-3)))
    return LatentKalmanNet(encoder, knet, tbptt=int(k.get("tbptt", 0)),
                           project=bool(k.get("project_state", False))).to(device)


def load_kalmannet(path: str, device) -> LatentKalmanNet:
    ck = torch.load(resolve(path), map_location=device, weights_only=False)
    m = build_model(ck["config"], device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def state_loss(s_hat: torch.Tensor, states: torch.Tensor, target: str, vel_weight: float):
    """MSE in normalised units, angle wrapped.  s_hat, states: (B, T, 4) physical."""
    err = state_diff(normalize(s_hat), normalize(states)) ** 2          # (B, T, 4)
    pose = err[..., 0].mean() + err[..., 2].mean()
    if target == "pose":
        return pose
    return pose + vel_weight * (err[..., 1].mean() + err[..., 3].mean())


@torch.no_grad()
def rmse(s_hat: torch.Tensor, states: torch.Tensor):
    """(x RMSE [m], theta RMSE [rad], pose RMSE sqrt(mean dx^2 + dtheta^2) as utils.rmse)."""
    ex = (s_hat[..., 0] - states[..., 0]) ** 2
    et = wrap_angle(s_hat[..., 2] - states[..., 2]) ** 2
    return float(ex.mean().sqrt()), float(et.mean().sqrt()), float((ex + et).mean().sqrt())


def run_epoch(model, loader, device, cfg, optimizer=None):
    tc = cfg["training"]
    train = optimizer is not None
    model.train(train)
    losses, rx, rt, rp = [], [], [], []
    skipped = 0
    with torch.set_grad_enabled(train):
        for images, actions, states in loader:
            images, actions, states = images.to(device), actions.to(device), states.to(device)
            s_hat, _ = model(images, actions)
            loss = state_loss(s_hat, states, tc.get("loss_target", "state"),
                              float(tc.get("vel_weight", 1.0)))
            if not torch.isfinite(loss):
                skipped += 1
                continue
            if train:
                optimizer.zero_grad()
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.get("grad_clip", 1.0)))
                if not torch.isfinite(gn):              # one inf/NaN grad would poison all params
                    optimizer.zero_grad()
                    skipped += 1
                    continue
                optimizer.step()
            a, b, c = rmse(s_hat.detach(), states)
            losses.append(loss.item()); rx.append(a); rt.append(b); rp.append(c)
    if skipped:
        print(f"    [warn] skipped {skipped} batch(es) with non-finite loss / gradient")
    if not losses:
        return (float("nan"),) * 4
    return tuple(float(np.mean(v)) for v in (losses, rx, rt, rp))


def warmup_encoder(model, loader, device, cfg) -> None:
    """Optional supervised warm-up: encoder output y_t -> [x / 2.4, sin theta, cos theta]."""
    tc = cfg["training"]
    epochs = int(tc.get("encoder_warmup_epochs", 0))
    if epochs <= 0:
        return
    opt = optim.Adam(model.encoder.parameters(), lr=float(tc["learning_rate"]),
                     weight_decay=float(tc.get("weight_decay", 1e-4)))
    print("\n─── Encoder warm-up (y -> pose) ────────────────────────────────────")
    for epoch in range(epochs):
        model.train()
        ls = []
        for images, _a, states in loader:
            images, states = images.to(device), states.to(device)
            loss = ((model.encode(images) - pose_targets(states)) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), float(tc.get("grad_clip", 1.0)))
            opt.step(); ls.append(loss.item())
        print(f"  warm-up epoch {epoch:>3d}  mse={np.mean(ls):.5f}")


def fit(model, train_loader, test_loader, cfg, device, ckpt_dir, log_dir, run_id=None) -> dict:
    tc = cfg["training"]
    optimizer = optim.Adam(model.parameters(), lr=float(tc["learning_rate"]),
                           weight_decay=float(tc.get("weight_decay", 1e-4)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5, min_lr=1e-6)

    best_val, no_improv = float("inf"), 0
    history = {k: [] for k in ("train_loss", "val_loss", "train_rmse_pose", "val_rmse_pose",
                               "val_rmse_x", "val_rmse_theta")}
    print("\n─── Latent-KalmanNet end-to-end training ───────────────────────────")
    t0 = time.time()
    epoch = -1
    for epoch in range(int(tc["num_epochs"])):
        tr_l, _, _, tr_p = run_epoch(model, train_loader, device, cfg, optimizer)
        va_l, va_x, va_t, va_p = run_epoch(model, test_loader, device, cfg, None)
        scheduler.step(va_l)
        for k, v in zip(history, (tr_l, va_l, tr_p, va_p, va_x, va_t)):
            history[k].append(v)

        if va_l < best_val - 1e-6:
            best_val, no_improv, tag = va_l, 0, "▼"
            torch.save({"epoch": epoch, "state_dict": model.state_dict(), "val_loss": va_l,
                        "val_rmse_pose": va_p, "config": cfg},
                       os.path.join(ckpt_dir, ckpt_name("kalmannet.pt", run_id)))
        else:
            no_improv, tag = no_improv + 1, " "

        print(f"  epoch {epoch:>3d} {tag}  train={tr_l:.4f} (pose {tr_p:.4f})  "
              f"val={va_l:.4f} (pose {va_p:.4f}; x {va_x:.4f} m, θ {va_t:.4f} rad)  "
              f"[{time.time() - t0:.0f}s]  patience {no_improv}/{tc['patience']}")
        np.save(os.path.join(log_dir, ckpt_name("history.npy", run_id)), history)
        if no_improv >= int(tc["patience"]):
            print("  → Early stopping.")
            break

    torch.save({"epoch": epoch, "state_dict": model.state_dict(), "config": cfg},
               os.path.join(ckpt_dir, ckpt_name("kalmannet_final.pt", run_id)))
    return history


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Latent-KalmanNet for CartPole")
    p.add_argument("--split", required=True, help="split manifest JSON (make_split.py)")
    p.add_argument("--config", default=str(_HERE / "config.yaml"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--init-encoder", default=None,
                   help="optional DPF checkpoint whose encoder weights initialise ours (still trained)")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--max-train-samples", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device : {device}")

    from dataset import load_data                               # lazy: needs the project root on path

    cfg = load_yaml(args.config)
    cfg["init_encoder"] = args.init_encoder
    ckpt_dir, log_dir = resolve(cfg["output"]["checkpoint_dir"]), resolve(cfg["output"]["log_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    dc = cfg["data"]
    train_loader, test_loader, _ = load_data(resolve(args.split), dc["seq_len"], dc["batch_size"],
                                             dc.get("num_workers", 4))
    train_loader = subset_loader(train_loader, args.train_fraction, args.max_train_samples, args.seed)
    print(f"Split         : {args.split}")
    print(f"Train batches : {len(train_loader)}   Test batches: {len(test_loader)}")

    model = build_model(cfg, device)
    if args.init_encoder:
        sd = torch.load(resolve(args.init_encoder), map_location=device, weights_only=False)
        sd = sd.get("state_dict", sd)
        model.encoder.encoder.load_state_dict(
            {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")})
        print(f"Encoder initialised from {args.init_encoder}")
    print(f"Parameters    : {sum(p.numel() for p in model.parameters()):,}")

    warmup_encoder(model, train_loader, device, cfg)
    fit(model, train_loader, test_loader, cfg, device, ckpt_dir, log_dir, args.run_id)
    print(f"\nDone.  Best model → {os.path.join(ckpt_dir, ckpt_name('kalmannet.pt', args.run_id))}")


if __name__ == "__main__":
    main()
