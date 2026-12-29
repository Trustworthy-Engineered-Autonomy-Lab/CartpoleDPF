"""
train.py  (particle-filter baseline: perception model)
=====================================================
Supervised training of the point-estimate perception model image -> pose
(baselines/common.PerceptionNet: the DPF ObservationEncoder + a point head).
Target [x / 2.4, sin theta, cos theta], MSE; every frame of every window is one sample.

The particle filter itself has nothing to train; its measurement noise is tuned
afterwards with tune_noise.py.

Uses the same split manifests / dataset / windows as the DPF (dataset.py).

Usage (from the project root)
-----------------------------
    python baselines/pf/train.py --split splits/split_cartpole_right_decoupled_blur.json --run-id right
        [--config baselines/pf/config.yaml] [--device cuda] [--seed 42]
        [--init-encoder output/checkpoints/best_model_right.pt [--freeze-encoder]]
        [--train-fraction F] [--max-train-samples N]

--init-encoder copies the encoder weights of a trained DPF checkpoint (the point head
is then fitted on top of the DPF's learned encoding); --freeze-encoder keeps them fixed.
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

from baselines.common import (X_HALF, build_perception, ckpt_name, load_yaml,  # noqa: E402
                              pose_targets, resolve, subset_loader, wrap_angle)

_HERE = Path(__file__).resolve().parent


def run_epoch(model, loader, device, cfg, optimizer=None, params=None):
    """MSE on [x/2.4, sin, cos]; also returns x RMSE (m) and theta RMSE (rad)."""
    train = optimizer is not None
    model.train(train)
    losses, se_x, se_t = [], [], []
    with torch.set_grad_enabled(train):
        for images, _actions, states in loader:
            images, states = images.to(device), states.to(device)          # (B,T,1,H,W), (B,T,4)
            B, T = states.shape[:2]
            raw = model(images.reshape(B * T, *images.shape[2:])).reshape(B, T, 3)
            loss = ((raw - pose_targets(states)) ** 2).mean()
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, float(cfg["training"].get("grad_clip", 1.0)))
                optimizer.step()
            with torch.no_grad():
                pose = model.observation_to_pose(model.raw_to_observation(raw))
                se_x.append(float(((pose[..., 0] - states[..., 0]) ** 2).mean()))
                se_t.append(float((wrap_angle(pose[..., 1] - states[..., 2]) ** 2).mean()))
            losses.append(loss.item())
    return float(np.mean(losses)), float(np.sqrt(np.mean(se_x))), float(np.sqrt(np.mean(se_t)))


def fit(model, params, train_loader, test_loader, cfg, device, ckpt_dir, log_dir, run_id=None):
    tc = cfg["training"]
    opt = optim.Adam(params, lr=float(tc["learning_rate"]), weight_decay=float(tc.get("weight_decay", 1e-5)))
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-6)
    best, bad = float("inf"), 0
    hist = {k: [] for k in ("train_loss", "val_loss", "train_rmse_x", "val_rmse_x",
                            "train_rmse_theta", "val_rmse_theta")}
    print("\n─── Perception model training (image -> pose point estimate) ───────")
    t0 = time.time()
    epoch = -1
    for epoch in range(int(tc["num_epochs"])):
        tl, tx, tt = run_epoch(model, train_loader, device, cfg, opt, params)
        vl, vx, vt = run_epoch(model, test_loader, device, cfg, None)
        sched.step(vl)
        for k, v in zip(hist, (tl, vl, tx, vx, tt, vt)):
            hist[k].append(v)
        if vl < best - 1e-6:
            best, bad, tag = vl, 0, "▼"
            torch.save({"epoch": epoch, "state_dict": model.state_dict(), "val_loss": vl,
                        "val_rmse_x": vx, "val_rmse_theta": vt, "config": cfg},
                       os.path.join(ckpt_dir, ckpt_name("perception.pt", run_id)))
        else:
            bad, tag = bad + 1, " "
        print(f"  epoch {epoch:>3d} {tag}  train={tl:.5f} (x {tx:.4f} m, θ {tt:.4f} rad)  "
              f"val={vl:.5f} (x {vx:.4f} m, θ {vt:.4f} rad)  "
              f"[{time.time() - t0:.0f}s]  patience {bad}/{tc['patience']}")
        np.save(os.path.join(log_dir, ckpt_name("history.npy", run_id)), hist)
        if bad >= int(tc["patience"]):
            print("  → Early stopping.")
            break
    torch.save({"epoch": epoch, "state_dict": model.state_dict(), "config": cfg},
               os.path.join(ckpt_dir, ckpt_name("perception_final.pt", run_id)))
    return hist


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the point-estimate perception model of the baselines")
    p.add_argument("--split", required=True, help="split manifest JSON (make_split.py)")
    p.add_argument("--config", default=str(_HERE / "config.yaml"))
    p.add_argument("--run-id", default=None, help="checkpoint suffix, e.g. right -> perception_right.pt")
    p.add_argument("--init-encoder", default=None, help="DPF checkpoint whose encoder initialises ours")
    p.add_argument("--freeze-encoder", action="store_true", help="train only the point head")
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

    from dataset import load_data

    cfg = load_yaml(args.config)
    cfg["init_encoder"], cfg["freeze_encoder"] = args.init_encoder, bool(args.freeze_encoder)
    ckpt_dir, log_dir = resolve(cfg["output"]["checkpoint_dir"]), resolve(cfg["output"]["log_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    dc = cfg["data"]
    train_loader, test_loader, _ = load_data(resolve(args.split), dc["seq_len"], dc["batch_size"],
                                             dc.get("num_workers", 4))
    train_loader = subset_loader(train_loader, args.train_fraction, args.max_train_samples, args.seed)
    print(f"Split         : {args.split}")
    print(f"Train batches : {len(train_loader)}   Test batches: {len(test_loader)}")

    model = build_perception(cfg["model"]).to(device)
    if args.init_encoder:
        sd = torch.load(resolve(args.init_encoder), map_location=device, weights_only=False)
        sd = sd.get("state_dict", sd)
        enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        model.encoder.load_state_dict(enc)
        print(f"Encoder initialised from {args.init_encoder}")
    if args.freeze_encoder:
        if not args.init_encoder:
            print("WARNING: --freeze-encoder without --init-encoder freezes a random encoder")
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Parameters    : {sum(p.numel() for p in model.parameters()):,} "
          f"({sum(p.numel() for p in params):,} trainable)")
    print(f"x scale       : x / {X_HALF}")

    fit(model, params, train_loader, test_loader, cfg, device, ckpt_dir, log_dir, args.run_id)
    best = os.path.join(ckpt_dir, ckpt_name("perception.pt", args.run_id))
    print(f"\nDone.  Best model → {best}")
    print(f"Next: python baselines/pf/tune_noise.py --perception {best} --split {args.split}")


if __name__ == "__main__":
    main()
