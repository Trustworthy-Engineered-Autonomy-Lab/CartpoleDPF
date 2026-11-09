"""
Trajectory generation for the CartPole swing-up DPF dataset — PARALLEL.

Perturbation = (fixed) contrast + motion-blur, decoupled into independent
cart-x and pole-theta axes, each swept over a 5×5 grid → 25 combinations.

      dx     = blur_x     * SIGMA_X        (metres)
      dtheta = blur_theta * SIGMA_THETA    (radians)

Performance notes
-----------------
This is a CPU-bound rendering job (pygame software rasterizer + PIL); a GPU
does not help, and the PPO policy is a tiny MLP kept on CPU on purpose.  The
speedup here comes from:
  1. multiprocessing across the 25 conditions over NUM_WORKERS CPUs (~4×);
  2. skipping redundant renders when an offset is zero (blur_x=0 or blur_theta=0);
  3. skipping the contrast op when ALPHA == 0 (a no-op).
Each worker seeds its env per (condition, episode) so output is reproducible
regardless of scheduling order.
"""

import os
import time
import multiprocessing as mp

import numpy as np
from PIL import Image, ImageEnhance


# ── Filter resolution — keep in sync with config.yaml (filter.sigma_*) ────────
SIGMA_X     = 0.3        # metres   (filter.sigma_x)
SIGMA_THETA = 0.15       # radians  (filter.sigma_theta)

# ── Fixed contrast (not swept; set >0 to apply) ───────────────────────────────
ALPHA = 0.0

# ── Run config ────────────────────────────────────────────────────────────────
NUM_WORKERS  = 4
NUM_COND     = 5
NUM_EPISODES = 160
T            = 250
H, W         = 84, 84
DST          = "trajectory_data_cartpole_right_decoupled_blur"
POLICY_PATH  = "ppo_swingup_right"
ENV_ID       = "CartPoleSwingUp-v0"


# ── Perception: contrast + INDEPENDENT x / theta motion-blur ──────────────────
def get_perturbed_obs_from_render(env, state, alpha, blur_x, blur_theta):
    """
    Contrast + independent cart-x / pole-theta motion blur.

    Renders center + ±dx (x only) + ±dtheta (theta only) and blends them as a
    weighted mean.  Offset renders are skipped when their offset is zero (so a
    zero-blur condition costs 1 render, not 5), and the contrast op is skipped
    when alpha == 0.  Returns (H, W) float32 in [0, 1].
    """
    x, x_dot, theta, theta_dot = state
    factor      = 1.0 + float(alpha)
    apply_contr = abs(factor - 1.0) > 1e-9

    def render_gray(cart_x, pole_theta):
        env.state = np.array([cart_x, x_dot, pole_theta, theta_dot], dtype=np.float64)
        img = Image.fromarray(env.render())
        if apply_contr:
            img = ImageEnhance.Contrast(img).enhance(factor)
        return np.asarray(img.convert('L'), dtype=np.float32) / 255.0

    dx     = float(blur_x)     * SIGMA_X
    dtheta = float(blur_theta) * SIGMA_THETA

    center = render_gray(x, theta)
    if dx > 0.0:
        x_left, x_right = render_gray(x - dx, theta), render_gray(x + dx, theta)
    else:
        x_left = x_right = center
    if dtheta > 0.0:
        th_left, th_right = render_gray(x, theta - dtheta), render_gray(x, theta + dtheta)
    else:
        th_left = th_right = center

    level   = 0.5
    blended = (center
               + level * (x_left + x_right)
               + level * (th_left + th_right)) / (1.0 + 4.0 * level)
    return 1.0 - blended


# ── Worker setup: one env + one policy per process, reused across tasks ───────
_WORKER = {}   # process-global: {"env": dummy_render_env, "model": PPO}


def _init_worker():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # headless, before pygame init
    import gymnasium as gym
    from stable_baselines3 import PPO
    import cartpole_swingup  # noqa: F401  (registers the env)

    step_env  = gym.make(ENV_ID, render_mode="rgb_array").unwrapped
    dummy_env = gym.make(ENV_ID, render_mode="rgb_array").unwrapped
    step_env.reset()
    dummy_env.reset()
    _WORKER["step"]  = step_env
    _WORKER["dummy"] = dummy_env
    _WORKER["model"] = PPO.load(POLICY_PATH, device="cpu")   # tiny MLP → CPU


def _generate_condition(task):
    """Generate all episodes for one (blur_x, blur_theta) condition."""
    blur_x, blur_theta, seed = task
    env   = _WORKER["step"]
    dummy = _WORKER["dummy"]
    model = _WORKER["model"]

    tag   = f"traj_bx{blur_x:.4f}_bth{blur_theta:.4f}"
    count = 0

    for ei in range(NUM_EPISODES):
        true_obs, _ = env.reset(seed=seed * 100000 + ei)   # reproducible per (cond, ep)

        traj_states, traj_actions, traj_images = [], [], []
        for t in range(T):
            obs_im = get_perturbed_obs_from_render(dummy, true_obs, ALPHA, blur_x, blur_theta)

            pil   = Image.fromarray((obs_im * 255).clip(0, 255).astype(np.uint8))
            small = np.asarray(pil.resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
            small = small[np.newaxis]

            action, _ = model.predict(true_obs, deterministic=True)

            traj_states.append(np.asarray(true_obs, dtype=np.float32).copy())
            traj_actions.append(int(action))
            traj_images.append(small)

            true_obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

        states  = np.stack(traj_states).astype(np.float32)
        actions = np.array(traj_actions, dtype=np.int32)
        images  = np.stack(traj_images).astype(np.float32)
        np.savez_compressed(f"{DST}/{tag}_ep{ei:03d}.npz",
                            states=states, actions=actions, images=images)
        count += 1

    return tag, count


def main():
    os.makedirs(DST, exist_ok=True)

    blurs_x     = np.linspace(0, 1.0, num=NUM_COND)
    blurs_theta = np.linspace(0, 1.0, num=NUM_COND)

    # one task per condition; a distinct seed per condition for reproducibility
    tasks = []
    for i, bx in enumerate(blurs_x):
        for j, bth in enumerate(blurs_theta):
            tasks.append((float(bx), float(bth), 1000 * i + j))

    print(f"Conditions : {len(tasks)}  |  episodes/cond : {NUM_EPISODES}  "
          f"|  workers : {NUM_WORKERS}")
    t0 = time.time()
    total = 0

    # 'spawn' avoids fork-after-threaded-import issues with torch / pygame
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=NUM_WORKERS, initializer=_init_worker) as pool:
        for tag, count in pool.imap_unordered(_generate_condition, tasks):
            total += count
            print(f"  ✓ {tag} — {count} eps   ({total} total, {time.time()-t0:.0f}s)")

    print(f"\nDone. {total} episode files → '{DST}'  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
