import cartpole_swingup

import gymnasium as gym
import numpy as np
import os
import time
from PIL import Image, ImageEnhance
from stable_baselines3 import PPO


# ── State-space extents for the two visible DOFs ──────────────────────────────
X_RANGE     = 4.8       # x_threshold * 2
THETA_RANGE = 2 * np.pi


# ── Perception: contrast + motion-blur via 3-render averaging ─────────────────
def get_perturbed_obs_from_render(env, state, alpha, delta):
    """
    Contrast + motion-blur.  Renders the scene at the true state and at ±delta
    offsets on the two visible DOFs (cart x and pole theta), applies a contrast
    enhancement to each, blends center + 0.5·left + 0.5·right (weighted mean),
    inverts.

    alpha : contrast strength (factor = 1 + alpha)
    delta : fractional offset of each visible DOF's range
    Returns (H, W) float32 in [0, 1].
    """
    x, x_dot, theta, theta_dot = state
    factor = 1.0 + float(alpha)

    def render_gray(cart_x, pole_theta):
        env.state = np.array([cart_x, x_dot, pole_theta, theta_dot], dtype=np.float64)
        img = Image.fromarray(env.render())
        return np.asarray(
            ImageEnhance.Contrast(img).enhance(factor).convert('L'),
            dtype=np.float32,
        ) / 255.0

    dx     = delta * X_RANGE
    dtheta = delta * THETA_RANGE

    center = render_gray(x,          theta)
    left   = render_gray(x - dx,     theta - dtheta)
    right  = render_gray(x + dx,     theta + dtheta)

    level   = 0.5
    blended = (level * left + center + level * right) / (1.0 + 2.0 * level)  # weighted mean
    return 1.0 - blended


# ── Load policy ───────────────────────────────────────────────────────────────
model = PPO.load("ppo_swingup")

np.random.seed(1)

# ── Environment setup ─────────────────────────────────────────────────────────
env       = gym.make("CartPoleSwingUp-v0", render_mode="rgb_array").unwrapped
env_dummy = gym.make("CartPoleSwingUp-v0", render_mode="rgb_array").unwrapped
env.reset()
env_dummy.reset()

T = 250

# ── Condition grid ────────────────────────────────────────────────────────────
num_cond = 5
alphas   = np.linspace(0, 1.0,  num=num_cond)   # contrast
deltas   = np.linspace(0, 0.05, num=num_cond)   # blur offset (frac of range)

### CHANGE THIS TO INCREASE DATASET SIZE
### grid is 5×5 = 25 conditions
### 160 episodes → 4000 trajectories
num_episodes = 160

# ── Output config ─────────────────────────────────────────────────────────────
H, W = 84, 84
dst  = "trajectory_data_cartpole_righ"
os.makedirs(dst, exist_ok=True)

# ── Collection loop ───────────────────────────────────────────────────────────
total   = 0
t_start = time.time()

for alpha in alphas:
    for delta in deltas:
        tag = f"traj_a{alpha:.4f}_d{delta:.4f}"

        for ei in range(num_episodes):
            true_obs, _ = env.reset()

            traj_states, traj_actions, traj_images = [], [], []

            for t in range(T):
                # ── contrast + blur at the true state ────────────────────────
                obs_im = get_perturbed_obs_from_render(env_dummy, true_obs, alpha, delta)

                # ── resize to 84×84 ──────────────────────────────────────────
                pil   = Image.fromarray((obs_im * 255).clip(0, 255).astype(np.uint8))
                small = np.asarray(pil.resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
                small = small[np.newaxis]      # (1, H, W)

                # ── policy on the clean state ────────────────────────────────
                action, _ = model.predict(true_obs, deterministic=True)

                traj_states.append(np.asarray(true_obs, dtype=np.float32).copy())
                traj_actions.append(int(action))
                traj_images.append(small)

                true_obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break

            states  = np.stack(traj_states).astype(np.float32)   # (T, 4)
            actions = np.array(traj_actions, dtype=np.int32)      # (T,)
            images  = np.stack(traj_images).astype(np.float32)    # (T, 1, H, W)

            np.savez_compressed(
                f"{dst}/{tag}_ep{ei:03d}.npz",
                states=states, actions=actions, images=images
            )
            total += 1

        print(f"  alpha={alpha:.4f}, delta={delta:.4f} — {num_episodes} eps")

print(f"\nDone. {total} episode files → '{dst}'  ({time.time()-t_start:.0f}s)")