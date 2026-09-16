import cartpole_swingup  # noqa: F401  -- runs gym.register
import gymnasium as gym
from stable_baselines3 import PPO

model = PPO.load("ppo_swingup_left")

env = gym.make("CartPoleSwingUp-v0", render_mode="human")
obs, info = env.reset(seed=0)
total_reward = 0.0
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(int(action))
    total_reward += reward
    if terminated or truncated:
        break
print(f"episode finished: return = {total_reward:.1f}")
env.close()