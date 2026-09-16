"""
Train PPO on the CartPole swing-up env with Stable-Baselines3.

"""


import cartpole_swingup  

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy


def build_vec_env(n_envs: int = 8):
    return make_vec_env("CartPoleSwingUp-v0", n_envs=n_envs)


def main():
    vec_env = build_vec_env(n_envs=8)

    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=1024,        # steps per env per update -> batch = 1024 * 8
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        learning_rate=3e-4,
        verbose=1,
    )

    model.learn(total_timesteps=1_000_000)
    model.save("ppo_swingup_left")

    # Evaluate the trained policy.
    eval_env = make_vec_env("CartPoleSwingUp-v0", n_envs=1)
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=20)
    print(f"eval: mean_reward={mean_r:.1f} +/- {std_r:.1f}")


if __name__ == "__main__":
    main()