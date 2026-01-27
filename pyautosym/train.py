"""Training script for the hunter-evader RL agent."""

import argparse
import os
from datetime import datetime

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from gym_env_evader import EvaderGymEnv
from gym_env_hunter import HunterGymEnv
from config import CONFIG


def make_env():
    """Create a new environment instance."""
    return EvaderGymEnv(config=CONFIG)


def train(
    algorithm: str = "PPO",
    total_timesteps: int = 1_000_000,
    n_envs: int = 4,
    log_dir: str = "logs",
    model_dir: str = "models",
    eval_freq: int = 10_000,
    save_freq: int = 50_000,
    load_model: str | None = None,
    device: str = "auto",
):
    """Train the RL agent.

    Args:
        algorithm: RL algorithm to use ("PPO" or "SAC")
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        log_dir: Directory for tensorboard logs
        model_dir: Directory to save models
        eval_freq: Evaluation frequency
        save_freq: Model checkpoint frequency
        load_model: Path to existing model to continue training
        device: Device to use ("cpu", "cuda", or "auto")
    """
    # Create directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{algorithm}_{timestamp}"
    run_log_dir = os.path.join(log_dir, run_name)
    run_model_dir = os.path.join(model_dir, run_name)
    os.makedirs(run_log_dir, exist_ok=True)
    os.makedirs(run_model_dir, exist_ok=True)

    print(f"Training {algorithm} for {total_timesteps:,} timesteps")
    print(f"Using {n_envs} parallel environments")
    print(f"Logs: {run_log_dir}")
    print(f"Models: {run_model_dir}")

    # Create vectorized environments
    vec_env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=DummyVecEnv)

    # Create evaluation environment
    eval_env = make_env()

    # Create callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=run_model_dir,
        log_path=run_log_dir,
        eval_freq=eval_freq // n_envs,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq // n_envs,
        save_path=run_model_dir,
        name_prefix="checkpoint",
    )

    # Load existing model or create new one
    if load_model:
        print(f"Loading model from: {load_model}")
        if algorithm.upper() == "PPO":
            model = PPO.load(load_model, env=vec_env, tensorboard_log=run_log_dir, device=device)
        elif algorithm.upper() == "SAC":
            model = SAC.load(load_model, env=vec_env, tensorboard_log=run_log_dir, device=device)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        print("Model loaded, continuing training...")
    elif algorithm.upper() == "PPO":
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=1,
            tensorboard_log=run_log_dir,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            device=device,
        )
    elif algorithm.upper() == "SAC":
        model = SAC(
            "MlpPolicy",
            vec_env,
            verbose=1,
            tensorboard_log=run_log_dir,
            learning_rate=3e-4,
            buffer_size=100_000,
            learning_starts=1000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            ent_coef="auto",
            device=device,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # Train
    print("\nStarting training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True,
    )

    # Save final model
    final_model_path = os.path.join(run_model_dir, "final_model")
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")

    # Cleanup
    vec_env.close()
    eval_env.close()

    return model


def evaluate(model_path: str, n_episodes: int = 10, render: bool = True):
    """Evaluate a trained model.

    Args:
        model_path: Path to the saved model
        n_episodes: Number of episodes to evaluate
        render: Whether to render the environment
    """
    print(f"Loading model from: {model_path}")

    # Load model
    model = PPO.load(model_path)

    # Create environment
    env = HunterEvaderGymEnv(config=CONFIG, render_mode="human" if render else None)

    episode_rewards = []
    episode_lengths = []
    survival_times = []

    for episode in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        steps = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

            if render:
                env.render()

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        survival_times.append(info.get("time", 0))

        print(f"Episode {episode + 1}: Reward={total_reward:.2f}, "
              f"Steps={steps}, Survival={info.get('time', 0):.1f}s")

    env.close()

    # Print summary
    print("\n" + "=" * 50)
    print("Evaluation Summary:")
    print(f"  Mean Reward: {sum(episode_rewards) / len(episode_rewards):.2f}")
    print(f"  Mean Survival Time: {sum(survival_times) / len(survival_times):.1f}s")
    print(f"  Max Survival Time: {max(survival_times):.1f}s")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate hunter-evader RL agent")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train a new model")
    train_parser.add_argument("--algorithm", type=str, default="PPO", choices=["PPO", "SAC"])
    train_parser.add_argument("--timesteps", type=int, default=1_000_000)
    train_parser.add_argument("--n-envs", type=int, default=4)
    train_parser.add_argument("--log-dir", type=str, default="logs")
    train_parser.add_argument("--model-dir", type=str, default="models")
    train_parser.add_argument("--load", type=str, default=None, help="Path to model to continue training")
    train_parser.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"], help="Device to use")

    # Evaluate command
    eval_parser = subparsers.add_parser("eval", help="Evaluate a trained model")
    eval_parser.add_argument("model_path", type=str, help="Path to the model file")
    eval_parser.add_argument("--episodes", type=int, default=10)
    eval_parser.add_argument("--no-render", action="store_true")

    args = parser.parse_args()

    if args.command == "train":
        train(
            algorithm=args.algorithm,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            log_dir=args.log_dir,
            model_dir=args.model_dir,
            load_model=args.load,
            device=args.device,
        )
    elif args.command == "eval":
        evaluate(
            model_path=args.model_path,
            n_episodes=args.episodes,
            render=not args.no_render,
        )
    else:
        parser.print_help()
