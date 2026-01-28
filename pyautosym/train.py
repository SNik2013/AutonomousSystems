"""Training script for the hunter-evader RL agents."""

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


def make_evader_env():
    """Create a new Evader environment instance."""
    return EvaderGymEnv(config=CONFIG)


def make_hunter_env(evader_model_path: str):
    """Create a factory function for Hunter environment."""
    def _make():
        return HunterGymEnv(evader_model_path=evader_model_path, config=CONFIG)
    return _make


def train_evader(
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
    """Train the Evader RL agent."""
    # Create directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"evader_{algorithm}_{timestamp}"
    run_log_dir = os.path.join(log_dir, run_name)
    run_model_dir = os.path.join(model_dir, run_name)
    os.makedirs(run_log_dir, exist_ok=True)
    os.makedirs(run_model_dir, exist_ok=True)

    print(f"Training EVADER with {algorithm} for {total_timesteps:,} timesteps")
    print(f"Using {n_envs} parallel environments")
    print(f"Logs: {run_log_dir}")
    print(f"Models: {run_model_dir}")

    # Create vectorized environments
    vec_env = make_vec_env(make_evader_env, n_envs=n_envs, vec_env_cls=DummyVecEnv)

    # Create evaluation environment
    eval_env = make_evader_env()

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


def train_hunter(
    evader_model_path: str,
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
    """Train the Hunter RL agent against a trained Evader."""
    # Create directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"hunter_{algorithm}_{timestamp}"
    run_log_dir = os.path.join(log_dir, run_name)
    run_model_dir = os.path.join(model_dir, run_name)
    os.makedirs(run_log_dir, exist_ok=True)
    os.makedirs(run_model_dir, exist_ok=True)

    print(f"Training HUNTER with {algorithm} for {total_timesteps:,} timesteps")
    print(f"Using evader model: {evader_model_path}")
    print(f"Using {n_envs} parallel environments")
    print(f"Logs: {run_log_dir}")
    print(f"Models: {run_model_dir}")

    # Create factory function for hunter env
    env_factory = make_hunter_env(evader_model_path)

    # Create vectorized environments
    vec_env = make_vec_env(env_factory, n_envs=n_envs, vec_env_cls=DummyVecEnv)

    # Create evaluation environment
    eval_env = env_factory()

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


def evaluate_evader(model_path: str, n_episodes: int = 10, render: bool = True):
    """Evaluate a trained Evader model."""
    print(f"Loading Evader model from: {model_path}")

    # Load model
    try:
        model = PPO.load(model_path)
    except:
        model = SAC.load(model_path)

    # Create environment
    env = EvaderGymEnv(config=CONFIG, render_mode="human" if render else None)

    episode_rewards = []
    survival_times = []

    for episode in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

            if render:
                env.render()

        episode_rewards.append(total_reward)
        survival_times.append(info.get("time", 0))

        status = "CAUGHT" if terminated else "SURVIVED"
        print(f"Episode {episode + 1}: {status} | Reward={total_reward:.2f} | Time={info.get('time', 0):.1f}s")

    env.close()

    print("\n" + "=" * 50)
    print("Evader Evaluation Summary:")
    print(f"  Mean Reward: {sum(episode_rewards) / len(episode_rewards):.2f}")
    print(f"  Mean Survival Time: {sum(survival_times) / len(survival_times):.1f}s")
    print(f"  Max Survival Time: {max(survival_times):.1f}s")
    print("=" * 50)


def evaluate_hunter(hunter_model_path: str, evader_model_path: str, n_episodes: int = 10, render: bool = True):
    """Evaluate a trained Hunter model against a trained Evader."""
    print(f"Loading Hunter model from: {hunter_model_path}")
    print(f"Using Evader model: {evader_model_path}")

    # Load hunter model
    try:
        model = PPO.load(hunter_model_path)
    except:
        model = SAC.load(hunter_model_path)

    # Create environment
    env = HunterGymEnv(evader_model_path=evader_model_path, config=CONFIG, render_mode="human" if render else None)

    episode_rewards = []
    catch_times = []
    catches = 0

    for episode in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

            if render:
                env.render()

        episode_rewards.append(total_reward)

        if terminated:  # Caught the evader
            catches += 1
            catch_times.append(info.get("time", 0))
            print(f"Episode {episode + 1}: CAUGHT | Reward={total_reward:.2f} | Time={info.get('time', 0):.1f}s")
        else:
            print(f"Episode {episode + 1}: ESCAPED | Reward={total_reward:.2f} | Time={info.get('time', 0):.1f}s")

    env.close()

    print("\n" + "=" * 50)
    print("Hunter Evaluation Summary:")
    print(f"  Catch Rate: {catches}/{n_episodes} ({100*catches/n_episodes:.1f}%)")
    print(f"  Mean Reward: {sum(episode_rewards) / len(episode_rewards):.2f}")
    if catch_times:
        print(f"  Mean Catch Time: {sum(catch_times) / len(catch_times):.1f}s")
        print(f"  Fastest Catch: {min(catch_times):.1f}s")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate hunter-evader RL agents")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train Evader command
    train_evader_parser = subparsers.add_parser("train-evader", help="Train the Evader agent")
    train_evader_parser.add_argument("--algorithm", type=str, default="PPO", choices=["PPO", "SAC"])
    train_evader_parser.add_argument("--timesteps", type=int, default=1_000_000)
    train_evader_parser.add_argument("--n-envs", type=int, default=4)
    train_evader_parser.add_argument("--log-dir", type=str, default="logs")
    train_evader_parser.add_argument("--model-dir", type=str, default="models")
    train_evader_parser.add_argument("--load", type=str, default=None, help="Path to model to continue training")
    train_evader_parser.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])

    # Train Hunter command
    train_hunter_parser = subparsers.add_parser("train-hunter", help="Train the Hunter agent")
    train_hunter_parser.add_argument("evader_model", type=str, help="Path to trained Evader model")
    train_hunter_parser.add_argument("--algorithm", type=str, default="PPO", choices=["PPO", "SAC"])
    train_hunter_parser.add_argument("--timesteps", type=int, default=1_000_000)
    train_hunter_parser.add_argument("--n-envs", type=int, default=4)
    train_hunter_parser.add_argument("--log-dir", type=str, default="logs")
    train_hunter_parser.add_argument("--model-dir", type=str, default="models")
    train_hunter_parser.add_argument("--load", type=str, default=None, help="Path to model to continue training")
    train_hunter_parser.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])

    # Evaluate Evader command
    eval_evader_parser = subparsers.add_parser("eval-evader", help="Evaluate an Evader model")
    eval_evader_parser.add_argument("model_path", type=str, help="Path to Evader model")
    eval_evader_parser.add_argument("--episodes", type=int, default=10)
    eval_evader_parser.add_argument("--no-render", action="store_true")

    # Evaluate Hunter command
    eval_hunter_parser = subparsers.add_parser("eval-hunter", help="Evaluate a Hunter model")
    eval_hunter_parser.add_argument("hunter_model", type=str, help="Path to Hunter model")
    eval_hunter_parser.add_argument("evader_model", type=str, help="Path to Evader model (opponent)")
    eval_hunter_parser.add_argument("--episodes", type=int, default=10)
    eval_hunter_parser.add_argument("--no-render", action="store_true")

    args = parser.parse_args()

    if args.command == "train-evader":
        train_evader(
            algorithm=args.algorithm,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            log_dir=args.log_dir,
            model_dir=args.model_dir,
            load_model=args.load,
            device=args.device,
        )
    elif args.command == "train-hunter":
        train_hunter(
            evader_model_path=args.evader_model,
            algorithm=args.algorithm,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            log_dir=args.log_dir,
            model_dir=args.model_dir,
            load_model=args.load,
            device=args.device,
        )
    elif args.command == "eval-evader":
        evaluate_evader(
            model_path=args.model_path,
            n_episodes=args.episodes,
            render=not args.no_render,
        )
    elif args.command == "eval-hunter":
        evaluate_hunter(
            hunter_model_path=args.hunter_model,
            evader_model_path=args.evader_model,
            n_episodes=args.episodes,
            render=not args.no_render,
        )
    else:
        parser.print_help()
