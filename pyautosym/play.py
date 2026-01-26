"""Watch a trained model play, or play manually."""

import argparse
import sys

import pygame
from stable_baselines3 import PPO, SAC

from config import CONFIG
from sim import Simulation
from render import Renderer


def watch_model(model_path: str):
    """Watch a trained model play."""
    print(f"Loading model: {model_path}")

    # Try loading as PPO first, then SAC
    try:
        model = PPO.load(model_path)
    except:
        model = SAC.load(model_path)

    sim = Simulation(CONFIG)
    sim.reset()
    renderer = Renderer(sim)

    running = True
    show_sensors = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    sim.reset()
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        # Get observation
        if sim.player and sim.player.alive and sim.world:
            obs = sim.env.get_observations(
                sim.player,
                sim.world.hunters,
                sim.world.width,
                sim.world.height,
                sim.world.blocks,
            )

            # Get action from model [turn, thrust, boost]
            action, _ = model.predict(obs, deterministic=True)
            turn = float(action[0])
            thrust = (float(action[1]) + 1.0) / 2.0  # map -1..+1 to 0..1
            boost = float(action[2]) > 0  # positive value activates boost
            sim.player.set_input(turn, thrust, boost)

            # Step simulation
            sim.step()

        # Render
        renderer.draw(show_sensors)
        renderer.tick(60)

        # Check if episode ended
        if sim.player and not sim.player.alive:
            print(f"Caught at {sim.world.time:.1f}s! Press R to restart.")
        elif sim.world and sim.world.time >= CONFIG.rl.max_episode_time:
            print(f"Survived {CONFIG.rl.max_episode_time}s! Press R to restart.")

    renderer.close()


def play_manual():
    """Play manually with rotation controls (A/D: rotate, W: thrust)."""
    from render import run_simulation
    run_simulation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch trained model or play manually")
    parser.add_argument("model_path", nargs="?", help="Path to trained model (optional)")

    args = parser.parse_args()

    if args.model_path:
        watch_model(args.model_path)
    else:
        print("No model specified, starting manual play mode...")
        print("Controls: A/D=rotate, W=thrust, Space=boost, R=reset, V=sensors, P=pause, ESC=quit")
        play_manual()
