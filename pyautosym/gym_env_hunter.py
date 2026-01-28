"""Gymnasium-compatible environment for RL training."""

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agent import Evader, Hunter
from config import CONFIG, SimConfig
from sim import Simulation


class HunterGymEnv(gym.Env):
    """
    Environment for training the Hunter.
    The Evader is controlled by a pre-trained model (the 'Opponent').
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        evader_model_path: str,  # Path to the trained evader model
        config: SimConfig = CONFIG,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.evader_model_path = evader_model_path
        self.sim = Simulation(config)

        # Load the Opponent (Evader) Model
        from stable_baselines3 import PPO, SAC
        print(f"Loading Opponent (Evader) from: {evader_model_path}")
        try:
            self.evader_model = PPO.load(evader_model_path)
        except:
            self.evader_model = SAC.load(evader_model_path)

        # Observation space (from Hunter's perspective - sees evader)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.sim.env.observation_size,),
            dtype=np.float32,
        )

        # Action space: Turn, Thrust (hunters don't have boost)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        self._renderer = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset()
        
        # In this mode, we (the RL agent) are the HUNTER.
        # We need to pick one hunter to control. Let's control hunter[0].
        # The other hunters (if any) can remain simple bots or be removed.
        
        return self._get_observation(), self._get_info()

    def step(self, action: np.ndarray):
        # 1. APPLY HUNTER ACTION (The RL Agent controls hunter[0])
        controlled_hunter = self.sim.world.hunters[0]

        turn = float(action[0])
        thrust = (float(action[1]) + 1.0) / 2.0  # map -1..+1 to 0..1

        # Store previous position for stuck detection
        controlled_hunter.last_x = controlled_hunter.x
        controlled_hunter.last_y = controlled_hunter.y

        # Apply movement
        dt = self.config.dt
        controlled_hunter.heading += turn * controlled_hunter.max_turn_rate * dt
        controlled_hunter.speed = thrust * controlled_hunter.max_speed

        # 2. GET OPPONENT ACTION (The Pre-Trained Evader)
        evader = self.sim.player

        if evader and evader.alive:
            evader_obs = self.sim.env.get_observations(
                evader,
                self.sim.world.hunters,
                self.sim.world.width,
                self.sim.world.height,
                self.sim.world.blocks
            )

            evader_action, _ = self.evader_model.predict(evader_obs, deterministic=True)

            e_turn = float(evader_action[0])
            e_thrust = (float(evader_action[1]) + 1.0) / 2.0
            e_boost = float(evader_action[2]) > 0
            evader.set_input(e_turn, e_thrust, e_boost)

        # 3. STEP SIMULATION (but skip AI for hunter[0] since we control it)
        self.sim.step(skip_hunter_ai_for=[0])

        # 4. CALCULATE REWARD (Hunter Perspective)
        reward = self._calculate_hunter_reward(controlled_hunter, evader)

        # 5. CHECK TERMINATION
        caught = evader is None or not evader.alive
        terminated = caught
        truncated = self.sim.world.time >= self.config.rl.max_episode_time

        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def _get_observation(self):
        # Get observation for the Hunter.
        # Target is the Evader (so we pass it as a list)
        return self.sim.env.get_observations(
            self.sim.world.hunters[0],
            [self.sim.player], # The target
            self.sim.world.width,
            self.sim.world.height,
            self.sim.world.blocks
        )

    def _calculate_hunter_reward(self, hunter, target):
        reward = 0.0
        
        # Big reward for catching
        if not target.alive:
            return 100.0
            
        # Distance penalty (shaping) - encourage getting closer
        dist = hunter.distance_to(target)
        reward -= dist * 0.001  # Small penalty proportional to distance
        
        # Time penalty - encourage being fast
        reward -= 0.05
        
        # Vision bonus - reward for keeping target in sight
        if hunter.can_see_target(target):
            reward += 0.1
            
        return reward
        
    def _get_info(self) -> dict[str, Any]:
        """Get additional info about the environment state."""
        if self.sim.world is None:
            return {}

        evader = self.sim.player
        hunter = self.sim.world.hunters[0] if self.sim.world.hunters else None

        return {
            "time": self.sim.world.time,
            "evader_alive": evader.alive if evader else False,
            "distance_to_evader": hunter.distance_to(evader) if hunter and evader else float('inf'),
            "evader_in_sight": hunter.can_see_target(evader) if hunter and evader else False,
        }

    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            if self._renderer is None:
                from render import Renderer
                self._renderer = Renderer(self.sim)
            self._renderer.draw(show_sensors=True)
            self._renderer.tick(self.metadata["render_fps"])

    def close(self):
        """Clean up resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None