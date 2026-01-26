"""Gymnasium-compatible environment for RL training."""

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agent import Evader, Hunter
from config import CONFIG, SimConfig
from sim import Simulation


class HunterEvaderGymEnv(gym.Env):
    """Gymnasium environment for hunter-evader RL training.

    Observation space:
        - 16 sector distances (normalized, 1=close, 0=far)
        - 16 sector types (0=nothing, 0.5=wall/block, 1=hunter)
        Total: 32 continuous values in [0, 1]

    Action space:
        - turn: -1 (rotate left) to +1 (rotate right)
        - thrust: -1 to +1 (mapped to 0-1 forward speed)
        - boost: -1 to +1 (>0 activates boost if available)

    Rewards:
        - Survival reward per step
        - Distance reward (farther from hunters = better)
        - Near-miss penalty (when hunter gets too close)
        - Wall penalty (being near walls)
        - Death penalty (getting caught)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        config: SimConfig = CONFIG,
        render_mode: str | None = None,
    ):
        super().__init__()

        self.config = config
        self.render_mode = render_mode
        self.sim = Simulation(config)

        # Track difficulty scaling
        self.last_hunter_spawn_time = 0.0

        # Observation space: 16 sector distances + 16 sector types = 32
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.sim.env.observation_size,),
            dtype=np.float32,
        )

        # Action space: [turn, thrust, boost]
        # turn: -1 (left) to +1 (right)
        # thrust: -1 to +1 (mapped to 0-1 internally)
        # boost: >0 activates boost if available
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        self._renderer = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        self.sim.reset()
        self.last_hunter_spawn_time = 0.0

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one step in the environment.

        Args:
            action: [turn, thrust] rotation and forward movement

        Returns:
            observation, reward, terminated, truncated, info
        """
        # Set player input (turn, thrust, boost)
        turn = float(action[0])  # -1 to +1
        thrust = (float(action[1]) + 1.0) / 2.0  # map -1..+1 to 0..1
        boost = float(action[2]) > 0  # positive value activates boost
        if self.sim.player:
            self.sim.player.set_input(turn, thrust, boost)

        # Store state before step for reward calculation
        prev_min_distance = self._get_min_hunter_distance()

        # Step simulation
        self.sim.step()

        # Spawn additional hunters based on time (difficulty scaling)
        self._maybe_spawn_hunter()

        # Calculate reward
        reward = self._calculate_reward(prev_min_distance)

        # Get observation
        observation = self._get_observation()

        # Check termination
        terminated = self.sim.player is None or not self.sim.player.alive

        # Check truncation (max episode time)
        truncated = False
        if self.sim.world and self.sim.world.time >= self.config.rl.max_episode_time:
            truncated = True

        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Get the current observation vector."""
        if self.sim.world is None or self.sim.player is None:
            return np.zeros(self.sim.env.observation_size, dtype=np.float32)

        return self.sim.env.get_observations(
            self.sim.player,
            self.sim.world.hunters,
            self.sim.world.width,
            self.sim.world.height,
            self.sim.world.blocks,
        )

    def _get_min_hunter_distance(self) -> float:
        """Get distance to nearest hunter."""
        if self.sim.world is None or self.sim.player is None:
            return float('inf')

        if not self.sim.world.hunters:
            return float('inf')

        return min(
            self.sim.player.distance_to(h)
            for h in self.sim.world.hunters
        )

    def _calculate_reward(self, prev_min_distance: float) -> float:
        """Calculate reward for current step."""
        if self.sim.world is None or self.sim.player is None:
            return 0.0

        rl_cfg = self.config.rl
        reward = 0.0

        # Check if dead
        if not self.sim.player.alive:
            return rl_cfg.death_penalty

        # Survival reward
        reward += rl_cfg.survival_reward

        # Distance reward (encourage staying far from hunters)
        min_distance = self._get_min_hunter_distance()
        if min_distance < float('inf'):
            # Reward for being far, scaled by world diagonal
            max_distance = math.sqrt(self.config.world.width ** 2 + self.config.world.height ** 2)
            normalized_distance = min(min_distance / max_distance, 1.0)
            reward += normalized_distance * rl_cfg.distance_reward_scale

        # Near-miss penalty
        if min_distance < rl_cfg.near_miss_distance:
            reward += rl_cfg.near_miss_penalty

        # Wall penalty (discourage getting cornered) - check distance to walls
        player = self.sim.player
        world = self.sim.world
        wall_sensor_range = 100.0  # Same as before

        dist_left = player.x
        dist_right = world.width - player.x
        dist_top = player.y
        dist_bottom = world.height - player.y

        min_wall_dist = min(dist_left, dist_right, dist_top, dist_bottom)
        if min_wall_dist < wall_sensor_range:
            wall_proximity = 1.0 - (min_wall_dist / wall_sensor_range)
            if wall_proximity > 0.5:
                reward += rl_cfg.wall_penalty * wall_proximity

        return reward

    def _maybe_spawn_hunter(self) -> None:
        """Spawn additional hunters based on elapsed time."""
        if self.sim.world is None:
            return

        rl_cfg = self.config.rl
        current_time = self.sim.world.time

        # Check if it's time to spawn a new hunter
        if (current_time - self.last_hunter_spawn_time >= rl_cfg.hunter_spawn_interval and
            len(self.sim.world.hunters) < rl_cfg.max_hunters):

            self._spawn_hunter()
            self.last_hunter_spawn_time = current_time

    def _spawn_hunter(self) -> None:
        """Spawn a new hunter at a random edge position."""
        import random

        if self.sim.world is None:
            return

        # Choose a random edge
        edge = random.choice(['left', 'right', 'top', 'bottom'])

        if edge == 'left':
            x = 30
            y = random.uniform(50, self.config.world.height - 50)
        elif edge == 'right':
            x = self.config.world.width - 30
            y = random.uniform(50, self.config.world.height - 50)
        elif edge == 'top':
            x = random.uniform(50, self.config.world.width - 50)
            y = 30
        else:  # bottom
            x = random.uniform(50, self.config.world.width - 50)
            y = self.config.world.height - 30

        # Point toward center
        center_x = self.config.world.width / 2
        center_y = self.config.world.height / 2
        heading = math.atan2(center_y - y, center_x - x)

        hunter = Hunter(
            x=x,
            y=y,
            heading=heading,
            speed=self.config.hunter.max_speed,
            radius=self.config.hunter.radius,
            max_speed=self.config.hunter.max_speed,
            max_turn_rate=self.config.hunter.max_turn_rate,
        )
        self.sim.world.hunters.append(hunter)

    def _get_info(self) -> dict[str, Any]:
        """Get additional info about the environment state."""
        if self.sim.world is None:
            return {}

        return {
            "time": self.sim.world.time,
            "alive": self.sim.player.alive if self.sim.player else False,
            "num_hunters": len(self.sim.world.hunters),
            "min_hunter_distance": self._get_min_hunter_distance(),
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


# Register the environment with Gymnasium
def register_env():
    """Register the environment with Gymnasium."""
    gym.register(
        id="HunterEvader-v0",
        entry_point="gym_env:HunterEvaderGymEnv",
    )
