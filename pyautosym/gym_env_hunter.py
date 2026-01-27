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
    def __init__(
        self,
        evader_model_path: str,  # Path to the trained evader model
        config: SimConfig = CONFIG,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.sim = Simulation(config)
        
        # Load the Opponent (Evader) Model
        from stable_baselines3 import PPO, SAC
        print(f"Loading Opponent (Evader) from: {evader_model_path}")
        try:
            self.evader_model = PPO.load(evader_model_path)
        except:
            self.evader_model = SAC.load(evader_model_path)

        # Observation space (Same as before, but from Hunter's perspective)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.sim.env.observation_size,),
            dtype=np.float32,
        )

        # Action space (Same: Turn, Thrust, Boost)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(3,),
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
        # 1. APPLY HUNTER ACTION (The Agent)
        # We control the first hunter in the list
        controlled_hunter = self.sim.world.hunters[0]
        
        # We need to add a method to Hunter to accept these inputs!
        # For now, let's assume we added a method similar to set_input
        # controlled_hunter.set_input(turn, thrust, boost) 
        # (You need to implement this helper in agent.py for Hunter)
        
        # For this example, let's manually map it:
        turn = float(action[0])
        thrust = (float(action[1]) + 1.0) / 2.0
        
        # Manual movement logic (since Hunter class is simple)
        dt = self.config.dt
        controlled_hunter.heading += turn * controlled_hunter.max_turn_rate * dt
        controlled_hunter.speed = thrust * controlled_hunter.max_speed
        # Note: Hunters in your code generally don't boost, but you can add it if you want.

        # 2. GET OPPONENT ACTION (The Pre-Trained Evader)
        evader = self.sim.player  # The evader agent
        
        if evader.alive:
            # Generate observation for the Evader
            # Note: We pass [controlled_hunter] as the "enemy" list
            evader_obs = self.sim.env.get_observations(
                evader,
                self.sim.world.hunters, 
                self.sim.world.width,
                self.sim.world.height,
                self.sim.world.blocks
            )
            
            # Predict action using the loaded model
            evader_action, _ = self.evader_model.predict(evader_obs, deterministic=True)
            
            # Apply to Evader
            e_turn = float(evader_action[0])
            e_thrust = (float(evader_action[1]) + 1.0) / 2.0
            e_boost = float(evader_action[2]) > 0
            evader.set_input(e_turn, e_thrust, e_boost)

        # 3. STEP SIMULATION
        self.sim.step()

        # 4. CALCULATE REWARD (Hunter Perspective)
        reward = self._calculate_hunter_reward(controlled_hunter, evader)
        
        # 5. CHECK TERMINATION
        # Episode ends if we catch the evader (Success) or time runs out
        caught = not evader.alive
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
        
    # ... include render, close, etc. from previous class ...