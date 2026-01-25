"""Environment for hunter-evader simulation."""

import math
import numpy as np

from agent import Agent, Block


class Environment:
    """Handles observations and rewards for agents."""

    def __init__(self, num_sectors: int = 8, sensor_range: float = 300.0):
        self.num_sectors = num_sectors
        self.sensor_range = sensor_range

    def reset(self) -> None:
        """Reset environment state."""
        pass

    def step(self) -> None:
        """Step environment (placeholder for future reward tracking, etc.)."""
        pass

    def get_observations(self, agent: Agent, targets: list[Agent], blocks: list[Block] | None = None) -> np.ndarray:
        """Calculate sensor readings for an agent.

        Args:
            agent: The agent to get observations for
            targets: List of agents to detect (e.g., hunters)
            blocks: Optional list of blocks that block line of sight

        Returns:
            Array of distances to nearest target in each angular sector (0-1 normalized)
        """
        obs = np.zeros(self.num_sectors, dtype=np.float32)

        sector_angle = 2 * math.pi / self.num_sectors

        for target in targets:
            # Vector from agent to target
            dx = target.x - agent.x
            dy = target.y - agent.y
            distance = math.sqrt(dx * dx + dy * dy)

            if distance > self.sensor_range:
                continue

            # Check if line of sight is blocked
            if blocks:
                blocked = False
                for block in blocks:
                    if block.blocks_line_of_sight(agent.x, agent.y, target.x, target.y):
                        blocked = True
                        break
                if blocked:
                    continue

            # Angle to target (relative to agent heading)
            angle = math.atan2(dy, dx) - agent.heading
            # Normalize to [0, 2pi]
            while angle < 0:
                angle += 2 * math.pi
            while angle >= 2 * math.pi:
                angle -= 2 * math.pi

            # Determine sector
            sector = int(angle / sector_angle) % self.num_sectors

            # Normalized distance (1 = touching, 0 = at range limit)
            normalized_dist = 1.0 - (distance / self.sensor_range)

            # Keep the closest target in each sector
            obs[sector] = max(obs[sector], normalized_dist)

        return obs

    def get_sensor_lines(self, agent: Agent, targets: list[Agent], blocks: list[Block] | None = None) -> list[tuple[float, float, float, float, float]]:
        """Get sensor visualization data for an agent.

        Args:
            agent: The agent to visualize sensors for
            targets: List of agents to detect
            blocks: Optional list of blocks that block line of sight

        Returns:
            List of (start_x, start_y, end_x, end_y, intensity) for each sector
        """
        lines = []
        sector_angle = 2 * math.pi / self.num_sectors
        obs = self.get_observations(agent, targets, blocks)

        for i in range(self.num_sectors):
            # Sector center angle (relative to world)
            angle = agent.heading + (i + 0.5) * sector_angle

            # Line from agent to sensor range
            start_x = agent.x
            start_y = agent.y
            end_x = agent.x + math.cos(angle) * self.sensor_range
            end_y = agent.y + math.sin(angle) * self.sensor_range

            lines.append((start_x, start_y, end_x, end_y, obs[i]))

        return lines
