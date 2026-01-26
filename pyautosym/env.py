"""Environment for hunter-evader simulation."""

import math
import numpy as np

from agent import Agent, Block


# Object types for sensor readings
OBJECT_NONE = 0.0
OBJECT_WALL = 0.5
OBJECT_HUNTER = 1.0


class Environment:
    """Handles observations and rewards for agents."""

    def __init__(self, num_sectors: int = 16):
        self.num_sectors = num_sectors

        # Observation space size: distance + type for each sector + boost status
        # [dist_0, ..., dist_15, type_0, ..., type_15, boost_available, boost_active]
        self.observation_size = num_sectors * 2 + 2

    def reset(self) -> None:
        """Reset environment state."""
        pass

    def step(self) -> None:
        """Step environment (placeholder for future reward tracking, etc.)."""
        pass

    def _ray_wall_intersection(
        self,
        x: float,
        y: float,
        angle: float,
        world_width: int,
        world_height: int
    ) -> float:
        """Calculate distance from point to wall along a ray.

        Args:
            x, y: Starting point
            angle: Ray angle in radians
            world_width, world_height: World boundaries

        Returns:
            Distance to wall intersection
        """
        dx = math.cos(angle)
        dy = math.sin(angle)

        # Calculate distance to each wall
        distances = []

        # Right wall (x = world_width)
        if dx > 0:
            t = (world_width - x) / dx
            distances.append(t)

        # Left wall (x = 0)
        if dx < 0:
            t = -x / dx
            distances.append(t)

        # Bottom wall (y = world_height)
        if dy > 0:
            t = (world_height - y) / dy
            distances.append(t)

        # Top wall (y = 0)
        if dy < 0:
            t = -y / dy
            distances.append(t)

        return min(distances) if distances else float('inf')

    def _ray_circle_intersection(
        self,
        x: float,
        y: float,
        angle: float,
        cx: float,
        cy: float,
        radius: float
    ) -> float:
        """Calculate distance from point to circle along a ray.

        Args:
            x, y: Ray starting point
            angle: Ray angle in radians
            cx, cy: Circle center
            radius: Circle radius

        Returns:
            Distance to circle intersection, or inf if no intersection
        """
        dx = math.cos(angle)
        dy = math.sin(angle)

        # Vector from ray origin to circle center
        fx = x - cx
        fy = y - cy

        a = dx * dx + dy * dy  # Should be 1 for normalized direction
        b = 2 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - radius * radius

        discriminant = b * b - 4 * a * c

        if discriminant < 0:
            return float('inf')

        sqrt_disc = math.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)

        # Return closest positive intersection
        if t1 > 0:
            return t1
        if t2 > 0:
            return t2
        return float('inf')

    def _ray_block_intersection(
        self,
        x: float,
        y: float,
        angle: float,
        block: Block
    ) -> float:
        """Calculate distance from point to block along a ray.

        Args:
            x, y: Ray starting point
            angle: Ray angle in radians
            block: Block to check intersection with

        Returns:
            Distance to block intersection, or inf if no intersection
        """
        dx = math.cos(angle)
        dy = math.sin(angle)

        # Check intersection with all 4 edges of the block
        t_min = float('inf')

        # Left edge (x = block.left)
        if dx != 0:
            t = (block.left - x) / dx
            if t > 0:
                hit_y = y + t * dy
                if block.top <= hit_y <= block.bottom:
                    t_min = min(t_min, t)

        # Right edge (x = block.right)
        if dx != 0:
            t = (block.right - x) / dx
            if t > 0:
                hit_y = y + t * dy
                if block.top <= hit_y <= block.bottom:
                    t_min = min(t_min, t)

        # Top edge (y = block.top)
        if dy != 0:
            t = (block.top - y) / dy
            if t > 0:
                hit_x = x + t * dx
                if block.left <= hit_x <= block.right:
                    t_min = min(t_min, t)

        # Bottom edge (y = block.bottom)
        if dy != 0:
            t = (block.bottom - y) / dy
            if t > 0:
                hit_x = x + t * dx
                if block.left <= hit_x <= block.right:
                    t_min = min(t_min, t)

        return t_min

    def get_sector_observations(
        self,
        agent: Agent,
        hunters: list[Agent],
        world_width: int,
        world_height: int,
        blocks: list[Block] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cast rays for each sector and detect closest object.

        Args:
            agent: The agent to get observations for
            hunters: List of hunter agents
            world_width, world_height: World boundaries
            blocks: Optional list of blocks

        Returns:
            Tuple of (distances, types) arrays, each of shape (num_sectors,)
            - distances: 1.0 = touching, 0.0 = at max world distance
            - types: 0.0 = nothing, 0.5 = wall/block, 1.0 = hunter
        """
        distances = np.zeros(self.num_sectors, dtype=np.float32)
        types = np.zeros(self.num_sectors, dtype=np.float32)

        sector_angle = 2 * math.pi / self.num_sectors

        # Max possible distance (world diagonal) for normalization
        max_distance = math.sqrt(world_width ** 2 + world_height ** 2)

        for i in range(self.num_sectors):
            # Ray angle (world coordinates, starting from agent heading)
            angle = agent.heading + i * sector_angle

            closest_dist = float('inf')
            closest_type = OBJECT_NONE

            # Check wall intersection (always hits a wall)
            wall_dist = self._ray_wall_intersection(
                agent.x, agent.y, angle, world_width, world_height
            )
            if wall_dist < closest_dist:
                closest_dist = wall_dist
                closest_type = OBJECT_WALL

            # Check block intersections
            if blocks:
                for block in blocks:
                    block_dist = self._ray_block_intersection(
                        agent.x, agent.y, angle, block
                    )
                    if block_dist < closest_dist:
                        closest_dist = block_dist
                        closest_type = OBJECT_WALL  # Blocks count as walls

            # Check hunter intersections
            for hunter in hunters:
                hunter_dist = self._ray_circle_intersection(
                    agent.x, agent.y, angle,
                    hunter.x, hunter.y, hunter.radius
                )
                if hunter_dist < closest_dist:
                    closest_dist = hunter_dist
                    closest_type = OBJECT_HUNTER

            # Store results - normalize distance (1 = touching, 0 = at max distance)
            distances[i] = 1.0 - (closest_dist / max_distance)
            types[i] = closest_type

        return distances, types

    def get_observations(
        self,
        agent: Agent,
        hunters: list[Agent],
        world_width: int,
        world_height: int,
        blocks: list[Block] | None = None
    ) -> np.ndarray:
        """Get full observation vector for an agent.

        Args:
            agent: The agent to get observations for
            hunters: List of hunter agents
            world_width, world_height: World boundaries
            blocks: Optional list of blocks

        Returns:
            Array of shape (observation_size,) with distances, types, and boost status
            Format: [dist_0, ..., dist_15, type_0, ..., type_15, boost_available, boost_active]
        """
        distances, types = self.get_sector_observations(
            agent, hunters, world_width, world_height, blocks
        )

        # Get boost status if agent has boost capability
        boost_obs = np.zeros(2, dtype=np.float32)
        if hasattr(agent, 'can_boost'):
            boost_obs[0] = 1.0 if agent.can_boost() else 0.0
            boost_obs[1] = 1.0 if getattr(agent, 'boost_active', False) else 0.0

        return np.concatenate([distances, types, boost_obs])

    def get_sensor_lines(
        self,
        agent: Agent,
        hunters: list[Agent],
        blocks: list[Block] | None = None,
        world_width: int = 800,
        world_height: int = 600
    ) -> list[tuple[float, float, float, float, float, float]]:
        """Get sensor visualization data for an agent.

        Args:
            agent: The agent to visualize sensors for
            hunters: List of hunter agents
            blocks: Optional list of blocks
            world_width, world_height: World boundaries

        Returns:
            List of (start_x, start_y, end_x, end_y, intensity, type) for each sector
        """
        lines = []
        sector_angle = 2 * math.pi / self.num_sectors
        distances, types = self.get_sector_observations(
            agent, hunters, world_width, world_height, blocks
        )

        # Max possible distance for converting normalized back to actual
        max_distance = math.sqrt(world_width ** 2 + world_height ** 2)

        for i in range(self.num_sectors):
            angle = agent.heading + i * sector_angle

            start_x = agent.x
            start_y = agent.y

            # Line length based on detection distance (convert normalized back to actual)
            line_length = (1.0 - distances[i]) * max_distance

            end_x = agent.x + math.cos(angle) * line_length
            end_y = agent.y + math.sin(angle) * line_length

            lines.append((start_x, start_y, end_x, end_y, distances[i], types[i]))

        return lines
