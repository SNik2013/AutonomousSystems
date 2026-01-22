"""Headless simulation for hunter-evader dynamics."""

from dataclasses import dataclass, field
import math
import random
from typing import List

from config import CONFIG, SimConfig


@dataclass
class Agent:
    """Base agent with position, heading, and movement."""
    x: float
    y: float
    heading: float  # radians, 0 = right, pi/2 = down
    speed: float = 0.0
    radius: float = 10.0
    max_speed: float = 200.0
    max_turn_rate: float = 5.0

    def move(self, dt: float, world_width: int, world_height: int) -> None:
        """Update position based on heading and speed, clamped to world bounds."""
        self.x += math.cos(self.heading) * self.speed * dt
        self.y += math.sin(self.heading) * self.speed * dt

        # Clamp to world boundaries
        self.x = max(self.radius, min(world_width - self.radius, self.x))
        self.y = max(self.radius, min(world_height - self.radius, self.y))

    def move_direction(self, dx: float, dy: float, dt: float, world_width: int, world_height: int) -> None:
        """Move in a direction (dx, dy), normalized. Updates heading to face movement direction."""
        if dx == 0 and dy == 0:
            return

        # Normalize direction
        length = math.sqrt(dx * dx + dy * dy)
        dx /= length
        dy /= length

        # Update heading to face movement direction
        self.heading = math.atan2(dy, dx)

        # Move at max speed
        self.x += dx * self.max_speed * dt
        self.y += dy * self.max_speed * dt

        # Clamp to world boundaries
        self.x = max(self.radius, min(world_width - self.radius, self.x))
        self.y = max(self.radius, min(world_height - self.radius, self.y))

    def turn_toward(self, target_x: float, target_y: float, dt: float) -> None:
        """Turn toward a target point, respecting max turn rate."""
        desired_heading = math.atan2(target_y - self.y, target_x - self.x)
        angle_diff = self._normalize_angle(desired_heading - self.heading)

        max_turn = self.max_turn_rate * dt
        if abs(angle_diff) < max_turn:
            self.heading = desired_heading
        else:
            self.heading += max_turn if angle_diff > 0 else -max_turn

        self.heading = self._normalize_angle(self.heading)

    def turn_away(self, target_x: float, target_y: float, dt: float) -> None:
        """Turn away from a target point."""
        # Turn toward the opposite direction
        away_x = self.x - (target_x - self.x)
        away_y = self.y - (target_y - self.y)
        self.turn_toward(away_x, away_y, dt)

    def distance_to(self, other: "Agent") -> float:
        """Euclidean distance to another agent."""
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)

    def collides_with(self, other: "Agent") -> bool:
        """Check if this agent collides with another."""
        return self.distance_to(other) < (self.radius + other.radius)

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle


@dataclass
class Evader(Agent):
    """Evader agent that flees from hunters."""
    alive: bool = True


@dataclass
class Hunter(Agent):
    """Hunter agent that chases evaders."""
    pass


@dataclass
class World:
    """World state containing all agents."""
    evaders: List[Evader] = field(default_factory=list)
    hunters: List[Hunter] = field(default_factory=list)
    config: SimConfig = CONFIG
    time: float = 0.0

    @property
    def width(self) -> int:
        return self.config.world.width

    @property
    def height(self) -> int:
        return self.config.world.height


def create_world(config: SimConfig = CONFIG) -> World:
    """Create a new world with randomly placed agents."""
    world = World(config=config)

    # Create evaders
    for _ in range(config.num_evaders):
        evader = Evader(
            x=random.uniform(100, config.world.width - 100),
            y=random.uniform(100, config.world.height - 100),
            heading=random.uniform(-math.pi, math.pi),
            speed=config.evader.max_speed,
            radius=config.evader.radius,
            max_speed=config.evader.max_speed,
            max_turn_rate=config.evader.max_turn_rate,
        )
        world.evaders.append(evader)

    # Create hunters at edges
    for i in range(config.num_hunters):
        # Place hunters on opposite sides
        if i % 2 == 0:
            x = random.uniform(20, 80)
        else:
            x = random.uniform(config.world.width - 80, config.world.width - 20)

        hunter = Hunter(
            x=x,
            y=random.uniform(50, config.world.height - 50),
            heading=random.uniform(-math.pi, math.pi),
            speed=config.hunter.max_speed,
            radius=config.hunter.radius,
            max_speed=config.hunter.max_speed,
            max_turn_rate=config.hunter.max_turn_rate,
        )
        world.hunters.append(hunter)

    return world


def step(world: World, player_input: tuple[float, float] | None = None) -> World:
    """Advance the simulation by one time step.

    Args:
        world: Current world state
        player_input: Optional (dx, dy) tuple for player-controlled evader (first evader)
    """
    dt = world.config.dt

    # Update hunters: chase nearest alive evader
    alive_evaders = [e for e in world.evaders if e.alive]

    for hunter in world.hunters:
        if alive_evaders:
            # Find nearest evader
            nearest = min(alive_evaders, key=lambda e: hunter.distance_to(e))
            hunter.turn_toward(nearest.x, nearest.y, dt)
        hunter.speed = world.config.hunter.max_speed
        hunter.move(dt, world.width, world.height)

    # Update evaders
    for i, evader in enumerate(world.evaders):
        if not evader.alive:
            continue

        # First evader is player-controlled if input provided
        if i == 0 and player_input is not None:
            dx, dy = player_input
            evader.move_direction(dx, dy, dt, world.width, world.height)
        else:
            # AI: flee from nearest hunter
            if world.hunters:
                nearest_hunter = min(world.hunters, key=lambda h: evader.distance_to(h))
                evader.turn_away(nearest_hunter.x, nearest_hunter.y, dt)
            evader.speed = world.config.evader.max_speed
            evader.move(dt, world.width, world.height)

        # Check for capture
        for hunter in world.hunters:
            if evader.collides_with(hunter):
                evader.alive = False
                break

    world.time += dt
    return world


def all_evaders_caught(world: World) -> bool:
    """Check if all evaders have been caught."""
    return all(not e.alive for e in world.evaders)
