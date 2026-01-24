"""Simulation logic for hunter-evader dynamics."""

from dataclasses import dataclass, field
import math
import random
from typing import List

from agent import AgentControlled, Evader, Hunter
from config import CONFIG, SimConfig
from env import Environment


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


class Simulation:
    """Manages the simulation state, environment, and stepping logic."""

    def __init__(self, config: SimConfig = CONFIG):
        self.config = config
        self.world: World | None = None
        self.env = Environment()
        self.player: AgentControlled | None = None

    def reset(self) -> World:
        """Create a new world with randomly placed agents."""
        self.world = World(config=self.config)
        self.env.reset()

        # Create player-controlled evader first
        self.player = AgentControlled(
            x=random.uniform(100, self.config.world.width - 100),
            y=random.uniform(100, self.config.world.height - 100),
            heading=random.uniform(-math.pi, math.pi),
            speed=self.config.evader.max_speed,
            radius=self.config.evader.radius,
            max_speed=self.config.evader.max_speed,
            max_turn_rate=self.config.evader.max_turn_rate,
        )
        self.world.evaders.append(self.player)

        # Create additional AI evaders
        for _ in range(self.config.num_evaders - 1):
            evader = Evader(
                x=random.uniform(100, self.config.world.width - 100),
                y=random.uniform(100, self.config.world.height - 100),
                heading=random.uniform(-math.pi, math.pi),
                speed=self.config.evader.max_speed,
                radius=self.config.evader.radius,
                max_speed=self.config.evader.max_speed,
                max_turn_rate=self.config.evader.max_turn_rate,
            )
            self.world.evaders.append(evader)

        # Create hunters at edges
        for i in range(self.config.num_hunters):
            # Place hunters on opposite sides
            if i % 2 == 0:
                x = random.uniform(20, 80)
            else:
                x = random.uniform(self.config.world.width - 80, self.config.world.width - 20)

            hunter = Hunter(
                x=x,
                y=random.uniform(50, self.config.world.height - 50),
                heading=random.uniform(-math.pi, math.pi),
                speed=self.config.hunter.max_speed,
                radius=self.config.hunter.radius,
                max_speed=self.config.hunter.max_speed,
                max_turn_rate=self.config.hunter.max_turn_rate,
            )
            self.world.hunters.append(hunter)

        return self.world

    def step(self) -> World:
        """Advance the simulation by one time step.

        Returns:
            Updated world state
        """
        if self.world is None:
            raise RuntimeError("Simulation not initialized. Call reset() first.")

        dt = self.config.dt

        # Update hunters: chase nearest alive evader
        alive_evaders = [e for e in self.world.evaders if e.alive]

        for hunter in self.world.hunters:
            if alive_evaders:
                # Find nearest evader
                nearest = min(alive_evaders, key=lambda e: hunter.distance_to(e))
                hunter.turn_toward(nearest.x, nearest.y, dt)
            hunter.speed = self.config.hunter.max_speed
            hunter.move(dt, self.world.width, self.world.height)

        # Resolve hunter-hunter collisions (push apart)
        for i, h1 in enumerate(self.world.hunters):
            for h2 in self.world.hunters[i + 1:]:
                if h1.collides_with(h2):
                    # Calculate overlap and push direction
                    dist = h1.distance_to(h2)
                    if dist == 0:
                        dist = 0.1  # avoid division by zero
                    overlap = (h1.radius + h2.radius) - dist
                    # Direction from h2 to h1
                    dx = (h1.x - h2.x) / dist
                    dy = (h1.y - h2.y) / dist
                    # Push each hunter half the overlap distance
                    h1.x += dx * overlap * 0.5
                    h1.y += dy * overlap * 0.5
                    h2.x -= dx * overlap * 0.5
                    h2.y -= dy * overlap * 0.5

        # Update evaders
        for evader in self.world.evaders:
            if not evader.alive:
                continue

            # AgentControlled handles its own input
            if isinstance(evader, AgentControlled):
                evader.update(dt, self.world.width, self.world.height)
            else:
                # AI: flee from nearest hunter
                if self.world.hunters:
                    nearest_hunter = min(self.world.hunters, key=lambda h: evader.distance_to(h))
                    evader.turn_away(nearest_hunter.x, nearest_hunter.y, dt)
                evader.speed = self.config.evader.max_speed
                evader.move(dt, self.world.width, self.world.height)

            # Check for capture
            for hunter in self.world.hunters:
                if evader.collides_with(hunter):
                    evader.alive = False
                    break

        self.world.time += dt
        self.env.step()
        return self.world

    def all_evaders_caught(self) -> bool:
        """Check if all evaders have been caught."""
        if self.world is None:
            return False
        return all(not e.alive for e in self.world.evaders)
