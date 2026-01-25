"""Simulation logic for hunter-evader dynamics."""

from dataclasses import dataclass, field
import math
import random
from typing import List

from agent import AgentControlled, Block, Evader, Hunter, HunterMode
from config import CONFIG, SimConfig
from env import Environment


@dataclass
class World:
    """World state containing all agents."""
    evaders: List[Evader] = field(default_factory=list)
    hunters: List[Hunter] = field(default_factory=list)
    blocks: List[Block] = field(default_factory=list)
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

        # Create blocks as obstacles
        self.world.blocks = [
            Block(x=200, y=200, width=60, height=60),
            Block(x=400, y=300, width=80, height=40),
            Block(x=600, y=150, width=40, height=100),
            Block(x=300, y=450, width=100, height=50),
            Block(x=550, y=400, width=50, height=80),
        ]

        return self.world

    def step(self) -> World:
        """Advance the simulation by one time step.

        Returns:
            Updated world state
        """
        if self.world is None:
            raise RuntimeError("Simulation not initialized. Call reset() first.")

        dt = self.config.dt

        # Update hunters: chase or search based on mode
        alive_evaders = [e for e in self.world.evaders if e.alive]

        for hunter in self.world.hunters:
            # Filter to only evaders within hunter's FOV and not blocked by obstacles
            visible_evaders = [
                e for e in alive_evaders
                if hunter.can_see_target(e) and self._can_see_through_blocks(hunter.x, hunter.y, e.x, e.y)
            ]

            if visible_evaders:
                # Found a target - switch to chase mode and reset
                hunter.mode = HunterMode.CHASE
                hunter.stuck_timer = 0.0
                hunter.reset_search_rotation()
                # Chase nearest visible evader
                nearest = min(visible_evaders, key=lambda e: hunter.distance_to(e))
                hunter.turn_toward(nearest.x, nearest.y, dt)
            else:
                # No visible targets
                if hunter.mode == HunterMode.CHASE:
                    # In chase mode but lost sight - check if stuck
                    if hunter.is_stuck():
                        hunter.start_search()
                    # Otherwise keep moving forward

                elif hunter.mode == HunterMode.SEARCH:
                    # In search mode - turn right to find target
                    turn_amount = hunter.search_turn(dt)
                    hunter.search_rotation += turn_amount

                    # Check if completed 360 degree rotation
                    if hunter.has_completed_full_rotation():
                        hunter.start_patrol()

                elif hunter.mode == HunterMode.PATROL:
                    # In patrol mode - move toward center
                    center_x = self.world.width / 2
                    center_y = self.world.height / 2
                    hunter.turn_toward(center_x, center_y, dt)
                    hunter.patrol_timer += dt

                    # Check if patrol duration complete
                    if hunter.patrol_timer >= hunter.patrol_duration:
                        hunter.start_search()

            # Store position before movement
            prev_x, prev_y = hunter.x, hunter.y

            hunter.speed = self.config.hunter.max_speed
            hunter.move(dt, self.world.width, self.world.height)

            # Resolve block collisions
            self._resolve_block_collisions(hunter)

            # Check if hunter is blocked (moved much less than expected)
            expected_distance = hunter.speed * dt
            actual_distance = math.sqrt((hunter.x - prev_x) ** 2 + (hunter.y - prev_y) ** 2)

            if actual_distance < expected_distance * 0.5:
                # Blocked by wall or obstacle - switch to search immediately
                hunter.start_search()

            # Update stuck status after movement
            hunter.update_stuck_status(dt)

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

            # Resolve block collisions
            self._resolve_block_collisions(evader)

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

    def _resolve_block_collisions(self, agent) -> None:
        """Push agent out of any blocks it collides with."""
        if self.world is None:
            return
        for block in self.world.blocks:
            if block.collides_with_circle(agent.x, agent.y, agent.radius):
                agent.x, agent.y = block.push_circle_out(agent.x, agent.y, agent.radius)

    def _can_see_through_blocks(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Check if line of sight between two points is clear of blocks."""
        if self.world is None:
            return True
        for block in self.world.blocks:
            if block.blocks_line_of_sight(x1, y1, x2, y2):
                return False
        return True
