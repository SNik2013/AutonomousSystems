"""Agent classes for hunter-evader simulation."""

from dataclasses import dataclass
import math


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
class AgentControlled(Evader):
    """Player-controlled evader agent."""
    input_dx: float = 0.0
    input_dy: float = 0.0

    def set_input(self, dx: float, dy: float) -> None:
        """Set the current movement input."""
        self.input_dx = dx
        self.input_dy = dy

    def clear_input(self) -> None:
        """Clear the current movement input."""
        self.input_dx = 0.0
        self.input_dy = 0.0

    def update(self, dt: float, world_width: int, world_height: int) -> None:
        """Update position based on current input."""
        if self.input_dx != 0 or self.input_dy != 0:
            self.move_direction(self.input_dx, self.input_dy, dt, world_width, world_height)


@dataclass
class Hunter(Agent):
    """Hunter agent that chases evaders."""
    pass
