"""Agent classes for hunter-evader simulation."""

from dataclasses import dataclass
import math


@dataclass
class Block:
    """Solid obstacle that blocks movement and line of sight."""
    x: float  # center x
    y: float  # center y
    width: float
    height: float

    @property
    def left(self) -> float:
        return self.x - self.width / 2

    @property
    def right(self) -> float:
        return self.x + self.width / 2

    @property
    def top(self) -> float:
        return self.y - self.height / 2

    @property
    def bottom(self) -> float:
        return self.y + self.height / 2

    def collides_with_circle(self, cx: float, cy: float, radius: float) -> bool:
        """Check if a circle collides with this block."""
        # Find closest point on block to circle center
        closest_x = max(self.left, min(cx, self.right))
        closest_y = max(self.top, min(cy, self.bottom))

        # Check distance from closest point to circle center
        dist_x = cx - closest_x
        dist_y = cy - closest_y
        distance = math.sqrt(dist_x * dist_x + dist_y * dist_y)

        return distance < radius

    def push_circle_out(self, cx: float, cy: float, radius: float) -> tuple[float, float]:
        """Push a circle out of the block, return new (x, y) position."""
        # Find closest point on block to circle center
        closest_x = max(self.left, min(cx, self.right))
        closest_y = max(self.top, min(cy, self.bottom))

        dist_x = cx - closest_x
        dist_y = cy - closest_y
        distance = math.sqrt(dist_x * dist_x + dist_y * dist_y)

        if distance == 0:
            # Circle center is inside block, push out to nearest edge
            to_left = cx - self.left
            to_right = self.right - cx
            to_top = cy - self.top
            to_bottom = self.bottom - cy

            min_dist = min(to_left, to_right, to_top, to_bottom)
            if min_dist == to_left:
                return self.left - radius, cy
            elif min_dist == to_right:
                return self.right + radius, cy
            elif min_dist == to_top:
                return cx, self.top - radius
            else:
                return cx, self.bottom + radius

        # Push circle out along the vector from closest point to center
        overlap = radius - distance
        if overlap > 0:
            dx = dist_x / distance
            dy = dist_y / distance
            return cx + dx * overlap, cy + dy * overlap

        return cx, cy

    def blocks_line_of_sight(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Check if this block blocks line of sight between two points."""
        # Line segment intersection with rectangle
        # Check all 4 edges of the block
        edges = [
            (self.left, self.top, self.right, self.top),      # top edge
            (self.left, self.bottom, self.right, self.bottom),  # bottom edge
            (self.left, self.top, self.left, self.bottom),    # left edge
            (self.right, self.top, self.right, self.bottom),  # right edge
        ]

        for ex1, ey1, ex2, ey2 in edges:
            if self._segments_intersect(x1, y1, x2, y2, ex1, ey1, ex2, ey2):
                return True

        return False

    @staticmethod
    def _segments_intersect(x1: float, y1: float, x2: float, y2: float,
                            x3: float, y3: float, x4: float, y4: float) -> bool:
        """Check if two line segments intersect."""
        def ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
            return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)

        return (ccw(x1, y1, x3, y3, x4, y4) != ccw(x2, y2, x3, y3, x4, y4) and
                ccw(x1, y1, x2, y2, x3, y3) != ccw(x1, y1, x2, y2, x4, y4))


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

    def can_see(self, other: "Agent", fov: float) -> bool:
        """Check if another agent is within field of view.

        Args:
            other: The agent to check visibility of
            fov: Field of view in radians (centered on heading)

        Returns:
            True if other is within the FOV cone
        """
        # Angle to other agent
        angle_to_other = math.atan2(other.y - self.y, other.x - self.x)
        # Difference from current heading
        angle_diff = abs(self._normalize_angle(angle_to_other - self.heading))
        # Check if within half the FOV on either side
        return angle_diff <= fov / 2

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
    """Player-controlled evader agent with rotation-based movement."""
    input_turn: float = 0.0  # -1 (left) to +1 (right)
    input_thrust: float = 0.0  # 0 to 1 (forward speed)

    # Boost state
    boost_active: bool = False
    boost_timer: float = 0.0  # time remaining in boost
    boost_cooldown: float = 0.0  # time until boost available
    boost_duration: float = 1.0  # boost lasts 1 second
    boost_cooldown_duration: float = 4.0  # cooldown after boost ends
    boost_speed_multiplier: float = 1.5  # 50% faster

    def set_input(self, turn: float, thrust: float, boost: bool = False) -> None:
        """Set the current movement input.

        Args:
            turn: Rotation input, -1 (left) to +1 (right)
            thrust: Forward thrust, 0 to 1
            boost: Whether to activate boost (if available)
        """
        self.input_turn = max(-1.0, min(1.0, turn))
        self.input_thrust = max(0.0, min(1.0, thrust))

        # Activate boost if requested and available
        if boost and self.can_boost():
            self.activate_boost()

    def can_boost(self) -> bool:
        """Check if boost is available."""
        return not self.boost_active and self.boost_cooldown <= 0.0

    def activate_boost(self) -> None:
        """Activate the boost ability."""
        if self.can_boost():
            self.boost_active = True
            self.boost_timer = self.boost_duration

    def clear_input(self) -> None:
        """Clear the current movement input."""
        self.input_turn = 0.0
        self.input_thrust = 0.0

    def update(self, dt: float, world_width: int, world_height: int) -> None:
        """Update heading and position based on current input."""
        # Update boost timers
        if self.boost_active:
            self.boost_timer -= dt
            if self.boost_timer <= 0:
                self.boost_active = False
                self.boost_timer = 0.0
                self.boost_cooldown = self.boost_cooldown_duration
        elif self.boost_cooldown > 0:
            self.boost_cooldown -= dt
            if self.boost_cooldown < 0:
                self.boost_cooldown = 0.0

        # Apply rotation
        if self.input_turn != 0:
            self.heading += self.input_turn * self.max_turn_rate * dt
            self.heading = self._normalize_angle(self.heading)

        # Apply thrust with boost multiplier if active
        speed_multiplier = self.boost_speed_multiplier if self.boost_active else 1.0
        self.speed = self.input_thrust * self.max_speed * speed_multiplier
        self.move(dt, world_width, world_height)


class HunterMode:
    """Hunter behavior modes."""
    CHASE = "chase"
    SEARCH = "search"
    PATROL = "patrol"


@dataclass
class Hunter(Agent):
    """Hunter agent that chases evaders."""
    fov: float = 2 * math.pi / 3  # 120 degrees in radians
    mode: str = HunterMode.CHASE
    stuck_timer: float = 0.0
    last_x: float = 0.0
    last_y: float = 0.0
    stuck_threshold: float = 2.0  # seconds before switching to search mode
    stuck_distance: float = 5.0  # minimum movement to not be considered stuck
    search_rotation: float = 0.0  # total rotation during search mode
    patrol_timer: float = 0.0  # time spent in patrol mode
    patrol_duration: float = 3.0  # seconds to patrol before searching again
    patrol_heading: float = 0.0  # direction to move during patrol

    def can_see_target(self, other: Agent) -> bool:
        """Check if another agent is within this hunter's field of view."""
        return self.can_see(other, self.fov)

    def update_stuck_status(self, dt: float) -> None:
        """Update stuck timer based on movement."""
        distance_moved = math.sqrt((self.x - self.last_x) ** 2 + (self.y - self.last_y) ** 2)

        if distance_moved < self.stuck_distance * dt:
            self.stuck_timer += dt
        else:
            self.stuck_timer = 0.0

        self.last_x = self.x
        self.last_y = self.y

    def is_stuck(self) -> bool:
        """Check if hunter has been stuck long enough to switch modes."""
        return self.stuck_timer >= self.stuck_threshold

    def search_turn(self, dt: float) -> float:
        """Turn right while in search mode. Returns amount turned."""
        turn_amount = self.max_turn_rate * dt
        self.heading += turn_amount
        self.heading = self._normalize_angle(self.heading)
        return turn_amount

    def has_completed_full_rotation(self) -> bool:
        """Check if hunter has completed a 360 degree search."""
        return self.search_rotation >= 2 * math.pi

    def reset_search_rotation(self) -> None:
        """Reset search rotation counter."""
        self.search_rotation = 0.0

    def start_patrol(self, world_width: int, world_height: int) -> None:
        """Start patrol mode, moving away from the closest wall.

        Args:
            world_width: Width of the world
            world_height: Height of the world
        """
        import random

        self.mode = HunterMode.PATROL
        self.patrol_timer = 0.0
        self.search_rotation = 0.0

        # Find distances to each wall
        dist_left = self.x
        dist_right = world_width - self.x
        dist_top = self.y
        dist_bottom = world_height - self.y

        # Find closest wall
        min_dist = min(dist_left, dist_right, dist_top, dist_bottom)

        # Determine base direction away from closest wall
        if min_dist == dist_left:
            # Closest to left wall, go right (with random spread)
            base_angle = 0  # right
        elif min_dist == dist_right:
            # Closest to right wall, go left
            base_angle = math.pi  # left
        elif min_dist == dist_top:
            # Closest to top wall, go down
            base_angle = math.pi / 2  # down
        else:
            # Closest to bottom wall, go up
            base_angle = -math.pi / 2  # up

        # Add random spread of +/- 60 degrees
        spread = random.uniform(-math.pi / 3, math.pi / 3)
        self.patrol_heading = self._normalize_angle(base_angle + spread)

    def start_search(self) -> None:
        """Start search mode."""
        self.mode = HunterMode.SEARCH
        self.search_rotation = 0.0
