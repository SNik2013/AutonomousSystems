"""Pygame visualization for hunter-evader simulation."""

import math
import pygame

from agent import HunterMode
from config import CONFIG
from sim import Simulation


class Renderer:
    """Renders the simulation state using pygame."""

    def __init__(self, sim: Simulation):
        pygame.init()
        self.sim = sim
        self.screen = pygame.display.set_mode((sim.config.world.width, sim.config.world.height))
        pygame.display.set_caption("Hunter-Evader Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)

    def draw(self, show_sensors: bool = False) -> None:
        """Draw the current simulation state.

        Args:
            show_sensors: Whether to draw sensor visualization lines
        """
        world = self.sim.world
        if world is None:
            return

        config = self.sim.config

        # Clear screen
        self.screen.fill((30, 30, 40))  # dark background

        # Draw blocks
        for block in world.blocks:
            rect = pygame.Rect(
                int(block.left),
                int(block.top),
                int(block.width),
                int(block.height)
            )
            pygame.draw.rect(self.screen, (80, 80, 100), rect)
            pygame.draw.rect(self.screen, (100, 100, 120), rect, 2)  # border

        # Draw sensor lines if enabled
        if show_sensors:
            player = self.sim.player
            if player and player.alive:
                sensor_lines = self.sim.env.get_sensor_lines(
                    player, world.hunters, world.blocks,
                    config.world.width, config.world.height
                )
                for x1, y1, x2, y2, intensity, obj_type in sensor_lines:
                    # Color based on object type and intensity
                    if intensity > 0:
                        if obj_type >= 1.0:  # Hunter
                            color = (int(255 * intensity), int(50 * (1 - intensity)), 0)  # red
                        elif obj_type >= 0.5:  # Wall/block
                            color = (int(100 * intensity), int(100 * intensity), int(200 * intensity))  # blue
                        else:
                            color = (40, 60, 40)  # dim green
                    else:
                        color = (40, 60, 40)  # dim green for no detection
                    pygame.draw.line(
                        self.screen,
                        color,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        1,
                    )

        # Draw evaders
        for evader in world.evaders:
            if evader.alive:
                color = config.evader.color
            else:
                color = (80, 80, 80)  # gray for dead

            # Draw body
            pygame.draw.circle(
                self.screen,
                color,
                (int(evader.x), int(evader.y)),
                int(evader.radius),
            )

            # Draw heading indicator
            if evader.alive:
                end_x = evader.x + math.cos(evader.heading) * evader.radius * 1.5
                end_y = evader.y + math.sin(evader.heading) * evader.radius * 1.5
                pygame.draw.line(
                    self.screen,
                    (255, 255, 255),
                    (evader.x, evader.y),
                    (end_x, end_y),
                    2,
                )

        # Draw hunters
        for hunter in world.hunters:
            color = config.hunter.color

            # Draw FOV cone (color based on mode)
            fov_length = 80
            if hunter.mode == HunterMode.CHASE:
                fov_color = (100, 50, 50)  # dark red - chasing
            elif hunter.mode == HunterMode.SEARCH:
                fov_color = (150, 150, 50)  # yellow - searching
            else:  # PATROL
                fov_color = (50, 100, 150)  # blue - patrolling

            left_angle = hunter.heading - hunter.fov / 2
            right_angle = hunter.heading + hunter.fov / 2
            left_x = hunter.x + math.cos(left_angle) * fov_length
            left_y = hunter.y + math.sin(left_angle) * fov_length
            right_x = hunter.x + math.cos(right_angle) * fov_length
            right_y = hunter.y + math.sin(right_angle) * fov_length
            pygame.draw.line(
                self.screen,
                fov_color,
                (int(hunter.x), int(hunter.y)),
                (int(left_x), int(left_y)),
                1,
            )
            pygame.draw.line(
                self.screen,
                fov_color,
                (int(hunter.x), int(hunter.y)),
                (int(right_x), int(right_y)),
                1,
            )

            # Draw body
            pygame.draw.circle(
                self.screen,
                color,
                (int(hunter.x), int(hunter.y)),
                int(hunter.radius),
            )

            # Draw heading indicator
            end_x = hunter.x + math.cos(hunter.heading) * hunter.radius * 1.5
            end_y = hunter.y + math.sin(hunter.heading) * hunter.radius * 1.5
            pygame.draw.line(
                self.screen,
                (255, 255, 255),
                (hunter.x, hunter.y),
                (end_x, end_y),
                2,
            )

        # Draw HUD
        alive_count = sum(1 for e in world.evaders if e.alive)
        time_text = self.font.render(f"Time: {world.time:.1f}s", True, (200, 200, 200))
        alive_text = self.font.render(f"Evaders: {alive_count}/{len(world.evaders)}", True, (200, 200, 200))
        controls_text = self.font.render("A/D: rotate | W: thrust | Space: boost | R: reset | P: pause | V: sensors", True, (150, 150, 150))
        self.screen.blit(time_text, (10, 10))
        self.screen.blit(alive_text, (10, 30))
        self.screen.blit(controls_text, (10, config.world.height - 25))

        # Draw boost status
        player = self.sim.player
        if player and player.alive and hasattr(player, 'can_boost'):
            if player.boost_active:
                boost_text = self.font.render("BOOST!", True, (255, 255, 0))
            elif player.can_boost():
                boost_text = self.font.render("Boost: READY", True, (0, 255, 0))
            else:
                cooldown_pct = player.boost_cooldown / player.boost_cooldown_duration
                boost_text = self.font.render(f"Boost: {cooldown_pct:.0%}", True, (150, 150, 150))
            self.screen.blit(boost_text, (10, 50))

        pygame.display.flip()

    def tick(self, fps: int = 60) -> None:
        """Cap frame rate."""
        self.clock.tick(fps)

    def close(self) -> None:
        """Clean up pygame."""
        pygame.quit()


def run_simulation():
    """Main loop to run and visualize the simulation."""
    sim = Simulation(CONFIG)
    sim.reset()

    renderer = Renderer(sim)

    running = True
    paused = False
    show_sensors = False

    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_p:
                    paused = not paused
                elif event.key == pygame.K_r:
                    sim.reset()
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        # Get player input: A/D for rotation, W for thrust, Space for boost
        keys = pygame.key.get_pressed()
        turn = 0.0
        thrust = 0.0
        boost = False

        if keys[pygame.K_a]:
            turn -= 1.0  # rotate left
        if keys[pygame.K_d]:
            turn += 1.0  # rotate right
        if keys[pygame.K_w]:
            thrust = 1.0  # move forward
        if keys[pygame.K_SPACE]:
            boost = True  # activate boost

        # Set input on player agent
        if sim.player:
            sim.player.set_input(turn, thrust, boost)

        # Update simulation
        if not paused and not sim.all_evaders_caught():
            sim.step()

        # Render
        renderer.draw(show_sensors)
        renderer.tick(60)

    renderer.close()


if __name__ == "__main__":
    run_simulation()
