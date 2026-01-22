"""Pygame visualization for hunter-evader simulation."""

import math
import pygame

from config import CONFIG
from sim import World, create_world, step, all_evaders_caught


class Renderer:
    """Renders the simulation state using pygame."""

    def __init__(self, world: World):
        pygame.init()
        self.screen = pygame.display.set_mode((world.width, world.height))
        pygame.display.set_caption("Hunter-Evader Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.config = world.config

    def draw(self, world: World) -> None:
        """Draw the current world state."""
        # Clear screen
        self.screen.fill((30, 30, 40))  # dark background

        # Draw evaders
        for evader in world.evaders:
            if evader.alive:
                color = self.config.evader.color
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
            color = self.config.hunter.color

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
        controls_text = self.font.render("WASD: move | R: reset | Space: pause", True, (150, 150, 150))
        self.screen.blit(time_text, (10, 10))
        self.screen.blit(alive_text, (10, 30))
        self.screen.blit(controls_text, (10, world.height - 25))

        pygame.display.flip()

    def tick(self, fps: int = 60) -> None:
        """Cap frame rate."""
        self.clock.tick(fps)

    def close(self) -> None:
        """Clean up pygame."""
        pygame.quit()


def run_simulation():
    """Main loop to run and visualize the simulation."""
    world = create_world(CONFIG)
    renderer = Renderer(world)

    running = True
    paused = False

    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    # Reset simulation
                    world = create_world(CONFIG)

        # Get player input from WASD keys
        keys = pygame.key.get_pressed()
        dx = 0.0
        dy = 0.0
        if keys[pygame.K_w]:
            dy -= 1.0
        if keys[pygame.K_s]:
            dy += 1.0
        if keys[pygame.K_a]:
            dx -= 1.0
        if keys[pygame.K_d]:
            dx += 1.0

        player_input = (dx, dy) if (dx != 0 or dy != 0) else None

        # Update simulation
        if not paused and not all_evaders_caught(world):
            world = step(world, player_input)

        # Render
        renderer.draw(world)
        renderer.tick(60)

    renderer.close()


if __name__ == "__main__":
    run_simulation()
