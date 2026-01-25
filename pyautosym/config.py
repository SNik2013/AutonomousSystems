"""Configuration for hunter-evader simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WorldConfig:
    width: int = 800
    height: int = 600


@dataclass(frozen=True)
class EvaderConfig:
    radius: float = 10.0
    max_speed: float = 220.0  # 10% faster than hunter (200 * 1.1)
    max_turn_rate: float = 4.8  # 20% faster rotation than hunter (4.0 * 1.2)
    color: tuple[int, int, int] = (0, 200, 0)  # green


@dataclass(frozen=True)
class HunterConfig:
    radius: float = 12.0
    max_speed: float = 200.0  # base speed
    max_turn_rate: float = 4.0  # radians per second (base rotation)
    color: tuple[int, int, int] = (200, 0, 0)  # red


@dataclass(frozen=True)
class BlockConfig:
    min_count: int = 4
    max_count: int = 8
    min_size: float = 40.0
    max_size: float = 100.0


@dataclass(frozen=True)
class RLConfig:
    """RL training specific configuration."""
    max_episode_time: float = 200.0  # target survival time
    hunter_spawn_interval: float = 30.0  # spawn new hunter every N seconds
    max_hunters: int = 6  # maximum number of hunters

    # Reward shaping
    survival_reward: float = 0.1  # reward per step for staying alive
    distance_reward_scale: float = 0.01  # reward for distance from hunters
    near_miss_penalty: float = -0.5  # penalty when hunter gets very close
    near_miss_distance: float = 50.0  # distance threshold for near miss
    death_penalty: float = -10.0  # penalty for getting caught
    wall_penalty: float = -0.1  # penalty for being near walls


@dataclass(frozen=True)
class SimConfig:
    world: WorldConfig = WorldConfig()
    evader: EvaderConfig = EvaderConfig()
    hunter: HunterConfig = HunterConfig()
    block: BlockConfig = BlockConfig()
    rl: RLConfig = RLConfig()
    dt: float = 1 / 60  # time step in seconds
    num_evaders: int = 1
    num_hunters: int = 2


# Default config instance
CONFIG = SimConfig()
