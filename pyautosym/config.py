"""Configuration for hunter-evader simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WorldConfig:
    width: int = 800
    height: int = 600


@dataclass(frozen=True)
class EvaderConfig:
    radius: float = 10.0
    max_speed: float = 200.0  # same speed as hunter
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
    max_episode_time: float = 2000.0  # target survival time
    hunter_spawn_interval: float = 30.0  # spawn new hunter every N seconds
    max_hunters: int = 6  # maximum number of hunters

    # Reward shaping - encourage survival and fooling hunters
    survival_reward: float = 0.1  # base reward per step for staying alive
    death_penalty: float = -50.0  # large penalty for getting caught

    # Near-miss rewards (making fools of hunters)
    danger_zone: float = 60  # distance where hunter is dangerous
    close_call_zone: float = 30  # distance for close calls
    near_miss_reward: float = -0.01  # reward for surviving in danger zone
    close_call_reward: float = -0.01  # big reward for surviving very close
    escape_reward: float = 60.0  # reward for escaping from danger zone
    boost_escape_reward: float = 20.0  # extra reward for boost escape
    slow_penalty: float = 1.0  # extra reward for not slowing down

    # Time-based scaling (reward increases over time for surviving longer)
    time_survival_bonus: float = 0.0  # additional reward per second survived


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
