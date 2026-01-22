"""Configuration for hunter-evader simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WorldConfig:
    width: int = 800
    height: int = 600


@dataclass(frozen=True)
class EvaderConfig:
    radius: float = 10.0
    max_speed: float = 200.0  # pixels per second
    max_turn_rate: float = 5.0  # radians per second
    color: tuple[int, int, int] = (0, 200, 0)  # green


@dataclass(frozen=True)
class HunterConfig:
    radius: float = 12.0
    max_speed: float = 180.0  # slightly slower than evader
    max_turn_rate: float = 4.0  # radians per second
    color: tuple[int, int, int] = (200, 0, 0)  # red


@dataclass(frozen=True)
class SimConfig:
    world: WorldConfig = WorldConfig()
    evader: EvaderConfig = EvaderConfig()
    hunter: HunterConfig = HunterConfig()
    dt: float = 1 / 60  # time step in seconds
    num_evaders: int = 1
    num_hunters: int = 2


# Default config instance
CONFIG = SimConfig()
