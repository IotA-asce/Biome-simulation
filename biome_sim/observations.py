"""Bounded population and habitat samples used by the observer view."""

from dataclasses import dataclass

SAMPLE_SECONDS = 2
HISTORY_SECONDS = 12 * 60


@dataclass(frozen=True, slots=True)
class Observation:
    second: int
    rabbits: int
    foxes: int
    ripe_carrots: int
    rain: float
    open_flowers: int
    bees_outside: int
    fish: int
    bees_total: int = 0
    frogs: int = 0
    tadpoles: int = 0
    wet_pools: int = 0
    birds: int = 0
    occupied_nests: int = 0
