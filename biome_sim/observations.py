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
