"""Deterministic weather and soil response for the simulated island."""

from __future__ import annotations

from enum import StrEnum
from math import exp, sin, tau

from biome_sim.core.prng import Mulberry32


DAY_CYCLE_SECONDS = 260.0
SEASON_LENGTH = 180.0


def daylight(time: float) -> float:
    return 0.48 + 0.48 * sin(time / DAY_CYCLE_SECONDS * tau + 1.0)


def lightning_intensity(time: float, rain: float) -> float:
    if rain < 0.72:
        return 0.0
    slot = int(time // 21.0)
    off = 3.0 + (((slot * 1103515245 + 12345) & 0xFF) / 255.0) * 14.0
    dt = (time % 21.0) - off
    if dt < -0.25 or dt > 0.65:
        return 0.0
    env = max(
        exp(-((dt - 0.0) / 0.09) ** 2),
        0.65 * exp(-((dt - 0.24) / 0.11) ** 2),
    )
    return min(1.0, (rain - 0.72) / 0.20) * env


class Season(StrEnum):
    SPRING = "Spring"
    SUMMER = "Summer"
    AUTUMN = "Autumn"
    WINTER = "Winter"


def season_at(time: float) -> Season:
    phase = (time + SEASON_LENGTH / 8) % SEASON_LENGTH
    return tuple(Season)[int(phase / (SEASON_LENGTH / 4))]


class Condition(StrEnum):
    CLEAR = "clear"
    RAIN = "rain"
    DRY = "dry spell"


class Weather:
    def __init__(self, seed: int):
        self._rng = Mulberry32(seed ^ 0x57454154)
        self.condition = Condition.CLEAR
        self.remaining = self._duration(8, 16)
        self.rain = 0.0
        self.dry = 0.0
        self.moisture_delta = 0.0

    @property
    def warmth_delta(self) -> float:
        return self.dry * 0.12 - self.rain * 0.14

    @property
    def thirst_multiplier(self) -> float:
        return 1.0 + self.dry * 0.25 - self.rain * 0.16

    def _duration(self, shortest: float, longest: float) -> float:
        return shortest + (longest - shortest) * self._rng.random()

    def step(self, dt: float, seasonal_warmth: float) -> None:
        self.remaining -= dt
        if self.remaining <= 0:
            if self.condition != Condition.CLEAR:
                self.condition = Condition.CLEAR
                self.remaining += self._duration(14, 29)
            elif self._rng.random() < 0.82 - 0.32 * seasonal_warmth:
                self.condition = Condition.RAIN
                self.remaining += self._duration(12, 28)
            else:
                self.condition = Condition.DRY
                self.remaining += self._duration(15, 33)
        response = 1 - exp(-dt / 2.3)
        self.rain += (float(self.condition == Condition.RAIN) - self.rain) * response
        self.dry += (float(self.condition == Condition.DRY) - self.dry) * response
        wanted_moisture = 0.18 * self.rain - 0.17 * self.dry
        time_constant = 7 if wanted_moisture > self.moisture_delta else 15
        self.moisture_delta += (wanted_moisture - self.moisture_delta) * (
            1 - exp(-dt / time_constant)
        )
