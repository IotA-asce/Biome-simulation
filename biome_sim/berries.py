"""Perennial wild berry bushes that ripen seasonally and nourish omnivores."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell, Habitat


@dataclass(slots=True)
class BerryBush:
    berries: int = 2
    max_berries: int = 4
    progress: float = 0.0
    boosted: float = 0.0


class BerryField:
    def __init__(
        self,
        habitat: Habitat,
        seed: int,
        occupied: frozenset[Cell],
        *,
        populate: bool = True,
    ):
        self.habitat = habitat
        self.rng = Mulberry32(seed ^ 0x42455252)
        self.bushes: dict[Cell, BerryBush] = {}
        self.eaten = 0
        if populate:
            self._populate(occupied)

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _populate(self, occupied: frozenset[Cell]) -> None:
        sites = [
            cell
            for cell, ground in self.habitat.land.items()
            if cell not in occupied
            and 1.6 <= ground.elevation <= 18.0
            and ground.slope <= 0.45
            and ground.moisture >= 0.36
        ]
        sites.sort(key=lambda c: self.rng.random())
        limit = min(40, max(4, len(self.habitat.land) // 68))
        for cell in sites:
            if any(hypot(cell[0] - col, cell[1] - row) < 5 for col, row in self.bushes):
                continue
            berries = 2 if self.rng.random() < 0.65 else 1
            self.bushes[cell] = BerryBush(
                berries=berries,
                progress=self._random(0.0, 12.0),
            )
            if len(self.bushes) >= limit:
                break

    def boost_near(self, cell: Cell, radius: int = 2) -> None:
        cx, cz = cell
        for bcell, bush in self.bushes.items():
            if abs(bcell[0] - cx) + abs(bcell[1] - cz) <= radius:
                bush.boosted = 45.0

    def step(self, dt: float, warmth: float, moisture_offset: float, rain: float) -> None:
        growing_season = warmth >= 0.29 and (0.28 + moisture_offset + rain * 0.25) >= 0.22
        for cell, bush in self.bushes.items():
            bush.boosted = max(0.0, bush.boosted - dt)
            if not growing_season or bush.berries >= bush.max_berries:
                continue
            rate = (0.34 + 0.55 * warmth + 0.20 * min(1.0, rain + 0.3)) * (
                1.55 if bush.boosted > 0 else 1.0
            )
            bush.progress += dt * rate
            if bush.progress >= 24.0:
                bush.berries += 1
                bush.progress = 0.0

    def harvest(self, cell: Cell) -> bool:
        bush = self.bushes.get(cell)
        if bush is None or bush.berries <= 0:
            return False
        bush.berries -= 1
        self.eaten += 1
        return True

    @property
    def total_ripe(self) -> int:
        return sum(b.berries for b in self.bushes.values())
