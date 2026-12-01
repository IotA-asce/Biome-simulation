"""Bounded dry-spell wildfires and fertile post-fire succession."""

from __future__ import annotations

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell, Habitat

MAX_FIRE_CELLS = 12
BURN_DURATION = 18.0
ASH_DURATION = 110.0


class WildfireField:
    def __init__(
        self, habitat: Habitat, seed: int, *, ignite_early: bool = False
    ) -> None:
        self.habitat = habitat
        self.rng = Mulberry32(seed ^ 0x46495245)
        self.burning: dict[Cell, float] = {}
        self.ash: dict[Cell, float] = {}
        self.ignitions = 0
        self.cells_burned = 0
        self._early_delay = 12.0 if ignite_early else -1.0

    def _eligible_dry(self, cell: Cell) -> bool:
        if (
            cell not in self.habitat.land
            or cell in self.habitat.freshwater
            or cell in self.burning
            or cell in self.ash
        ):
            return False
        return self.habitat.land[cell].elevation > 1.5

    def ignite(self, cell: Cell) -> bool:
        if (
            cell not in self.habitat.land
            or cell in self.habitat.freshwater
            or cell in self.burning
            or len(self.burning) >= MAX_FIRE_CELLS
        ):
            return False
        if not self.burning:
            self.ignitions += 1
        self.burning[cell] = BURN_DURATION
        self.cells_burned += 1
        return True

    def fertility_bonus(self, cell: Cell) -> float:
        if cell in self.ash:
            return 0.55
        if cell in self.habitat.land and any(
            n in self.ash for n in self.habitat.land[cell].neighbors
        ):
            return 0.25
        return 0.0

    def step(self, dt: float, weather, warmth: float) -> list[Cell]:
        for cell in tuple(self.ash):
            self.ash[cell] -= dt
            if self.ash[cell] <= 0.0:
                del self.ash[cell]

        if self._early_delay > 0.0:
            self._early_delay -= dt
            if self._early_delay <= 0.0:
                self._early_delay = -1.0
                dry_sites = [c for c in self.habitat.land if self._eligible_dry(c)]
                if dry_sites:
                    dry_sites.sort(
                        key=lambda c: -self.habitat.land[c].elevation
                    )
                    self.ignite(dry_sites[len(dry_sites) // 4])

        if (
            not self.burning
            and weather.dry >= 0.72
            and warmth >= 0.35
            and weather.rain < 0.05
            and self.rng.random() < 0.0018 * dt
        ):
            dry_sites = [c for c in self.habitat.land if self._eligible_dry(c)]
            if dry_sites:
                pick = dry_sites[int(self.rng.random() * len(dry_sites))]
                self.ignite(pick)

        newly_ashed: list[Cell] = []
        extinguish_rate = 4.0 if weather.rain >= 0.25 else 1.0
        for cell in tuple(self.burning):
            self.burning[cell] -= dt * extinguish_rate
            if self.burning[cell] <= 0.0:
                del self.burning[cell]
                self.ash[cell] = ASH_DURATION
                newly_ashed.append(cell)

        if weather.rain < 0.25 and 0 < len(self.burning) < MAX_FIRE_CELLS:
            for cell, remaining in tuple(self.burning.items()):
                if len(self.burning) >= MAX_FIRE_CELLS:
                    break
                if remaining <= 4.0:
                    continue
                if self.rng.random() < 0.032 * dt * max(0.4, weather.dry + 0.3):
                    neighbors = [
                        n
                        for n in self.habitat.land[cell].neighbors
                        if self._eligible_dry(n)
                    ]
                    if neighbors:
                        target = neighbors[int(self.rng.random() * len(neighbors))]
                        self.ignite(target)
        return newly_ashed
