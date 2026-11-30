"""Temporary scavenging resources and the nutrients that return to local soil."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum

from biome_sim.habitat import Cell, Habitat


class Remains(StrEnum):
    RABBIT = "rabbit"
    FISH = "fish"


@dataclass(frozen=True, slots=True)
class Portion:
    source: Remains
    expires: float


class CarrionCycle:
    def __init__(self, habitat: Habitat):
        self.habitat = habitat
        self.remains: dict[Cell, list[Portion]] = {}
        self.fertility: dict[Cell, float] = {}
        self.scavenged = 0
        self.decomposed = 0
        self.fish_arrivals = 0
        self.fish_scavenged = 0
        self._decay_clock = 0.0

    def leave_remains(self, cell: Cell, source: Remains = Remains.RABBIT) -> None:
        portions = self.remains.setdefault(cell, [])
        if source == Remains.FISH:
            if sum(portion.source == Remains.FISH for portion in portions) >= 2:
                return
            self.fish_arrivals += 1
        freshness = 24.0 if source == Remains.FISH else 30.0
        portions.append(Portion(source, self._decay_clock + freshness))

    def consume(self, cell: Cell) -> Remains | None:
        portions = self.remains.get(cell)
        if not portions:
            return None
        source = portions.pop(0).source
        if not portions:
            del self.remains[cell]
        self.scavenged += 1
        self.fish_scavenged += source == Remains.FISH
        return source

    def step(
        self, dt: float, warmth: float, rain: float, carrot_cells: Collection[Cell]
    ) -> None:
        for cell, level in tuple(self.fertility.items()):
            level -= dt * 0.010
            if level > 0:
                self.fertility[cell] = level
            else:
                del self.fertility[cell]
        self._decay_clock += dt * (0.82 + 0.48 * warmth + 0.24 * rain)
        for cell, portions in tuple(self.remains.items()):
            fresh = [
                portion for portion in portions if portion.expires > self._decay_clock
            ]
            expired = len(portions) - len(fresh)
            if not expired:
                continue
            if fresh:
                self.remains[cell] = fresh
            else:
                del self.remains[cell]
            self.decomposed += expired
            enrichment = sum(
                0.23 if portion.source == Remains.FISH else 0.40
                for portion in portions
                if portion.expires <= self._decay_clock
            )
            for nearby in (cell, *self.habitat.land[cell].neighbors):
                if nearby in carrot_cells:
                    self.fertility[nearby] = min(
                        0.90, self.fertility.get(nearby, 0) + enrichment
                    )
