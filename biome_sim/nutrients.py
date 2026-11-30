"""Temporary scavenging resources and the nutrients that return to local soil."""

from __future__ import annotations

from collections.abc import Collection

from biome_sim.habitat import Cell, Habitat


class CarrionCycle:
    def __init__(self, habitat: Habitat):
        self.habitat = habitat
        self.remains: dict[Cell, list[float]] = {}
        self.fertility: dict[Cell, float] = {}
        self.scavenged = 0
        self.decomposed = 0
        self._decay_clock = 0.0

    def leave_remains(self, cell: Cell) -> None:
        self.remains.setdefault(cell, []).append(self._decay_clock + 30.0)

    def consume(self, cell: Cell) -> bool:
        portions = self.remains.get(cell)
        if not portions:
            return False
        portions.pop(0)
        if not portions:
            del self.remains[cell]
        self.scavenged += 1
        return True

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
            fresh = [expiry for expiry in portions if expiry > self._decay_clock]
            expired = len(portions) - len(fresh)
            if not expired:
                continue
            if fresh:
                self.remains[cell] = fresh
            else:
                del self.remains[cell]
            self.decomposed += expired
            for nearby in (cell, *self.habitat.land[cell].neighbors):
                if nearby in carrot_cells:
                    self.fertility[nearby] = min(
                        0.90, self.fertility.get(nearby, 0) + 0.40 * expired
                    )
