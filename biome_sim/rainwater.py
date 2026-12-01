"""Finite stores of fresh water in lowland terrain depressions."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin, tau

from biome_sim.habitat import Cell, Habitat
from biome_sim.terrain.terrain import Terrain

BASIN_RADIUS = 3.8
OPEN_THRESHOLD = 0.29
CLOSE_THRESHOLD = 0.10
DRINK_VOLUME = 0.12
RING = tuple(
    (BASIN_RADIUS * cos(i * tau / 8), BASIN_RADIUS * sin(i * tau / 8)) for i in range(8)
)


@dataclass(slots=True)
class Basin:
    floor: float
    spill_depth: float
    neighbors: tuple[tuple[Cell, float], ...]
    fill: float = 0.40

    @property
    def water_surface(self) -> float:
        return self.floor + 0.006 + self.spill_depth * self.fill


class RainPools:
    def __init__(self, habitat: Habitat, terrain: Terrain | None):
        self.basins: dict[Cell, Basin] = {}
        self.active: set[Cell] = set()
        self.fed_soil: dict[Cell, float] = {}
        self.drinks = 0
        self._enabled = True
        if terrain is None:
            return

        candidates: list[tuple[float, Cell, float]] = []
        fallback_candidates: list[tuple[float, float, Cell, float]] = []
        for (col, row), ground in habitat.land.items():
            if not (
                2 < ground.elevation < 22
                and ground.slope < 0.24
                and sum(
                    1 for n in ground.neighbors if n[0] == col or n[1] == row
                )
                == 4
            ):
                continue
            if any((col - c) ** 2 + (row - r) ** 2 < 9 for c, r in habitat.freshwater):
                continue
            x, z = habitat.position((col, row))
            center = terrain.surface_height(x, z)
            ring_heights = [terrain.surface_height(x + dx, z + dz) for dx, dz in RING]
            rim = min(ring_heights)
            if rim - center > 0.11:
                candidates.append((rim - center, (col, row), center))
            elif 1.6 < ground.elevation < 15.0 and ground.slope < 0.16:
                concavity = sum(ring_heights) / len(ring_heights) - center
                if concavity > -0.025:
                    fallback_candidates.append((concavity, -ground.slope, (col, row), center))

        max_basins = 7 if terrain.params.size >= 300.0 else 4
        min_basins = 4 if terrain.params.size >= 300.0 else 2

        def _register_basin(col: int, row: int, floor: float, spill_depth: float) -> None:
            influence = []
            for dx in range(-3, 4):
                for dz in range(-3, 4):
                    cell = col + dx, row + dz
                    distance = (dx * dx + dz * dz) ** 0.5
                    if distance <= 3.15 and cell in habitat.land:
                        influence.append((cell, 0.13 * (1 - distance / 3.3)))
            self.basins[col, row] = Basin(floor, spill_depth, tuple(influence))

        for depth, (col, row), floor in sorted(candidates, reverse=True):
            if any((col - c) ** 2 + (row - r) ** 2 < 140 for c, r in self.basins):
                continue
            _register_basin(col, row, floor, depth - 0.025)
            if len(self.basins) == max_basins:
                break

        if len(self.basins) < min_basins:
            for concavity, _, (col, row), floor in sorted(fallback_candidates, reverse=True):
                if any((col - c) ** 2 + (row - r) ** 2 < 120 for c, r in self.basins):
                    continue
                _register_basin(
                    col, row, floor, max(0.14, min(0.32, concavity + 0.16))
                )
                if len(self.basins) >= min_basins:
                    break
        self._refresh()

    def step(self, dt: float, rain: float, dry: float, warmth: float) -> bool:
        if not self._enabled or not self.basins:
            return False
        change = dt * (rain * 0.067 - 0.0034 - warmth * 0.004 - dry * 0.008)
        for basin in self.basins.values():
            basin.fill = min(1.0, max(0.0, basin.fill + change))
        return self._refresh()

    def drain_for_drought(self) -> None:
        for basin in self.basins.values():
            basin.fill = 0.16
        self.active.clear()
        self._refresh()

    def disable(self) -> None:
        self._enabled = False
        for basin in self.basins.values():
            basin.fill = 0.0
        self.active.clear()
        self.fed_soil.clear()

    def drink(self, cell: Cell) -> bool:
        """Spend a drink from an active pool and report a change in route availability."""
        if cell not in self.active:
            return False
        self.drinks += 1
        basin = self.basins[cell]
        basin.fill = max(0.0, basin.fill - DRINK_VOLUME)
        return self._refresh()

    def _refresh(self) -> bool:
        self.fed_soil.clear()
        changed = False
        for cell, basin in self.basins.items():
            threshold = CLOSE_THRESHOLD if cell in self.active else OPEN_THRESHOLD
            available = basin.fill >= threshold
            if available != (cell in self.active):
                changed = True
                if available:
                    self.active.add(cell)
                else:
                    self.active.discard(cell)
            if basin.fill <= 0.02:
                continue
            for neighbor, strength in basin.neighbors:
                self.fed_soil[neighbor] = basin.fill * strength
        return changed
