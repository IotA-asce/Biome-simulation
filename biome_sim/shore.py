"""A small portion of natural fish losses reaches fox-accessible shoreline."""

from __future__ import annotations

from heapq import heappop, heappush
from math import hypot, sin

from biome_sim.aquatic import Fish
from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell, Habitat
from biome_sim.nutrients import CarrionCycle, Remains
from biome_sim.terrain.terrain import Terrain

MAX_DRIFT_DISTANCE = 39.0


class ShoreDrift:
    def __init__(self, terrain: Terrain | None, habitat: Habitat, seed: int):
        self.terrain = terrain
        self.rng = Mulberry32(seed ^ 0x44524946)
        self.landings: list[tuple[Cell, float, float]] = []
        self.in_transit: list[tuple[float, int, Cell]] = []
        if terrain is None:
            return
        for cell, ground in habitat.land.items():
            if not (0.55 <= ground.elevation <= 2.7 and ground.slope <= 0.52):
                continue
            x, z = habitat.position(cell)
            if any(
                terrain.surface_height(x + dx, z + dz) < -0.3
                for dx, dz in ((4, 0), (-4, 0), (0, 4), (0, -4))
            ):
                self.landings.append((cell, x, z))

    def step(
        self, time: float, rain: float, losses: list[Fish], carrion: CarrionCycle
    ) -> None:
        if self.terrain is None or not self.landings:
            return
        drift_speed = 1.0 + 0.35 * sin(time * 0.049) + 0.88 * rain
        for fish in losses:
            if self.rng.random() >= 0.44:
                continue
            cell, x, z = min(
                self.landings,
                key=lambda item: (item[1] - fish.x) ** 2 + (item[2] - fish.z) ** 2,
            )
            dx, dz = x - fish.x, z - fish.z
            distance = hypot(dx, dz)
            if distance > MAX_DRIFT_DISTANCE or any(
                self.terrain.surface_height(fish.x + dx * f, fish.z + dz * f) > 0.45
                for f in (0.25, 0.5, 0.75)
                if distance * (1 - f) > 4.5
            ):
                continue
            heappush(
                self.in_transit, (time + 2 + distance / drift_speed, fish.id, cell)
            )
        while self.in_transit and self.in_transit[0][0] <= time:
            _, _, cell = heappop(self.in_transit)
            carrion.leave_remains(cell, Remains.FISH)
