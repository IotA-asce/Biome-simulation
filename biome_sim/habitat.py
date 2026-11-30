"""Derive land routes, soil and freshwater access from a generated terrain."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, floor, hypot

from biome_sim.noise.perlin2d import Perlin2D
from biome_sim.terrain.terrain import Terrain

Cell = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Ground:
    elevation: float
    slope: float
    moisture: float
    neighbors: tuple[Cell, ...] = ()

    @property
    def fertile(self) -> bool:
        return (
            1.0 <= self.elevation <= 24.0
            and self.slope <= 0.52
            and self.moisture >= 0.34
        )


@dataclass(frozen=True, slots=True)
class Habitat:
    step: float
    origin: float
    land: dict[Cell, Ground]
    freshwater: frozenset[Cell]
    springs: tuple[Cell, ...] = ()

    def position(self, cell: Cell) -> tuple[float, float]:
        return self.origin + cell[0] * self.step, self.origin + cell[1] * self.step

    @classmethod
    def from_terrain(cls, terrain: Terrain) -> Habitat:
        params = terrain.params
        divisions = max(1, ceil(params.size / 2.2))
        step = params.size / divisions
        origin = -params.size / 2

        def position(cell: Cell) -> tuple[float, float]:
            return origin + cell[0] * step, origin + cell[1] * step

        river_banks: set[Cell] = set()
        for index in {index for a, b, _ in terrain.river_edges for index in (a, b)}:
            x, y, z = terrain.vertices_flat[index]
            if y <= terrain.sea_level_y:
                continue
            c, r = round((x - origin) / step), round((z - origin) / step)
            for row in range(r - 1, r + 2):
                for col in range(c - 1, c + 2):
                    px, pz = position((col, row))
                    if hypot(px - x, pz - z) <= step * 1.15:
                        river_banks.add((col, row))

        noise = Perlin2D(params.seed ^ 0xA17F31D9)
        ground: dict[Cell, Ground] = {}
        for row in range(divisions + 1):
            for col in range(divisions + 1):
                cell = (col, row)
                x, z = position(cell)
                elevation = terrain.sample_height(x, z) - terrain.sea_level_y
                if elevation < 0.45:
                    continue
                slope = terrain.sample_slope(x, z)
                moisture = 0.49 + 0.45 * noise.noise(x / 21, z / 21)
                if cell in river_banks:
                    moisture += 0.18
                moisture -= elevation * 0.004
                ground[cell] = Ground(elevation, slope, moisture)

        links: dict[Cell, list[Cell]] = {cell: [] for cell in ground}
        # Height is linear between mesh lines on each cardinal route. Check its low points.
        mesh_step = params.size / (params.grid - 1)

        def crosses_water(x: float, z: float, nx: float, nz: float) -> bool:
            start, end = (x, nx) if nx > x else (z, nz)
            first = floor((start - origin) / mesh_step) + 1
            stop = ceil((end - origin) / mesh_step)
            for index in range(first, stop):
                coordinate = origin + index * mesh_step
                height = (
                    terrain.sample_height(coordinate, z)
                    if nx > x
                    else terrain.sample_height(x, coordinate)
                )
                if height <= terrain.sea_level_y + 0.25:
                    return True
            return False

        for (col, row), soil in ground.items():
            cell = (col, row)
            x, z = position(cell)
            for other in ((col + 1, row), (col, row + 1)):
                neighbor = ground.get(other)
                if (
                    neighbor is None
                    or abs(neighbor.elevation - soil.elevation) > step * 1.1
                ):
                    continue
                nx, nz = position(other)
                if crosses_water(x, z, nx, nz):
                    continue
                links[cell].append(other)
                links[other].append(cell)

        # Establish the food chain on one connected island so founders can meet.
        remaining = set(ground)
        island: list[Cell] = []
        best = (0, 0)
        for start in ground:
            if start not in remaining:
                continue
            remaining.remove(start)
            queue = deque([start])
            component = [start]
            while queue:
                for neighbor in links[queue.popleft()]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.append(neighbor)
                        queue.append(neighbor)
            score = (sum(ground[cell].fertile for cell in component), len(component))
            if score > best:
                island, best = component, score

        land = {
            cell: Ground(
                ground[cell].elevation,
                ground[cell].slope,
                ground[cell].moisture,
                tuple(links[cell]),
            )
            for cell in island
        }
        freshwater = river_banks.intersection(land)
        springs: list[Cell] = []
        if not freshwater:
            dampest = sorted(land, key=lambda cell: land[cell].moisture, reverse=True)
            for cell in dampest:
                if all(
                    hypot(cell[0] - c, cell[1] - r) * step >= 23 for c, r in springs
                ):
                    springs.append(cell)
                    if len(springs) == 3:
                        break
            freshwater.update(springs)
        return cls(step, origin, land, frozenset(freshwater), tuple(springs))
