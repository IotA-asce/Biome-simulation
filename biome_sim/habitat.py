"""Derive land routes, soil and freshwater access from a generated terrain."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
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
            and self.slope <= 0.48
            and self.moisture >= 0.34
        )


@dataclass(frozen=True, slots=True)
class Habitat:
    step: float
    origin: float
    land: dict[Cell, Ground]
    freshwater: frozenset[Cell]
    springs: tuple[Cell, ...] = ()
    island_ids: dict[Cell, int] = field(default_factory=dict)
    strait_links: dict[Cell, tuple[Cell, ...]] = field(default_factory=dict)

    def island_of(self, cell: Cell) -> int:
        return self.island_ids.get(cell, 0)

    def position(self, cell: Cell) -> tuple[float, float]:
        return self.origin + cell[0] * self.step, self.origin + cell[1] * self.step

    @classmethod
    def from_terrain(cls, terrain: Terrain) -> Habitat:
        params = terrain.params
        cell_target = 2.6 if params.size > 260.0 else 2.2
        divisions = max(1, ceil(params.size / cell_target))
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
                    or abs(neighbor.elevation - soil.elevation) > step * 1.15
                ):
                    continue
                nx, nz = position(other)
                if crosses_water(x, z, nx, nz):
                    continue
                links[cell].append(other)
                links[other].append(cell)

        diag_max_drop = step * 1.41421356 * 1.15
        for (col, row), soil in ground.items():
            cell = (col, row)
            x, z = position(cell)
            if (col + 1, row) not in ground:
                continue
            for dr in (-1, 1):
                if (col, row + dr) not in ground:
                    continue
                other = (col + 1, row + dr)
                neighbor = ground.get(other)
                if (
                    neighbor is None
                    or abs(neighbor.elevation - soil.elevation) > diag_max_drop
                ):
                    continue
                nx, nz = position(other)
                if any(
                    terrain.sample_height(x + (nx - x) * t, z + (nz - z) * t)
                    <= terrain.sea_level_y + 0.25
                    for t in (0.25, 0.5, 0.75)
                ):
                    continue
                links[cell].append(other)
                links[other].append(cell)

        # Keep the main connected island plus viable satellite islands for dispersal.
        remaining = set(ground)
        components: list[tuple[tuple[int, int], list[Cell]]] = []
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
            components.append((score, component))
        components.sort(key=lambda item: item[0], reverse=True)

        kept_islands: list[list[Cell]] = []
        for idx, ((fertile_count, size), comp) in enumerate(components):
            if idx == 0 or (size >= 24 and fertile_count >= 4):
                kept_islands.append(comp)
            if len(kept_islands) >= 4:
                break

        island_ids: dict[Cell, int] = {}
        land: dict[Cell, Ground] = {}
        for island_idx, comp in enumerate(kept_islands):
            for cell in comp:
                island_ids[cell] = island_idx
                land[cell] = Ground(
                    ground[cell].elevation,
                    ground[cell].slope,
                    ground[cell].moisture,
                    tuple(links[cell]),
                )

        # Identify narrow shallow tidal shoals / ice-bridge strait links between islands
        strait_map: dict[Cell, list[Cell]] = {}
        if len(kept_islands) >= 2:
            shore_by_island = [
                [
                    c
                    for c in comp
                    if sum(1 for n in links[c] if n[0] == c[0] or n[1] == c[1]) < 4
                ]
                for comp in kept_islands
            ]
            for i in range(len(kept_islands)):
                for j in range(i + 1, len(kept_islands)):
                    pairs: list[tuple[float, Cell, Cell]] = []
                    for ca in shore_by_island[i]:
                        ax, az = position(ca)
                        for cb in shore_by_island[j]:
                            grid_dist = hypot(ca[0] - cb[0], ca[1] - cb[1])
                            if grid_dist > 4.6:
                                continue
                            bx, bz = position(cb)
                            mid_depth = terrain.sample_height((ax + bx) * 0.5, (az + bz) * 0.5) - terrain.sea_level_y
                            if mid_depth >= -2.6:
                                pairs.append((grid_dist, ca, cb))
                    pairs.sort(key=lambda item: item[0])
                    used_pairs = 0
                    for _dist, ca, cb in pairs:
                        if ca in strait_map and cb in strait_map:
                            continue
                        strait_map.setdefault(ca, []).append(cb)
                        strait_map.setdefault(cb, []).append(ca)
                        used_pairs += 1
                        if used_pairs >= 4:
                            break

        strait_links = {cell: tuple(dests) for cell, dests in strait_map.items()}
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
        return cls(
            step,
            origin,
            land,
            frozenset(freshwater),
            tuple(springs),
            island_ids,
            strait_links,
        )
