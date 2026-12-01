"""Seasonal river salmon spawning runs for spring and autumn."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, sin, tau

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Habitat
from biome_sim.terrain.terrain import Terrain
from biome_sim.weather import SEASON_LENGTH


@dataclass(slots=True)
class Salmon:
    id: int
    segment_index: int
    progress: float
    speed: float
    leap_phase: float

    def leap_height(self, time: float) -> float:
        wave = sin(time * 3.4 + self.leap_phase)
        return max(0.0, wave) ** 2.2 * 0.85


class SalmonRun:
    def __init__(
        self, terrain: Terrain | None, habitat: Habitat | None, seed: int
    ) -> None:
        self.terrain = terrain
        self.rng = Mulberry32(seed ^ 0x53414C4D)
        self.segments: list[tuple[float, float, float, float]] = []
        if terrain is not None and terrain.river_edges and terrain.vertices_flat:
            seen: set[tuple[int, int]] = set()
            for a, b, _ in terrain.river_edges:
                edge = (a, b) if a < b else (b, a)
                if edge in seen:
                    continue
                seen.add(edge)
                va = terrain.vertices_flat[a]
                vb = terrain.vertices_flat[b]
                if max(va[1], vb[1]) <= terrain.sea_level_y + 0.15:
                    continue
                low, high = (va, vb) if va[1] <= vb[1] else (vb, va)
                if hypot(high[0] - low[0], high[2] - low[2]) < 0.2:
                    continue
                self.segments.append((low[0], low[2], high[0], high[2]))
        if not self.segments and terrain is not None and habitat is not None:
            half = terrain.params.size * 0.5 - 1.0
            for spring in habitat.springs:
                cx, cz = habitat.position(spring)
                sx = sz = None
                best_dist = 1e9
                for k in range(16):
                    angle = k * (tau / 16.0)
                    dx, dz = cos(angle), sin(angle)
                    for step_dist in range(4, 46, 2):
                        px, pz = cx + dx * step_dist, cz + dz * step_dist
                        if abs(px) >= half or abs(pz) >= half:
                            break
                        if terrain.surface_height(px, pz) <= 0.15:
                            if step_dist < best_dist:
                                best_dist = step_dist
                                sx, sz = px, pz
                            break
                if sx is None or sz is None:
                    neighbors = habitat.land[spring].neighbors
                    if neighbors:
                        low_n = min(neighbors, key=lambda n: habitat.land[n].elevation)
                        nx, nz = habitat.position(low_n)
                        vx, vz = nx - cx, nz - cz
                        norm = max(0.1, hypot(vx, vz))
                        sx, sz = cx + (vx / norm) * 6.0, cz + (vz / norm) * 6.0
                if sx is not None and sz is not None and hypot(cx - sx, cz - sz) >= 0.4:
                    steps = 4
                    for i in range(steps):
                        t0, t1 = i / steps, (i + 1) / steps
                        self.segments.append(
                            (
                                sx + (cx - sx) * t0,
                                sz + (cz - sz) * t0,
                                sx + (cx - sx) * t1,
                                sz + (cz - sz) * t1,
                            )
                        )
        self.fish: list[Salmon] = []
        self.runs_active = False
        self.spawns = 0
        self.caught = 0
        self._next_id = 1

    def position_of(self, salmon: Salmon) -> tuple[float, float]:
        lx, lz, hx, hz = self.segments[salmon.segment_index]
        t = salmon.progress
        return lx + (hx - lx) * t, lz + (hz - lz) * t

    def step(self, dt: float, time: float) -> None:
        if not self.segments:
            self.runs_active = False
            self.fish.clear()
            return
        season_phase = tau * time / SEASON_LENGTH
        self.runs_active = abs(sin(season_phase)) < 0.60
        if not self.runs_active:
            self.fish.clear()
            return

        target = min(12, len(self.segments))
        while len(self.fish) < target:
            seg = int(self.rng.random() * len(self.segments))
            self.fish.append(
                Salmon(
                    id=self._next_id,
                    segment_index=seg,
                    progress=self.rng.random() * 0.75,
                    speed=0.18 + 0.14 * self.rng.random(),
                    leap_phase=self.rng.random() * tau,
                )
            )
            self._next_id += 1

        for salmon in self.fish:
            salmon.progress += salmon.speed * dt
            if salmon.progress >= 1.0:
                self.spawns += 1
                salmon.progress = 0.0
                salmon.segment_index = int(self.rng.random() * len(self.segments))

    def try_catch_near(self, x: float, z: float, *, max_dist: float = 2.8) -> bool:
        for i, salmon in enumerate(self.fish):
            sx, sz = self.position_of(salmon)
            if hypot(sx - x, sz - z) <= max_dist:
                del self.fish[i]
                self.caught += 1
                return True
        return False
