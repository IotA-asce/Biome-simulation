"""Soaring island hawks that stoop on exposed rabbits and frogs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import cos, hypot, sin

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell, Habitat
from biome_sim.terrain.terrain import Terrain

Point = tuple[float, float, float]


class RaptorFlight(StrEnum):
    PERCH = "perching on ridge"
    SOAR = "soaring on thermals"
    STOOP = "stooping on prey"


@dataclass(slots=True)
class Hawk:
    id: int
    position: Point
    velocity: Point
    hunger: float
    flight: RaptorFlight = RaptorFlight.SOAR
    target_id: int | None = None
    target_cell: Cell | None = None
    bank: float = 0.0
    cooldown: float = 18.0
    perch_time: float = 0.0
    roost: Point = (0.0, 10.0, 0.0)


class IslandHawks:
    def __init__(self, terrain: Terrain | None, habitat: Habitat, seed: int, *, populate: bool = True):
        self.terrain = terrain
        self.habitat = habitat
        self.rng = Mulberry32(seed ^ 0x4841574B)
        self.hawks: list[Hawk] = []
        self.catches = 0
        self.frog_catches = 0
        self.stoops = 0
        if populate and habitat.land:
            self._populate()

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _populate(self) -> None:
        count = min(5, max(1, len(self.habitat.land) // 1100))
        ridges = sorted(
            self.habitat.land,
            key=lambda c: self.habitat.land[c].elevation,
            reverse=True,
        )
        chosen: list[Point] = []
        pool = ridges[: max(1, len(ridges) // 3)]
        for cell in pool:
            x, z = self.habitat.position(cell)
            y = (self.terrain.surface_height(x, z) if self.terrain else self.habitat.land[cell].elevation) + 4.5
            if all(hypot(x - ox, z - oz) >= 25.0 for ox, _, oz in chosen):
                chosen.append((x, y, z))
                if len(chosen) >= count:
                    break
        while len(chosen) < count and ridges:
            cell = ridges[min(len(ridges) - 1, len(chosen) * max(1, len(ridges) // 6))]
            x, z = self.habitat.position(cell)
            y = (self.terrain.surface_height(x, z) if self.terrain else self.habitat.land[cell].elevation) + 4.5
            chosen.append((x, y, z))
        for i, roost in enumerate(chosen):
            x, y, z = roost
            angle = i * 2.7 + 0.5
            self.hawks.append(
                Hawk(
                    id=i + 1,
                    position=(x + cos(angle) * 6.0, y + 11.0, z + sin(angle) * 6.0),
                    velocity=(cos(angle + 1.57) * 6.5, 0.0, sin(angle + 1.57) * 6.5),
                    hunger=0.22 + 0.14 * i,
                    roost=roost,
                    cooldown=18.0 + 10.0 * i,
                )
            )

    def stooping_cells(self) -> set[Cell]:
        return {
            hawk.target_cell
            for hawk in self.hawks
            if hawk.flight == RaptorFlight.STOOP and hawk.target_cell is not None
        }

    def step(
        self,
        dt: float,
        time: float,
        light: float,
        rain: float,
        rabbits: list,
        wetlands,
        frost: float,
    ) -> list:
        """Advance hawks; return any caught rabbits to remove in LifeSimulation."""
        caught_rabbits = []
        for hawk in self.hawks:
            hawk.cooldown = max(0.0, hawk.cooldown - dt)
            hawk.hunger = min(0.95, hawk.hunger + dt * 0.0028)

            if light < 0.20 or rain > 0.85 or hawk.perch_time > 0:
                hawk.perch_time = max(0.0, hawk.perch_time - dt)
                hawk.flight = RaptorFlight.PERCH
                self._fly_to(hawk, hawk.roost, dt, speed=6.8, max_bank=0.45)
                if hypot(*(a - b for a, b in zip(hawk.position, hawk.roost))) < 1.2:
                    hawk.position = hawk.roost
                    hawk.velocity = (0.0, 0.0, 0.0)
                    hawk.bank = 0.0
                continue

            if (hawk.hunger >= 0.36 and hawk.cooldown <= 0) or hawk.flight == RaptorFlight.STOOP:
                prey = self._find_rabbit(hawk, rabbits, frost)
                if prey is not None:
                    if hawk.flight != RaptorFlight.STOOP:
                        self.stoops += 1
                    hawk.flight = RaptorFlight.STOOP
                    hawk.target_id = prey.id
                    hawk.target_cell = prey.cell
                    px, pz = self.habitat.position(prey.cell)
                    py = (self.terrain.surface_height(px, pz) if self.terrain else self.habitat.land[prey.cell].elevation) + 0.45
                    self._fly_to(hawk, (px, py, pz), dt, speed=11.2, stooping=True, max_bank=0.55)
                    if hypot(hawk.position[0] - px, hawk.position[2] - pz) < 1.35 and abs(hawk.position[1] - py) < 1.25:
                        if not prey.sheltered and prey not in caught_rabbits:
                            caught_rabbits.append(prey)
                            self.catches += 1
                            hawk.hunger = max(0.0, hawk.hunger - 0.56)
                            hawk.cooldown = self._random(48.0, 72.0)
                            hawk.perch_time = 10.0
                            hawk.target_id = None
                            hawk.target_cell = None
                            hawk.flight = RaptorFlight.PERCH
                    continue
                elif hawk.hunger >= 0.55 and wetlands.living >= 3:
                    # Fallback snack on exposed wetland frog without hurting rabbits
                    site_entry = next(
                        (
                            (cell, wetland)
                            for cell, wetland in wetlands.sites.items()
                            if any(not f.sheltered for f in wetland.frogs)
                        ),
                        None,
                    )
                    if site_entry is not None:
                        site, wetland = site_entry
                        fx, fz = self.habitat.position(site)
                        fy = (self.terrain.surface_height(fx, fz) if self.terrain else self.habitat.land[site].elevation) + 0.35
                        hawk.flight = RaptorFlight.STOOP
                        hawk.target_cell = site
                        self._fly_to(hawk, (fx, fy, fz), dt, speed=10.2, stooping=True)
                        if hypot(hawk.position[0] - fx, hawk.position[2] - fz) < 1.4 and abs(hawk.position[1] - fy) < 1.3:
                            idx = next((i for i, f in enumerate(wetland.frogs) if not f.sheltered), None)
                            if idx is not None:
                                wetland.frogs.pop(idx)
                                wetlands.deaths += 1
                                self.frog_catches += 1
                                hawk.hunger = max(0.0, hawk.hunger - 0.35)
                                hawk.cooldown = 36.0
                                hawk.perch_time = 7.0
                                hawk.flight = RaptorFlight.PERCH
                        continue

            hawk.flight = RaptorFlight.SOAR
            hawk.target_id = None
            hawk.target_cell = None
            rx, ry, rz = hawk.roost
            phase = time * 0.20 + hawk.id * 3.1
            goal_x = rx + 24.0 * cos(phase) + 9.0 * sin(phase * 1.7)
            goal_z = rz + 24.0 * sin(phase)
            ground = self.terrain.surface_height(hawk.position[0], hawk.position[2]) if self.terrain else 3.0
            goal_y = max(ground + 9.0, ry + 9.5 + 2.2 * sin(phase * 0.9))
            self._fly_to(hawk, (goal_x, goal_y, goal_z), dt, speed=7.0, max_bank=0.52)

        return caught_rabbits

    def _find_rabbit(self, hawk: Hawk, rabbits: list, frost: float):
        if hawk.target_id is not None:
            cur = next((r for r in rabbits if r.id == hawk.target_id and not r.sheltered), None)
            if cur is not None:
                return cur
        if len(rabbits) <= 10:
            return None
        hx, _, hz = hawk.position
        best = None
        best_score = 1e9
        for r in rabbits:
            if r.sheltered:
                continue
            rx, rz = self.habitat.position(r.cell)
            dist = hypot(rx - hx, rz - hz)
            # Camouflage reduces effective hawk aerial lock-on range
            camo = 0.65 if (
                (frost >= 0.35 and r.traits.coat >= 0.72)
                or (frost < 0.20 and 0.24 <= r.traits.coat <= 0.72)
            ) else 1.0
            if dist <= 28.0 * camo and dist < best_score:
                best_score = dist
                best = r
        return best

    def _fly_to(
        self,
        hawk: Hawk,
        goal: Point,
        dt: float,
        *,
        speed: float,
        stooping: bool = False,
        max_bank: float = 0.50,
    ) -> None:
        x, y, z = hawk.position
        tx, ty, tz = goal
        dx, dy, dz = tx - x, ty - y, tz - z
        h_dist = hypot(dx, dz)
        ratio = min(1.5, speed / max(0.15, h_dist))
        px, _, pz = hawk.velocity
        blend = 0.36 if stooping else 0.18
        vx = px + (dx * ratio - px) * blend
        vz = pz + (dz * ratio - pz) * blend
        h_mag = hypot(vx, vz)
        if h_mag > speed:
            vx *= speed / h_mag
            vz *= speed / h_mag

        turn = (px * (vz - pz) - pz * (vx - px)) / max(1.0, hypot(px, pz) * dt)
        target_bank = max(-max_bank, min(max_bank, turn * 0.16))
        hawk.bank += (target_bank - hawk.bank) * min(1.0, 5.0 * dt)

        nx = x + vx * dt
        nz = z + vz * dt
        floor = self.terrain.surface_height(nx, nz) if self.terrain else 2.0
        min_y = floor + (0.35 if stooping else 3.2)
        rise = max(-11.0 if stooping else -3.0, min(5.5, (ty - y) * (3.2 if stooping else 1.8)))
        ny = max(min_y, y + rise * dt)
        hawk.position = nx, ny, nz
        hawk.velocity = (nx - x) / dt, (ny - y) / dt, (nz - z) / dt
