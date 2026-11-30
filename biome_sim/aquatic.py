"""Seeded coastal fish with depth-limited three-dimensional schooling."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, hypot, sin

from biome_sim.core.prng import Mulberry32
from biome_sim.terrain.terrain import Terrain

MAX_SCHOOL_SIZE = 10
Point = tuple[float, float, float]


@dataclass(slots=True)
class Fish:
    id: int
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    age: float
    lifespan: float
    hunger: float


@dataclass(slots=True)
class School:
    anchor: Point
    fish: list[Fish] = field(default_factory=list)
    algae: float = 0.74
    cooldown: float = 23.0

    def center(self) -> Point:
        if not self.fish:
            return self.anchor
        scale = 1 / len(self.fish)
        return (
            sum(f.x for f in self.fish) * scale,
            sum(f.y for f in self.fish) * scale,
            sum(f.z for f in self.fish) * scale,
        )


class AquaticLife:
    def __init__(self, terrain: Terrain, seed: int):
        self.terrain = terrain
        self.rng = Mulberry32(seed ^ 0x53484F4C)
        self.schools: list[School] = []
        self.births = 0
        self.deaths = 0
        self.meals = 0
        self.caught = 0
        self.losses: list[Fish] = []
        self._next_id = 1
        step = max(1, terrain.params.grid // 38)
        points = [
            terrain.vertex(r, c)
            for r in range(step, terrain.params.grid - step, step)
            for c in range(step, terrain.params.grid - step, step)
        ]
        candidates = [point for point in points if -19 <= point[1] <= -5]
        candidates.sort(key=lambda point: self.rng.random())
        min_spacing = min(26, terrain.params.size * 0.19)
        for x, floor, z in candidates:
            if any(
                hypot(x - s.anchor[0], z - s.anchor[2]) < min_spacing
                for s in self.schools
            ):
                continue
            school = School((x, max(-5.1, floor * 0.48), z))
            self.schools.append(school)
            for _ in range(6):
                self._spawn(school, self._random(28, 72))
            if len(self.schools) >= 6:
                break

    def catch(self, school: School, target: Fish) -> bool:
        for index, fish in enumerate(school.fish):
            if fish.id == target.id:
                school.fish.pop(index)
                self.caught += 1
                self.deaths += 1
                return True
        return False

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _spawn(self, school: School, age: float = 0.0) -> None:
        x, y, z = school.anchor
        angle = self._random(0, 6.28318)
        dx, dz = cos(angle), sin(angle)
        px, pz = x + dx * self._random(0.4, 1.4), z + dz * self._random(0.4, 1.4)
        floor = self.terrain.surface_height(px, pz)
        if floor >= -1.5:
            px, pz, floor = x, z, self.terrain.surface_height(x, z)
        height = max(floor + 0.45, min(-0.32, y + self._random(-0.65, 0.65)))
        school.fish.append(
            Fish(
                self._next_id,
                px,
                height,
                pz,
                dx,
                0.0,
                dz,
                age,
                self._random(175, 305),
                self._random(0.16, 0.41),
            )
        )
        self._next_id += 1

    def step(self, dt: float, time: float, light: float, warmth: float) -> None:
        self.losses.clear()
        for index, school in enumerate(self.schools):
            school.algae = min(
                1.0, school.algae + dt * (0.010 + 0.012 * light + 0.002 * warmth)
            )
            school.cooldown = max(0.0, school.cooldown - dt)
            alive = []
            for fish in school.fish:
                fish.age += dt
                fish.hunger += dt * 0.0065
                if fish.age < fish.lifespan and fish.hunger < 1.0:
                    alive.append(fish)
                else:
                    self.losses.append(fish)
            self.deaths += len(school.fish) - len(alive)
            school.fish = alive
            if not alive:
                continue
            self._swim(school, index, time, dt)
            adults = sum(f.age >= 24 and f.hunger < 0.64 for f in school.fish)
            if (
                school.cooldown <= 0
                and adults >= 2
                and school.algae >= 0.37
                and len(alive) < MAX_SCHOOL_SIZE
            ):
                count = min(
                    MAX_SCHOOL_SIZE - len(alive), 2 if school.algae >= 0.56 else 1
                )
                for _ in range(count):
                    self._spawn(school)
                school.algae -= 0.105 * count
                school.cooldown = self._random(31, 52)
                self.births += count

    def _swim(self, school: School, index: int, time: float, dt: float) -> None:
        group = school.fish
        cx, cy, cz = school.center()
        average_vx = sum(f.vx for f in group) / len(group)
        average_vz = sum(f.vz for f in group) / len(group)
        near_hunger = sum(f.hunger for f in group) / len(group)
        angle = time * 0.11 + index * 1.65
        ax, ay, az = school.anchor
        radius = 1.2 if near_hunger >= 0.37 else 5.7
        goal_x, goal_z = ax + radius * cos(angle), az + radius * sin(angle)
        goal_y = ay + 0.6 * sin(angle * 0.7)
        positions = tuple((fish.x, fish.y, fish.z) for fish in group)
        half = self.terrain.params.size / 2 - 0.1
        for fish_index, fish in enumerate(group):
            away_x = away_y = away_z = 0.0
            for other_index, (x, y, z) in enumerate(positions):
                if other_index == fish_index:
                    continue
                dx, dy, dz = fish.x - x, fish.y - y, fish.z - z
                distance = hypot(dx, dy, dz)
                if 0.001 < distance < 1.2:
                    influence = (1.2 - distance) / distance
                    away_x += dx * influence
                    away_y += dy * influence
                    away_z += dz * influence
            wanted_x = (
                (goal_x - fish.x) * 0.38
                + (cx - fish.x) * 0.39
                + 0.35 * average_vx
                + 0.78 * away_x
            )
            wanted_z = (
                (goal_z - fish.z) * 0.38
                + (cz - fish.z) * 0.39
                + 0.35 * average_vz
                + 0.78 * away_z
            )
            fish.vx += (wanted_x - fish.vx) * 0.14
            fish.vz += (wanted_z - fish.vz) * 0.14
            length = hypot(fish.vx, fish.vz)
            if length > 2.9:
                fish.vx *= 2.9 / length
                fish.vz *= 2.9 / length
            nx = max(-half, min(half, fish.x + dt * fish.vx))
            nz = max(-half, min(half, fish.z + dt * fish.vz))
            floor = self.terrain.surface_height(nx, nz)
            if floor >= -1.45:
                # Reef and beach edges reflect them toward the same feeding ground.
                fish.vx, fish.vz = (ax - fish.x) * 0.8, (az - fish.z) * 0.8
                floor = self.terrain.surface_height(fish.x, fish.z)
            else:
                fish.x, fish.z = nx, nz
            wanted_y = (goal_y - fish.y) * 0.64 + (cy - fish.y) * 0.23 + away_y * 0.63
            wanted_y += 0.15 * sin(time * 0.82 + fish.id * 2.6)
            fish.vy += (wanted_y - fish.vy) * 0.19
            fish.y = max(floor + 0.43, min(-0.31, fish.y + dt * fish.vy))
            if (
                fish.hunger >= 0.38
                and school.algae >= 0.083
                and hypot(fish.x - ax, fish.z - az) < 4.3
            ):
                fish.hunger = max(0.0, fish.hunger - 0.34)
                school.algae -= 0.083
                self.meals += 1
