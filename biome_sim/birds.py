"""Coastal birds connect surface nests and live underwater schools."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import cos, hypot, sin

from biome_sim.aquatic import AquaticLife, Fish, Point, School
from biome_sim.core.prng import Mulberry32
from biome_sim.terrain.terrain import Terrain


class Flight(StrEnum):
    ROOST = "roosting"
    PATROL = "patrolling"
    HUNT = "searching for fish"
    DIVE = "diving"
    RETURN = "returning to nest"


@dataclass(slots=True)
class Bird:
    id: int
    female: bool
    position: Point
    velocity: Point
    age: float
    lifespan: float
    hunger: float
    flight: Flight = Flight.ROOST
    prey: int | None = None
    carrying: bool = False
    pause: float = 0.0


@dataclass(slots=True)
class Colony:
    nest: Point
    birds: list[Bird] = field(default_factory=list)
    provisions: float = 0.22
    nest_cooldown: float = 36.0


class CoastalBirds:
    def __init__(self, terrain: Terrain, aquatic: AquaticLife, seed: int):
        self.terrain = terrain
        self.aquatic = aquatic
        self.rng = Mulberry32(seed ^ 0x42495244)
        self.colonies: list[Colony] = []
        self.catches = 0
        self.deliveries = 0
        self.hatches = 0
        self.deaths = 0
        self._next_id = 1
        stride = max(1, terrain.params.grid // 53)
        sites: list[Point] = []
        for row in range(stride, terrain.params.grid - stride, stride):
            for col in range(stride, terrain.params.grid - stride, stride):
                x, y, z = terrain.vertex(row, col)
                if not 0.9 <= y <= 7.4 or terrain.sample_slope(x, z) > 0.44:
                    continue
                if not any(
                    terrain.sample_height(x + dx, z + dz) < -0.6
                    for dx, dz in ((8, 0), (-8, 0), (0, 8), (0, -8))
                ):
                    continue
                if not any(
                    hypot(x - group.anchor[0], z - group.anchor[2]) < 69
                    for group in aquatic.schools
                ):
                    continue
                sites.append((x, y, z))
        sites.sort(key=lambda site: self.rng.random())
        for nest in sites:
            if any(
                hypot(nest[0] - other.nest[0], nest[2] - other.nest[2]) < 31
                for other in self.colonies
            ):
                continue
            colony = Colony(nest)
            self.colonies.append(colony)
            for female in (True, False, True, False):
                self._hatch(colony, female, self._random(42, 126))
            if len(self.colonies) >= 2:
                break

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _perch(self, colony: Colony, bird_id: int) -> Point:
        x, y, z = colony.nest
        angle = bird_id * 2.39996
        x += 0.76 * cos(angle)
        z += 0.76 * sin(angle)
        return x, max(y, self.terrain.surface_height(x, z)) + 0.44, z

    def _hatch(self, colony: Colony, female: bool, age: float = 0.0) -> None:
        colony.birds.append(
            Bird(
                self._next_id,
                female,
                self._perch(colony, self._next_id),
                (0.0, 0.0, 0.0),
                age,
                self._random(285, 440),
                self._random(0.16, 0.33),
                pause=self._random(0.6, 2.8),
            )
        )
        self._next_id += 1

    def diving_positions(self) -> tuple[Point, ...]:
        return tuple(
            bird.position
            for colony in self.colonies
            for bird in colony.birds
            if bird.flight == Flight.DIVE
        )

    def step(self, dt: float, time: float, light: float, rain: float) -> None:
        for colony in self.colonies:
            colony.nest_cooldown = max(0, colony.nest_cooldown - dt)
            for bird in colony.birds:
                bird.age += dt
                bird.hunger += dt * (0.0030 if bird.age < 16 else 0.0039)
            alive = [
                bird
                for bird in colony.birds
                if bird.age < bird.lifespan and bird.hunger < 1
            ]
            self.deaths += len(colony.birds) - len(alive)
            colony.birds = alive
            for bird in alive:
                self._act(bird, colony, dt, time, light, rain)
            sexes = {
                bird.female for bird in alive if bird.age >= 30 and bird.hunger < 0.68
            }
            if (
                len(sexes) == 2
                and len(alive) < 7
                and colony.provisions >= 0.5
                and colony.nest_cooldown <= 0
            ):
                self._hatch(colony, self.rng.random() < 0.5)
                colony.provisions -= 0.5
                colony.nest_cooldown = self._random(27, 47)
                self.hatches += 1

    def _prey(self, bird: Bird) -> tuple[School, Fish] | None:
        x, _, z = bird.position
        candidates = [
            (school, fish)
            for school in self.aquatic.schools
            if len(school.fish) >= 3
            for fish in school.fish
            if fish.y >= -5.9
        ]
        retained = next(
            ((group, fish) for group, fish in candidates if fish.id == bird.prey), None
        )
        if retained is not None:
            return retained
        return min(
            candidates,
            key=lambda item: (item[1].x - x) ** 2 + (item[1].z - z) ** 2,
            default=None,
        )

    def _act(
        self,
        bird: Bird,
        colony: Colony,
        dt: float,
        time: float,
        light: float,
        rain: float,
    ) -> None:
        if bird.age < 16:
            return
        if bird.pause > 0:
            bird.pause = max(0, bird.pause - dt)
            if bird.flight == Flight.ROOST:
                return
        if bird.carrying or (light < 0.19 or rain > 0.88) and bird.hunger < 0.64:
            self._return(bird, colony, dt)
            return
        if bird.hunger >= 0.40 or bird.flight == Flight.DIVE:
            quarry = self._prey(bird)
            if quarry is not None:
                group, fish = quarry
                bird.prey = fish.id
                x, _, z = bird.position
                diving = (
                    bird.flight == Flight.DIVE or hypot(fish.x - x, fish.z - z) <= 4.3
                )
                bird.flight = Flight.DIVE if diving else Flight.HUNT
                self._move(
                    bird, (fish.x, fish.y if diving else 5.4, fish.z), dt, diving=diving
                )
                x, y, z = bird.position
                if (
                    diving
                    and hypot(x - fish.x, z - fish.z) < 0.70
                    and abs(y - fish.y) < 0.70
                ):
                    if self.aquatic.catch(group, fish):
                        self.catches += 1
                        bird.carrying = True
                        bird.hunger = max(0, bird.hunger - 0.15)
                        bird.prey = None
                        bird.flight = Flight.RETURN
                return
        x, y, z = colony.nest
        angle = time * 0.16 + bird.id * 1.67
        bird.flight = Flight.PATROL
        self._move(
            bird,
            (
                x + 9.2 * cos(angle),
                y + 4.7 + 1.1 * sin(angle * 0.7),
                z + 9.2 * sin(angle),
            ),
            dt,
        )

    def _return(self, bird: Bird, colony: Colony, dt: float) -> None:
        nest = self._perch(colony, bird.id)
        bird.flight = Flight.RETURN
        self._move(bird, nest, dt, landing=True)
        if hypot(*(a - b for a, b in zip(bird.position, nest))) >= 0.62:
            return
        bird.position, bird.velocity, bird.flight = nest, (0.0, 0.0, 0.0), Flight.ROOST
        bird.pause = 1.1
        if bird.carrying:
            colony.provisions = min(1.9, colony.provisions + 0.29)
            self.deliveries += 1
            bird.hunger = max(0, bird.hunger - 0.42)
            bird.carrying = False

    def _move(
        self,
        bird: Bird,
        goal: Point,
        dt: float,
        *,
        diving: bool = False,
        landing: bool = False,
    ) -> None:
        x, y, z = bird.position
        tx, ty, tz = goal
        dx, dz = tx - x, tz - z
        distance = hypot(dx, dz)
        speed = 6.6 if diving else 5.45
        ratio = min(1.65, speed / max(0.1, distance))
        prev_x, _, prev_z = bird.velocity
        vx = prev_x + (dx * ratio - prev_x) * 0.32
        vz = prev_z + (dz * ratio - prev_z) * 0.32
        half = self.terrain.params.size * 0.5 - 0.1
        nx = max(-half, min(half, x + vx * dt))
        nz = max(-half, min(half, z + vz * dt))
        floor = self.terrain.surface_height(nx, nz)
        if diving:
            target_y = max(floor + 0.32, ty)
        elif landing and distance < 3:
            target_y = max(floor + 0.5, ty)
        else:
            target_y = max(floor + 1.5, 3.5 if distance > 2 else 0.8, ty)
        rise = max(-8 if diving else -3.4, min(5.5, (target_y - y) * 2.4))
        ny = max(floor + 0.32, y + rise * dt)
        bird.position = nx, ny, nz
        bird.velocity = (nx - x) / dt, (ny - y) / dt, (nz - z) / dt
